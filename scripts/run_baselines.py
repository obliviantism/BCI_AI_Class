"""Experiment 1: paired movement detection, held-out days and blocked validation."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.signal import periodogram
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ajile_dataset import ROOT, make_loader

OUT = ROOT / "outputs/experiment1/baselines"
BANDS = ((4, 8), (8, 13), (13, 30), (30, 70), (70, 150))
SEED = 17
BOOT = 2000
SHUFFLES = 100


def features(x):
    """Batch of microvolt windows -> channel-major natural log power in µV²."""
    if x.ndim != 3 or x.shape[1:] != (64, 1000):
        raise ValueError("Expected (batch, 64, 1000)")
    freq, psd = periodogram(x.astype(np.float64), fs=500, window="hann",
                            detrend="constant", scaling="density", axis=-1)
    power = np.stack([psd[..., (freq >= lo) & (freq < hi)].sum(-1)
                      for lo, hi in BANDS], axis=-1) * (freq[1] - freq[0])
    values = np.log(np.maximum(power, 1e-12)).reshape(len(x), 320)
    if not np.isfinite(values).all():
        raise ValueError("Invalid log power")
    return values


def load(split, fold, lag_ms=None):
    loader = make_loader(split, fold=fold, task="detection" if lag_ms is None else "anticipation", lag_ms=lag_ms, seed=SEED)
    data, meta = [], []
    for b in loader:
        data.append(features(b["x"].numpy()))
        meta.append(pd.DataFrame({k: v for k, v in b.items() if k != "x"}))
    df = pd.concat(meta, ignore_index=True)
    df["hour"] = (df.anchor_s // 3600).astype(int)
    df["fold"], df["split"] = fold, split
    assert (df.stop_sample - df.start_sample == 1000).all()
    assert (df.groupby("pair_id").hour.nunique() == 1).all()
    return np.vstack(data), df


def fit(name, x, y):
    if name == "LR":
        clf = LogisticRegression(C=1., penalty="l2", solver="lbfgs", max_iter=2000)
    elif name == "LDA":
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    else:
        raise ValueError(name)
    return make_pipeline(StandardScaler(), clf).fit(x, y)


def predict(model, name, sample):
    x, meta = sample
    score = model.decision_function(x)
    return meta.assign(model=name, score=score, probability=model.predict_proba(x)[:, 1],
                       prediction=(score >= 0).astype(int))


def metrics(df):
    tn, fp, fn, tp = confusion_matrix(df.y, df.prediction, labels=[0, 1]).ravel()
    return dict(samples=len(df), hours=df.hour.nunique(), auc=roc_auc_score(df.y, df.score),
                balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2, tn=tn, fp=fp, fn=fn, tp=tp)


def bootstrap(df):
    """Resample complete hours identically for both classifiers. Ties count half."""
    h, idx = np.unique(df.hour, return_inverse=True)
    weights = np.random.default_rng(SEED).multinomial(len(h), np.ones(len(h))/len(h), BOOT)[:, idx]
    pos = df.y.to_numpy() == 1
    a, b = weights[:, pos], weights[:, ~pos]
    delta = df.score.to_numpy()[pos, None] - df.score.to_numpy()[None, ~pos]
    wins = (delta > 0) + .5*(delta == 0)
    auc = np.einsum("bi,ij,bj->b", a, wins, b, optimize=False) / (a.sum(1)*b.sum(1))
    correct = (df.prediction == df.y).to_numpy()
    ba = .5*((a * correct[pos]).sum(1)/a.sum(1) + (b * correct[~pos]).sum(1)/b.sum(1))
    return pd.DataFrame(dict(auc=auc, balanced_accuracy=ba))


def shuffle_control(folds):
    # Swap both labels of every pair in a selected hour across all five folds.
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(SHUFFLES):
        flip = rng.integers(2, size=24)
        for name in ("LR", "LDA"):
            aucs = []
            for (x, train), (v, val) in folds:
                shuffled = train.y.to_numpy() ^ flip[train.hour.to_numpy()]
                truth = val.y.to_numpy() ^ flip[val.hour.to_numpy()]
                score = fit(name, x, shuffled).decision_function(v)
                aucs.append(roc_auc_score(truth, score))
            rows.append(dict(iteration=i, model=name, mean_fold_auc=np.mean(aucs)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = dict(task="detection", interval_s=[-1, 1], protocol="p90_span", bands_hz=BANDS,
                  fs=500, seed=SEED, lr_C=1, lda_shrinkage="auto", threshold=.5,
                  bootstrap=BOOT, shuffles=SHUFFLES)
    (OUT/"config.json").write_text(json.dumps(config, indent=2)+"\n")
    folds, predictions, results = [], [], []
    for fold in range(1, 6):
        train, valid = load("train", fold), load("validation", fold)
        x, meta = train
        assert set(meta.pair_id).isdisjoint(valid[1].pair_id)
        folds.append((train, valid))
        for name in ("LR", "LDA"):
            model = fit(name, x, meta.y)
            pred = predict(model, name, valid)
            predictions.append(pred)
            results.append(dict(model=name, split="validation", fold=fold, **metrics(pred)))
    cv = pd.DataFrame(results)
    print(cv.to_string(index=False), flush=True)
    cv.to_csv(OUT/"fold_metrics.csv",index=False)
    x, meta = load("train", 0)
    models = {name: fit(name, x, meta.y) for name in ("LR", "LDA")}
    for name, model in models.items():
        joblib.dump(model, OUT/f"{name}.joblib")
    reports = []
    for split in ("cross_day", "cross_subject"):
        sample = load(split, 0)
        for name, model in models.items():
            pred = predict(model, name, sample)
            predictions.append(pred)
            ci = bootstrap(pred).quantile([.025, .975])
            reports.append(dict(model=name, split=split, **metrics(pred),
                                auc_low=ci.auc.iloc[0], auc_high=ci.auc.iloc[1],
                                ba_low=ci.balanced_accuracy.iloc[0], ba_high=ci.balanced_accuracy.iloc[1]))
    pd.concat(predictions, ignore_index=True).to_csv(OUT/"predictions.csv", index=False)
    test = pd.DataFrame(reports)
    print(test.to_string(index=False), flush=True)
    test.to_csv(OUT/"test_metrics.csv",index=False)
    null = shuffle_control(folds)
    null.to_csv(OUT/"shuffle.csv", index=False)
    print(null.groupby("model").mean_fold_auc.describe())
    print("Results:", OUT)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
