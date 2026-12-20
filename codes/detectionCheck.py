"""Verify power estimates, saved predictions and hour-block intervals. Plot results."""
import joblib
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from detectionBaselines import OUT, features, load, BOOT, SEED


def check():
    for i, hz in enumerate([6, 10, 20, 40, 100]):
        tone = 10 + np.sin(2*np.pi*hz*np.arange(1000)/500)
        power = np.exp(features(np.tile(tone, (1, 64, 1)))).reshape(64, 5)
        assert (power.argmax(1) == i).all() and np.allclose(power[:, i], .5)
    pred = pd.read_csv(OUT/"predictions.csv")
    cv = pd.read_csv(OUT/"fold_metrics.csv")
    test = pd.read_csv(OUT/"test_metrics.csv")
    assert np.isfinite(pred[["probability","score"]]).all().all()
    assert not pred.duplicated(["model","session","pair_id","y"]).any()
    for table in (cv, test):
        for r in table.itertuples():
            p = pred[(pred.model == r.model) & (pred.split == r.split) &
                     (pred.fold == getattr(r, "fold", 0))]
            assert len(p) == r.samples
            assert np.isclose(roc_auc_score(p.y,p.score),r.auc)
            assert np.isclose(balanced_accuracy_score(p.y,p.prediction),r.balanced_accuracy)
            if r.split == "validation":
                continue
            x, meta = load(r.split,0)
            model = joblib.load(OUT/f"{r.model}.joblib")
            np.testing.assert_array_equal(meta.pair_id,p.pair_id)
            np.testing.assert_allclose(model.predict_proba(x)[:,1], p.probability, atol=1e-12)
            # Independent bootstrap using ranks on explicitly resampled observations.
            groups = [g for _,g in p.groupby("hour")]
            counts = np.random.default_rng(SEED).multinomial(r.hours, np.ones(r.hours)/r.hours, BOOT)
            arrays = [g[["y","score","prediction"]].to_numpy() for g in groups]
            scores = []
            for c in counts:
                y,s,label = np.concatenate([a for a,n in zip(arrays,c) for _ in range(n)]).T
                n = int(y.sum())
                auc = (rankdata(s)[y==1].sum()-n*(n+1)/2)/(n*n)
                scores.append([auc, (y==label).mean()])
            np.testing.assert_allclose(np.quantile(scores,[.025,.975],axis=0),
                                       [[r.auc_low,r.ba_low],[r.auc_high,r.ba_high]])
    return cv, test


def plot(cv, test):
    fig, axes = plt.subplots(1,2,figsize=(10,4.4),gridspec_kw={"width_ratios":[1.15,1]})
    for name, color, offset in [("LR","#1266a0",-.07),("LDA","#c85824",.07)]:
        v = cv[cv.model == name]
        axes[0].scatter(v.fold+offset,v.auc,color=color,label=name,s=45)
        for j, split in enumerate(["cross_day","cross_subject"]):
            r = test[(test.model==name)&(test.split==split)].iloc[0]
            axes[1].errorbar(j+offset,r.auc,yerr=[[r.auc-r.auc_low],[r.auc_high-r.auc]],
                             fmt="o",capsize=5,color=color,ms=7,lw=2)
    for ax in axes:
        ax.set_ylim(.2,1.03)
        ax.set_yticks(np.arange(.2,1.01,.1))
        ax.grid(axis="y",alpha=.18)
        ax.axhline(.5,ls="--",color="#707884",lw=1)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set(xlim=(.5,5.5),xticks=range(1,6),xlabel="Validation fold",ylabel="AUROC")
    axes[0].legend(frameon=False,loc="lower left",ncol=2)
    axes[1].set_xlim(-.48,1.48)
    axes[1].set_xticks([0,1],["Cross-day\n33 pairs · 9 hours","Cross-subject\n13 pairs · 6 hours"])
    axes[0].set_title("Blocked validation",loc="left")
    axes[1].set_title("Held-out recordings",loc="left")
    fig.suptitle("Wrist movement detection  |  −1 to +1 s",x=.07,ha="left",weight="bold")
    fig.text(.07,.025,"Dashed line: chance. Intervals: 95% hour-block bootstrap (2,000 draws).",fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.98))
    fig.savefig(OUT/"detection.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(*check())
    print("Checks passed")
