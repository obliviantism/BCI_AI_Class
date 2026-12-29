"""Replay existing fixed-lead LR/LDA on a 125 ms grid, without fitting on test data.

Run with the ajile environment. Each eligible grid point needs 2 s of prior
signal and 1 s of known follow-up in a contiguous labelled awake interval.
Only the history supplies features. Scoring uses all reaches, not paired ones.
"""
import time
import h5py
import joblib
import numpy as np
import pandas as pd
from scipy.fft import rfft
from scipy.signal.windows import hann
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from detectionBaselines import BANDS, features
from windows import ROOT, source

DEST = ROOT / "outputs/supplement"
LEADS = (250, 500, 1000)
TEST = {"cross_day": "sub-01_ses-4", "cross_subject": "sub-02_ses-3"}
RUNS = {"single": ROOT/"outputs", "double": ROOT/"outputs/multiday/outputs"}
TAPER = hann(1000, sym=False)
SCALE = 2 * 0.5 / (500 * np.sum(TAPER**2))


def power(x):
    z = x.astype(float)
    z -= z.mean(-1, keepdims=True)
    z *= TAPER
    p = np.abs(rfft(z, axis=-1, workers=2, overwrite_x=True)[..., :300])**2
    v = np.stack([p[..., 2*a:2*b].sum(-1) for a, b in BANDS], axis=-1)*SCALE
    return np.log(v.clip(1e-12)).reshape(len(x), -1)


def get_models():
    models = {}
    for mode, folder in RUNS.items():
        for lead in LEADS:
            for name in ('LR', 'LDA'):
                models[mode, lead, name] = joblib.load(folder/'experiment2'/f'{lead}ms'/f'{name}.joblib')
    return models


def eligible(f):
    ep = f["intervals/epochs"]
    a, b, labels = ep["start_time"][:], ep["stop_time"][:], ep["labels"].asstr()[:]
    assert a[0] == 0 and np.array_equal(a[1:], b[:-1])
    awake = np.array([bool(s) and not s.startswith(("Blocklist", "Sleep")) for s in labels])
    start = a[awake & ~np.r_[False, awake[:-1]]]
    end = b[awake & ~np.r_[awake[1:], False]]
    rows = [np.arange(int(np.ceil((i+2)*8)), int(np.floor((j-1)*8))+1, dtype=np.int64)
            for i, j in zip(start, end) if j-i >= 3]
    return np.concatenate(rows)


def scan(split, models):
    path, cols, _ = source(TEST[split])
    ys, grid = [], []
    with h5py.File(path, 'r') as f:
        x = f["acquisition/ElectricalSeries/data"]
        assert f['acquisition/ElectricalSeries/starting_time'].attrs['rate'] == 500
        assert x.attrs['conversion'] == 1e-6
        onsets = np.rint(f["intervals/reaches/start_time"][:] * 1000).astype(np.int64)
        assert np.all(np.diff(onsets) > 0)
        ticks = eligible(f)
        # First sample not earlier than decision time, alternating 62/63-sample strides.
        stops = (125 * ticks + 1)//2
        assert np.all((stops-1)*2 < ticks*125) and np.all(stops*2 >= ticks*125)
        print(split, len(ticks), "candidate ticks", flush=True)
        chunk = x.chunks[0]
        before = time.monotonic()
        for ci in np.unique((stops-1)//chunk):
            pos = np.flatnonzero((stops-1)//chunk == ci)
            left = max(0, int(ci)*chunk-1000)
            raw = np.ascontiguousarray(x[left:(int(ci)+1)*chunk, :][:, cols].T)
            bad = (~np.isfinite(raw)).any(0) | (raw == 0).all(0)
            count = np.r_[0, bad.cumsum()]
            k = stops[pos]-left
            pos = pos[count[k] == count[k-1000]]
            windows = np.lib.stride_tricks.sliding_window_view(raw, 1000, axis=-1)
            for j in range(0, len(pos), 32):
                batch = pos[j:j+32]
                xx = windows[:, stops[batch]-left-1000, :].transpose(1,0,2)
                ok = (np.ptp(xx, axis=-1) > 0).all(1)
                if not ok.any():
                    continue
                feat = power(xx[ok])
                if not grid or (j == 0 and ci % 20 == 0):
                    np.testing.assert_allclose(feat[:2], features(xx[ok][:2]), atol=1e-8, rtol=1e-8)
                scores = np.column_stack([m.decision_function(feat) for m in models.values()])
                assert np.isfinite(scores).all()
                grid.append(ticks[batch[ok]])
                ys.append(scores)
            if ci % 30 == 0:
                print(split, int(ci), 'of 512', round(time.monotonic()-before, 1), 'seconds', flush=True)
    t = np.concatenate(grid)
    assert np.all(np.diff(t) >= 1)
    return t, np.vstack(ys), onsets


def metrics(split, t, scores, onsets, keys):
    ms = t*125
    hours = len(ms)/28800
    ids = np.searchsorted(onsets, ms, side='left')
    ahead = np.r_[onsets, 10**10][ids] - ms
    rows = []
    for (mode, h, model), s in zip(keys, scores.T):
        positive = ahead < h
        active = s >= 0
        alarm = active & np.r_[True, (np.diff(t) > 1) | ~active[:-1]]
        n_event = len(np.unique(ids[positive]))
        hit = len(np.unique(ids[positive & alarm]))
        fp = int((alarm & ~positive).sum())
        rows.append(dict(split=split, mode=mode, model=model, horizon_ms=h, hours=hours,
                         windows=len(t), positive=int(positive.sum()), prevalence=positive.mean(),
                         ap=average_precision_score(positive,s), auc=roc_auc_score(positive,s),
                         positive_time=active.mean(), alarms=int(alarm.sum()), false_alarms=fp,
                         fa_per_hour=fp/hours, events=n_event, hits=hit, recall=hit/n_event))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        classifiers = get_models()
        data = []
        for test in TEST:
            ticks, vals, times = scan(test, classifiers)
            result = metrics(test, ticks, vals, times, classifiers)
            print(result.round(5).to_string(index=False), flush=True)
            data.append(result)
            pd.concat(data, ignore_index=True).to_csv(DEST/'continuous.csv', index=False)
