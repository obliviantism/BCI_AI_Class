"""Wrist-history diagnostics and blocked label-shuffle control for Experiment 2."""
import h5py
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from ajile_dataset import DATA, MANIFEST, LAGS
from train_anticipation import OUT
from run_baselines import fit, metrics, predict, load, shuffle_control


def history(xy, meta, lag):
    ms = np.rint(meta.anchor_s.to_numpy()*1000).astype(int)-lag
    end = (ms*30+999)//1000
    assert np.all((end-1)*1000 < ms*30)
    # Use only the 60 frames inside the window. The first frame has no preceding velocity.
    paths = xy[end[:,None]+np.arange(-60,0)]
    speed = np.linalg.norm(np.diff(paths,axis=1),axis=-1)*30
    assert np.isfinite(speed).all()
    bins = [a.mean(1) for a in np.array_split(speed,10,axis=1)]
    return np.log1p(np.concatenate(bins,axis=1)), speed.mean(1)


def behavior():
    samples = pd.read_csv(MANIFEST/"samples.csv")
    models, rows, reports = {}, [], []
    for name,meta in samples.groupby("session",sort=True):
        meta = meta.rename(columns={"label":"y"}).reset_index(drop=True)
        split = {"sub-01_ses-3":"train","sub-01_ses-4":"cross_day","sub-02_ses-3":"cross_subject"}[name]
        with h5py.File(DATA/"raw"/f"{name}_behavior+ecephys.nwb","r") as f:
            xy = np.stack([f[f"processing/behavior/Position/{w}_Wrist/data"][:] for w in "LR"],axis=1)
        for lag in LAGS:
            x,avg = history(xy,meta,lag)
            if split=="train":
                models[lag] = fit("LR",x,meta.y)
                continue
            m = meta[["pair_id","y","hour","anchor_s"]].assign(split=split,lag_ms=lag,
                       left_px_s=avg[:,0],right_px_s=avg[:,1])
            # Retain the original pair if the two mean speeds agree within a factor of two
            # for each wrist (1 px/s offset stabilizes near-zero ratios).
            z = np.log1p(m[["left_px_s","right_px_s"]]).groupby(m.pair_id)
            m["matched"] = ((z.transform("max")-z.transform("min"))<=np.log(2)).all(axis=1)
            pred = predict(models[lag],"pose_LR",(x,m))
            rows.append(pred)
            reports.append(dict(split=split,lag_ms=lag,matched_pairs=m.matched.sum()//2,**metrics(pred)))
    pd.concat(rows).to_csv(OUT/"pose_predictions.csv",index=False)
    pd.DataFrame(reports).to_csv(OUT/"pose_metrics.csv",index=False)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        behavior()
        folds = [(load("train",f,500),load("validation",f,500)) for f in range(1,6)]
        shuffle_control(folds).to_csv(OUT/"shuffle_500ms.csv",index=False)
