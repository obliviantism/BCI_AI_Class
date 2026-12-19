"""Experiment 2: fit all four classifiers independently at each lead."""
import argparse
import joblib
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from ajile_dataset import LAGS, ROOT
from train_detection import main as deep
from run_baselines import fit, predict, load, metrics

OUT = ROOT/"outputs/experiment2"


def run(lag):
    folder = OUT/f"{lag}ms"
    folder.mkdir(exist_ok=True,parents=True)
    print("Starting",lag,flush=True)
    deep(lag,folder)
    preds = []
    for fold in range(6):
        x, meta = load("train",fold,lag)
        sets = {s:load(s,fold,lag) for s in (["validation"] if fold else ["cross_day","cross_subject"])}
        for name in ("LR","LDA"):
            model = fit(name,x,meta.y)
            if not fold:
                joblib.dump(model,folder/f"{name}.joblib")
            for data in sets.values():
                preds.append(predict(model,name,data).assign(seed=0))
    df = pd.concat(preds+[pd.read_csv(folder/"predictions.csv")],ignore_index=True)
    df["lag_ms"] = lag
    df.to_csv(folder/"all_predictions.csv",index=False)
    rows = [dict(model=m,seed=s,split=k,fold=f,lag_ms=lag,**metrics(g))
            for (m,s,k,f),g in df.groupby(["model","seed","split","fold"])]
    pd.DataFrame(rows).to_csv(folder/"all_metrics.csv",index=False)
    print("Finished",lag,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lags",type=int,choices=LAGS,nargs="+",default=LAGS)
    args = parser.parse_args()
    torch.backends.nnpack.set_flags(False)
    with threadpool_limits(limits=1,user_api="blas"):
        torch.set_num_threads(2)
        for lag in args.lags:
            run(lag)
