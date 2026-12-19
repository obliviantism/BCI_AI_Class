"""Negative control only: fixed epochs and one seed for deep label-swap checks."""
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from train_detection import prepare, train, evaluate
from train_anticipation import OUT


def main():
    epochs = json.loads((OUT/"500ms/config.json").read_text())["epochs"]
    data, groups = prepare([(s,f) for f in range(1,6) for s in ("train","validation")],500)
    rng = np.random.default_rng(17)
    results = []
    for iteration in range(10):
        flip = rng.integers(2,size=24)
        for name in ("IND","EEGNet"):
            scores = []
            for fold in range(1,6):
                idx,tr = groups["train",fold]
                vidx,val = groups["validation",fold]
                shuffled = tr.assign(y=tr.y.to_numpy() ^ flip[tr.hour.to_numpy()])
                truth = val.y.to_numpy() ^ flip[val.hour.to_numpy()]
                model,_,_ = train(name,17,data[name],(idx,shuffled),epochs[name])
                scores.append(roc_auc_score(truth,evaluate(model,data[name],vidx)))
            results.append(dict(model=name,iteration=iteration,mean_fold_auc=np.mean(scores)))
    pd.DataFrame(results).to_csv(OUT/"deep_shuffle_500ms.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    main()
