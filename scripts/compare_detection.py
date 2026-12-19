"""Compare identical windows. Average metrics over seeds, not predictions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from train_detection import OUT, SEEDS, prepare, evaluate
from motor_models import EEGNet, IND
from run_baselines import bootstrap,metrics

ORDER = ["LR","LDA","EEGNet","IND"]
SPLITS = ["validation","cross_day","cross_subject"]


def verify(pred):
    keys = ["session","pair_id","fold","split","y","hour","start_sample","stop_sample"]
    ref = pred[pred.model=="LR"].set_index(keys).sort_index().index
    assert ref.is_unique
    for _,g in pred.groupby(["model","seed"]):
        assert ref.equals(g.set_index(keys).sort_index().index)
    assert np.isfinite(pred.score).all()
    assert (pred.prediction==(pred.score>=0)).all()
    data, groups = prepare([("cross_day",0),("cross_subject",0)])
    for name,cls in [("EEGNet",EEGNet),("IND",IND)]:
        net = cls()
        print(name,sum(p.numel() for p in net.parameters()),"parameters")
        for seed in SEEDS:
            net.load_state_dict(torch.load(OUT/f"{name}_{seed}.pt",map_location="cpu",weights_only=True))
            for (split,_),(idx,meta) in groups.items():
                g = pred[(pred.model==name)&(pred.seed==seed)&(pred.split==split)]
                np.testing.assert_array_equal(meta.pair_id,g.pair_id)
                # Direct EEGNet convolution here, independent of the FFT training path.
                actual = evaluate(net,data[name],idx)
                np.testing.assert_allclose(actual,g.score,atol=2e-4,rtol=1e-4)
                np.testing.assert_array_equal(actual>=0,g.prediction)


def summarize(pred):
    rows = []
    for name in ORDER:
        for split in SPLITS:
            group = pred[(pred.model==name)&(pred.split==split)]
            results, intervals = [], []
            for _,g in group.groupby("seed"):
                folds = [metrics(part) for _,part in g.groupby("fold")]
                results.append(pd.DataFrame(folds)[["auc","balanced_accuracy"]].mean())
                if split!="validation":
                    intervals.append(bootstrap(g.sort_values(["pair_id","y"])).values)
            scores = pd.DataFrame(results)
            d = dict(model=name,split=split,pairs=len(g)//2,hours=g.hour.nunique(),
                     seeds=len(scores),auc=scores.auc.mean(),balanced_accuracy=scores.balanced_accuracy.mean(),
                     auc_seed_min=scores.auc.min(),auc_seed_max=scores.auc.max())
            if intervals:
                low, high = np.quantile(np.mean(intervals,axis=0),[.025,.975],axis=0)
                d.update(auc_low=low[0],auc_high=high[0],ba_low=low[1],ba_high=high[1])
            rows.append(d)
    return pd.DataFrame(rows)


def plot(df):
    fig,axes = plt.subplots(1,3,figsize=(11,4.1),sharey=True)
    for ax,split,title in zip(axes,SPLITS,["Validation · 5 folds","Cross-day · 33 pairs","Cross-subject · 13 pairs"]):
        ax.set_title(title,loc="left",fontsize=12,pad=12)
        ax.axvline(.5,ls="--",color="#89929b",lw=1)
        for i,name in enumerate(ORDER):
            r = df[(df.model==name)&(df.split==split)].iloc[0]
            c = ["#56708d","#56708d","#007c73","#007c73"][i]
            if split!="validation":
                ax.hlines(3-i,r.auc_low,r.auc_high,color=c,linewidth=2)
            ax.scatter(r.auc,3-i,s=54,color=c,zorder=3)
            ax.text(1.01,3-i,f"{r.auc:.3f}",va="center",fontsize=10,color=c)
        ax.set(xlim=(0,1.19),ylim=(-.55,3.55),xticks=[0,.25,.5,.75,1],xlabel="AUROC")
        ax.set_yticks(range(4),ORDER[::-1])
        ax.grid(axis="y",alpha=.16)
        ax.spines[["left","right","top"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    fig.suptitle("Wrist movement detection   /   −1 to +1 s",x=.025,ha="left",weight="bold")
    fig.text(.025,.025,"EEGNet and IND: mean of three seeds. Held-out intervals: 95% hour-block bootstrap. Dashed line: chance.",fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.98))
    fig.savefig(OUT.parent/"comparison.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.nnpack.set_flags(False)
    pred = pd.concat([pd.read_csv(OUT.parent/"baselines/predictions.csv").assign(seed=0),
                      pd.read_csv(OUT/"predictions.csv")],ignore_index=True)
    verify(pred)
    table = summarize(pred)
    print(table.round(4).to_string(index=False))
    table.to_csv(OUT.parent/"comparison.csv",index=False)
    plot(table)
