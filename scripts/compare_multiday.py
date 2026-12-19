"""Paired comparisons on identical test observations for the three experiments."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ajile_dataset import LAGS
from run_baselines import bootstrap,metrics

KEYS = ["session","pair_id","hour","y","start_sample","stop_sample","seed"]
NAMES = ["LR","LDA","EEGNet","IND"]


def read(base,exp,lag):
    path=base/f"experiment{exp}"
    if exp==1:
        df=pd.concat([pd.read_csv(path/"baselines/predictions.csv").assign(seed=0),
                      pd.read_csv(path/"deep/predictions.csv")])
    elif exp==2:
        df=pd.read_csv(path/f"{lag}ms/all_predictions.csv")
    else:
        df=pd.read_csv(path/f"{lag}ms/predictions.csv")
        df["model"]=df.condition
    return df[df.fold==0]


def summarize(df):
    stats=[]
    draws=[]
    for _,g in df.groupby("seed"):
        stats.append(metrics(g)["auc"])
        draws.append(bootstrap(g).auc.values)
    return np.mean(stats),np.mean(draws,axis=0)


def compare(root,out):
    rows=[]
    for exp in (1,2,3):
        for lag in ([-1] if exp==1 else LAGS):
            a,b=[read(base,exp,lag) for base in (root/"outputs",out/"outputs")]
            for (split,name),first in a.groupby(["split","model"]):
                second=b[(b.split==split)&(b.model==name)]
                first,second=[x.sort_values(KEYS) for x in (first,second)]
                assert first.set_index(KEYS).index.is_unique
                pd.testing.assert_frame_equal(first[KEYS].reset_index(drop=True),
                                              second[KEYS].reset_index(drop=True))
                old,u=summarize(first)
                new,v=summarize(second)
                lo,hi=np.quantile(v-u,[.025,.975])
                rows.append(dict(experiment=exp,split=split,model=name,lag_ms=lag,
                                 auc_single=old,auc_multi=new,gain=new-old,low=lo,high=hi))
    return pd.DataFrame(rows)


def plot(df,out):
    fig,axes=plt.subplots(2,4,figsize=(13.5,6),sharex=True,sharey=True)
    for i,split in enumerate(["cross_day","cross_subject"]):
        for j,name in enumerate(NAMES):
            ax=axes[i,j]
            d=df[(df.experiment==2)&(df.split==split)&(df.model==name)]
            ax.axhline(.5,ls=":",color="#666")
            ax.axvline(500,color="#bbc6cf",lw=1)
            for field,title,color in [("auc_single","Day 3 · 78 pairs","#78828e"),
                                      ("auc_multi","Days 3 + 5 · 210 pairs","#00766e")]:
                ax.plot(d.lag_ms,d[field],"o-",label=title,c=color,ms=4)
            ax.set_ylim(.23,.87)
            ax.spines[["top","right"]].set_visible(False)
            if i==0:
                ax.set_title(name,weight="bold")
            else:
                ax.set_xlabel("Lead time (ms)")
            if j==0:
                ax.set_ylabel(("Cross-day" if not i else "Cross-subject")+" AUROC")
            ax.set_xticks([0,500,1000,1500])
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=2,frameon=False,loc="upper right")
    fig.suptitle("Movement anticipation on unchanged test pairs",x=.05,ha="left",weight="bold")
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(out/"outputs/training_gain.png",dpi=175)
    plt.close(fig)


def compare_removals(root,out):
    keys=["split","lag_ms","kind","hz"]
    tables=[pd.read_csv(p/"outputs/experiment3/contrasts.csv") for p in (root,out)]
    paired=tables[0].merge(tables[1],on=keys,suffixes=("_single","_multi"),validate="one_to_one")
    paired["change"]=paired.delta_multi-paired.delta_single
    paired.to_csv(out/"outputs/contrast_change.csv",index=False)
    d=paired.query("kind=='removal' and split=='cross_day'").copy()
    d["hz"]=d.hz.astype(int)
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    lim=max(d.delta_single.abs().max(),d.delta_multi.abs().max())
    for ax,field,title in zip(axes,["delta_single","delta_multi"],["Day 3 · 78 training pairs","Days 3 + 5 · 210 training pairs"]):
        matrix=d.pivot(index="hz",columns="lag_ms",values=field)
        im=ax.imshow(matrix,aspect="auto",cmap="RdBu_r",vmin=-lim,vmax=lim)
        for (i,j),value in np.ndenumerate(matrix.values):
            ax.text(j,i,f"{value:+.3f}",ha="center",va="center",fontsize=9,
                    color="white" if abs(value)>.63*lim else "#162033")
        ax.set_xticks(range(6),LAGS)
        ax.set_yticks(range(7),matrix.index)
        ax.set_title(title,loc="left")
        ax.set_xlabel("Lead time (ms)")
    axes[0].set_ylabel("Removed frequency (Hz)")
    fig.subplots_adjust(left=.075,right=.9,bottom=.19,top=.81,wspace=.15)
    fig.colorbar(im,cax=fig.add_axes([.92,.19,.014,.62]))
    fig.suptitle("Cross-day IND   /   AUROC before minus after frequency removal",x=.04,ha="left",weight="bold")
    fig.text(.05,.025,"Red: removal reduced AUROC. Blue: removal increased AUROC. Both panels use the same 33 test pairs.")
    fig.savefig(out/"outputs/removal_change.png",dpi=175)
    plt.close(fig)


def report(root,out):
    df=compare(root,out)
    df.to_csv(out/"outputs/training_gain.csv",index=False)
    plot(df,out)
    compare_removals(root,out)
    print(df.query("split=='cross_day' and (experiment==1 or (experiment==2 and lag_ms==500))").round(4))


if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=root/"outputs/multiday")
    report(root,parser.parse_args().out)
