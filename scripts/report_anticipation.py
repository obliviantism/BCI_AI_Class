"""Hour-paired inference for the prespecified contrast, plus descriptive curves."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train_anticipation import OUT
from ajile_dataset import LAGS
from run_baselines import bootstrap, metrics
from compare_detection import summarize, ORDER


def primary(df):
    d = df[df.split=="cross_day"].sort_values(["pair_id","y"])
    lr = d[d.model=="LR"]
    ind = [g for _,g in d[d.model=="IND"].groupby("seed")]
    assert len(ind)==3 and all(np.array_equal(g.pair_id,lr.pair_id) for g in ind)
    delta = np.mean([bootstrap(g).auc.values for g in ind],axis=0)-bootstrap(lr).auc.values
    low, high = np.quantile(delta,[.025,.975])
    # Swap whole hours, using the SAME swap mask for all IND seeds. Compare logits.
    h,idx = np.unique(lr.hour,return_inverse=True)
    y = lr.y.values.astype(bool)
    a = np.stack([g.score.values for g in ind])
    b = lr.score.values
    def contrast(mask):
        def auc(s):
            diff = s[:,:,y,None]-s[:,:,~y][:,:,None,:]
            return ((diff>0).mean(axis=(1,2,3))+.5*(diff==0).mean(axis=(1,2,3)))
        swap = mask[:,None,idx]
        return auc(np.where(swap,b,a))-auc(np.where(swap,a,b))
    obs = contrast(np.zeros((1,len(h)),bool))[0]
    rng = np.random.default_rng(17)
    null = contrast(rng.integers(2,size=(1000,len(h))))
    exact = contrast((np.arange(2**len(h))[:,None]>>np.arange(len(h))) & 1)
    assert np.isclose(obs,np.mean([metrics(g)["auc"] for g in ind])-metrics(lr)["auc"])
    return dict(lag_ms=500,pairs=len(lr)//2,hours=len(h),delta_auc=obs,low=low,high=high,
                p_1000=(1+(np.abs(null)>=abs(obs)-1e-12).sum())/1001,
                p_exact=(np.abs(exact)>=abs(obs)-1e-12).mean())


def speed_subset(df,pose):
    rows = []
    for split,t in pose.groupby("split"):
        ids = set(t[t.matched].pair_id)
        sub = df[(df.split==split)&df.pair_id.isin(ids)]
        for name,g in sub.groupby("model"):
            auc = np.mean([metrics(v)["auc"] for _,v in g.groupby("seed")])
            rows.append(dict(split=split,model=name,pairs=len(ids),auc=auc))
        rows.append(dict(split=split,model="pose_LR",pairs=len(ids),auc=metrics(t[t.matched])["auc"]))
    return pd.DataFrame(rows)


def plot(table,pose):
    fig,axes = plt.subplots(2,2,figsize=(11,7.6),sharex=True,sharey=True)
    colors = dict(LR="#305688",LDA="#995419",EEGNet="#8055a3",IND="#007b69")
    for col,(split,title) in enumerate([("cross_day","Cross-day · 33 pairs"),
                                        ("cross_subject","Cross-subject · 13 pairs")]):
        axes[0,col].set_title(title,loc="left",pad=10,weight="bold")
        for row,models in enumerate([("LR","IND"),("LDA","EEGNet")]):
            ax = axes[row,col]
            ax.axhline(.5,ls="--",color="#6b7280",lw=1)
            ax.axvline(500,color="#b2bac5",ls=":",lw=1.1)
            for name in models:
                r = table[(table.split==split)&(table.model==name)].sort_values("lag_ms")
                x = r.lag_ms.to_numpy()
                ax.fill_between(x,r.auc_low.to_numpy(),r.auc_high.to_numpy(),color=colors[name],alpha=.12)
                ax.plot(x,r.auc.values,"o-",lw=2,ms=4,color=colors[name],label=name)
            s = pose[pose.split==split].sort_values("lag_ms")
            ax.plot(s.lag_ms,s.auc,"--",color="#444",lw=1.2,label="Wrist speed")
            ax.set(ylim=(.1,.96),xticks=LAGS,yticks=[.2,.4,.5,.6,.8])
            ax.spines[["right","top"]].set_visible(False)
            ax.legend(loc="upper right",ncol=3,frameon=False,fontsize=9)
            if not col:
                ax.set_ylabel("AUROC")
            if row:
                ax.set_xlabel("Lead time (ms)")
    fig.suptitle("Wrist movement anticipation   /   2 s of preceding activity",x=.055,ha="left",weight="bold")
    fig.text(.055,.02,"Shading: 95% hour-block intervals for ECoG models. Vertical line: 500 ms. Deep models: mean of three seeds.",fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.96))
    fig.savefig(OUT/"anticipation.png",dpi=180)
    plt.close(fig)


def main():
    pose = pd.read_csv(OUT/"pose_predictions.csv")
    results, matched = [],[]
    for lag in LAGS:
        p = pd.read_csv(OUT/f"{lag}ms/all_predictions.csv")
        results.append(summarize(p).assign(lag_ms=lag))
        matched.append(speed_subset(p,pose[pose.lag_ms==lag]).assign(lag_ms=lag))
        if lag==500:
            summary = primary(p)
            print(summary)
            pd.DataFrame([summary]).to_csv(OUT/"primary.csv",index=False)
    table = pd.concat(results,ignore_index=True)
    table.to_csv(OUT/"comparison.csv",index=False)
    pd.concat(matched,ignore_index=True).to_csv(OUT/"speed_matched.csv",index=False)
    print(table.pivot(index=["split","lag_ms"],columns="model",values="auc").round(4))
    plot(table,pd.read_csv(OUT/"pose_metrics.csv"))


if __name__=="__main__":
    main()
