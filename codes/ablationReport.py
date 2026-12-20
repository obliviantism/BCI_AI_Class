"""Paired, seed-averaged frequency contrasts for Experiment 3."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ablationTrain import PREV, OUT, LAGS, SEEDS, FREQS, CONDITIONS, ADDS
from detectionBaselines import bootstrap, metrics

SPLITS = {"cross_day":"Cross-day · 33 pairs", "cross_subject":"Cross-subject · 13 pairs"}


def summarize():
    rows, absolute, paired = [],[],[]
    for lag in LAGS:
        pred = pd.read_csv(OUT/f"{lag}ms/predictions.csv")
        for split in SPLITS:
            df = pred[pred.split==split].sort_values(["pair_id","y"])
            auc, draws = {}, {}
            for name in CONDITIONS:
                groups = [df[(df.condition==name)&(df.seed==seed)] for seed in SEEDS]
                # bootstrap() uses the same deterministic hour draws on each aligned input.
                auc[name] = np.array([metrics(g)["auc"] for g in groups])
                draws[name] = np.stack([bootstrap(g).auc.values for g in groups])
                lo,hi = np.quantile(draws[name].mean(0),[.025,.975])
                absolute.append(dict(split=split,lag_ms=lag,condition=name,auc=auc[name].mean(),
                                     low=lo,high=hi,pairs=len(groups[0])//2,hours=df.hour.nunique()))
            contrasts = [("removal",str(f),"full",f"drop{f}") for f in FREQS]
            for name,freqs in ADDS.items():
                label = "+".join(map(str,freqs))
                contrasts.extend([("gain",label,name,"matched"),("corrected",label,"edge_"+name,"matched"),
                                  ("edge_change",label,"edge_"+name,name)])
            for kind,label,a,b in contrasts:
                d = auc[a]-auc[b]
                lo,hi = np.quantile((draws[a]-draws[b]).mean(0),[.025,.975])
                meta = dict(split=split,lag_ms=lag,kind=kind,hz=label,first=a,second=b)
                rows.append(dict(**meta,delta=d.mean(),low=lo,high=hi,positive_seeds=int(sum(d>0))))
                paired.extend(dict(**meta,seed=s,delta=v) for s,v in zip(SEEDS,d))
    pd.DataFrame(paired).to_csv(OUT/"seed_differences.csv",index=False)
    pd.DataFrame(absolute).to_csv(OUT/"performance.csv",index=False)
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"contrasts.csv",index=False)
    return results


def heatmap(df):
    d = df[df.kind=="removal"]
    lim = np.ceil(d.delta.abs().max()*20)/20
    fig,axes = plt.subplots(1,2,figsize=(11.2,5.3))
    for ax,(split,title) in zip(axes,SPLITS.items()):
        m = d[d.split==split].pivot(index="hz",columns="lag_ms",values="delta").loc[list(map(str,FREQS)),list(LAGS)]
        im = ax.imshow(m,aspect="auto",cmap="RdBu_r",vmin=-lim,vmax=lim)
        for (i,j),v in np.ndenumerate(m.values):
            ax.text(j,i,f"{v:+.3f}",ha="center",va="center",fontsize=9,
                    color="white" if abs(v)>.62*lim else "#15202b")
        ax.set_xticks(range(6),LAGS)
        ax.set_yticks(range(7),FREQS)
        ax.set_xlabel("Lead time (ms)")
        ax.set_title(title,loc="left",pad=11,fontsize=12)
        ax.tick_params(length=0,pad=6)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Removed center frequency (Hz)")
    fig.subplots_adjust(left=.075,right=.9,bottom=.18,top=.81,wspace=.16)
    fig.colorbar(im,cax=fig.add_axes([.925,.18,.014,.63]))
    fig.suptitle("IND frequency removal   /   full AUROC minus retrained AUROC",x=.05,ha="left",weight="bold")
    fig.text(.05,.025,"Red: performance fell after removal. Blue: performance rose. Each cell averages three paired seeds.",fontsize=10)
    fig.savefig(OUT/"frequency_removal.png",dpi=180)
    plt.close(fig)


def curves(df):
    fig,axes = plt.subplots(2,3,figsize=(11.7,6.5),sharey=True,sharex=True)
    sub = df[df.kind.isin(["gain","corrected"])]
    lim = np.ceil(sub[["low","high"]].abs().max().max()*10)/10
    for i,(split,title) in enumerate(SPLITS.items()):
        for j,label in enumerate(["4","6","4+6"]):
            ax = axes[i,j]
            d = sub[(sub.split==split)&(sub.hz==label)]
            ax.axhline(0,ls=":",color="#657589")
            for kind,color,style in [("gain","#06686b","o-"),("corrected","#b55b27","s--")]:
                r = d[d.kind==kind].sort_values("lag_ms")
                ax.plot(r.lag_ms,r.delta,style,c=color,ms=4,lw=1.7,
                        label="Zero padding" if kind=="gain" else "Edge correction")
                if kind=="gain":
                    ax.fill_between(r.lag_ms.to_numpy(),r.low.to_numpy(),r.high.to_numpy(),color=color,alpha=.13)
            ax.set(ylim=(-lim,lim),xticks=LAGS)
            ax.tick_params(labelsize=8)
            ax.spines[["top","right"]].set_visible(False)
            if i==0:
                ax.set_title("Add "+label+" Hz",loc="left")
            else:
                ax.set_xlabel("Lead time (ms)")
            if j==0:
                ax.set_ylabel(title+"\nAUROC gain")
    fig.suptitle("Low-frequency gain relative to the matched 576-feature control",x=.065,ha="left",weight="bold")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower left",ncol=2,frameon=False,bbox_to_anchor=(.055,0))
    fig.text(.46,.028,"Shading: pointwise 95% hour-block intervals for zero padding.",fontsize=9)
    fig.tight_layout(rect=(.01,.07,1,.965))
    fig.savefig(OUT/"low_frequency.png",dpi=180)
    plt.close(fig)


def matched_sensitivity():
    """Exploratory re-evaluation only, retaining the existing Exp 2 speed pairs."""
    pose = pd.read_csv(PREV/"pose_predictions.csv")
    rows = []
    for lag in LAGS:
        df = pd.read_csv(OUT/f"{lag}ms/predictions.csv")
        for split in SPLITS:
            ids = set(pose[(pose.split==split)&(pose.lag_ms==lag)&pose.matched].pair_id)
            part = df[(df.split==split)&df.pair_id.isin(ids)].sort_values(["pair_id","y"])
            auc, draws = {}, {}
            for name in ["full"]+[f"drop{hz}" for hz in FREQS]:
                groups = [part[(part.condition==name)&(part.seed==s)] for s in SEEDS]
                assert all(len(g)==len(ids)*2 for g in groups)
                auc[name] = np.mean([metrics(g)["auc"] for g in groups])
                draws[name] = np.mean([bootstrap(g).auc.values for g in groups],axis=0)
            for hz in FREQS:
                k = f"drop{hz}"
                low,high = np.quantile(draws["full"]-draws[k],[.025,.975])
                rows.append(dict(split=split,lag_ms=lag,hz=hz,pairs=len(ids),full=auc["full"],
                                 removed=auc[k],delta=auc["full"]-auc[k],low=low,high=high))
    pd.DataFrame(rows).to_csv(OUT/"speed_matched.csv",index=False)


if __name__=="__main__":
    results = summarize()
    matched_sensitivity()
    heatmap(results)
    curves(results)
    print(results.query("split=='cross_day' and lag_ms==500").round(4).to_string(index=False))
