"""AJILE12 detection, single training day. Run in ajile with umap-learn. Set ECOG_PYTHON to override the PyTorch interpreter."""
import numpy as np
import pandas as pd
import os
import sys
import subprocess
import tempfile
from pathlib import Path
from importlib.util import find_spec
from scipy.signal import stft
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "outputs/tokenComparison"
SPLITS = ("train", "cross_day", "cross_subject")
NAMES = ("CWT", "STFT", "Band power", "EEGNet")
SEED = 17


def features(x, model):
    import torch
    from ecog import tokens, FREQS
    wave = tokens(x).numpy()
    z = x.numpy().astype(float)
    z = (z-z.mean(-1,keepdims=True))/z.std(-1,keepdims=True).clip(1e-8)
    f,t,s = stft(z,fs=500,nperseg=128,noverlap=64,nfft=500,
                 window="hann",boundary="zeros",padded=False)
    # Pool by frame centre. All frames use only the 2 s input.
    power = abs(s)**2
    pooled = np.stack([power[..., (t>=i/5)&(t<(i+1)/5)].mean(-1)
                       for i in range(10)], axis=1)
    narrow = pooled[...,list(FREQS)]
    edges = [0,7,13,30,70,150,251]  # include Nyquist, 250 Hz
    bands = np.stack([pooled[...,lo:hi].sum(-1)
                      for lo,hi in zip(edges,edges[1:])],axis=-1)
    with torch.no_grad():
        h = model.temporal(torch.nn.functional.pad(x[:,None],(31,32,0,0)))
        conv = model.tail[:-1](model.spatial(model.bn(h))).numpy()
        torch.testing.assert_close(model.tail[-1](torch.from_numpy(conv)),model(x))
    return [a.reshape(len(x),-1) for a in (wave,narrow,bands,conv)]


def extract():
    import torch
    from windows import AJILEDataset
    from ecog import EEGNet
    torch.set_num_threads(3)
    model = EEGNet()
    model.load_state_dict(torch.load(ROOT/f"outputs/experiment1/deep/EEGNet_{SEED}.pt",
                                     map_location="cpu",weights_only=True))
    model.eval()
    tables, batches = [], []
    for split in SPLITS:
        ds = AJILEDataset(split,task="detection",lag_ms=None)
        tables.append(ds.rows[["pair_id","session","anchor_s","label"]].assign(split=split))
        for i in range(0,len(ds),8):
            batches.append(features(torch.stack([ds[j]["x"] for j in range(i,min(i+8,len(ds)))]),model))
        print(split,len(ds),flush=True)
    return pd.concat(tables,ignore_index=True), [np.concatenate(a) for a in zip(*batches)]


def project(x, n):
    import umap
    reducer = umap.UMAP(compatibility_layout=True, n_neighbors=15, min_dist=0.1, n_components=2,
                        metric="euclidean", random_state=SEED, transform_seed=SEED, n_jobs=1)
    train = reducer.fit_transform(x[:n])
    if n == len(x):
        return train
    return np.vstack((train,reducer.transform(x[n:])))


def load_features():
    if find_spec("torch") and "ECOG_PYTHON" not in os.environ:
        return extract()
    python = os.environ.get("ECOG_PYTHON", Path(sys.prefix).parent/"PodcastECoG/bin/python")
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([python, __file__, "--extract", folder], check=True)
        with np.load(Path(folder)/"features.npz") as data:
            return pd.read_csv(Path(folder)/"samples.csv"), [data[key] for key in NAMES]


def report(meta, arrays, independent=False):
    import umap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    y = meta.label.to_numpy()
    n = (meta.split=="train").sum()
    assert (meta.split.iloc[:n]=="train").all()
    fig,axes = plt.subplots(4,3,figsize=(10,10),sharex=not independent and "row",sharey=not independent and "row")
    fig.subplots_adjust(left=.145,right=.977,bottom=.09,top=.865,hspace=.24,wspace=.09)
    colors = ["#1876A6","#DD641D"]
    ink = "#162F43"
    fig.text(.032,.958,"Movement vs. rest in AJILE12",size=20,weight="bold",color=ink)
    fig.text(.033,.929,"ECoG movement detection   /   2 s around onset   /   64 channels",size=11,color="#466376")
    fig.legend([Line2D([],[],marker="o",color=c,lw=0) for c in colors],
               ["Rest","Move"],loc="upper right",bbox_to_anchor=(.99,.983),frameon=False,ncol=2)
    scores,frames = [],[]
    for row,(name,raw) in enumerate(zip(NAMES,arrays)):
        x = StandardScaler().fit(raw[:n]).transform(raw)
        clf = LogisticRegression(C=1,max_iter=2000,solver="liblinear",random_state=SEED).fit(x[:n],y[:n])
        score = np.einsum("ij,j->i",x,clf.coef_[0])+clf.intercept_[0]
        assert np.isfinite(score).all()
        if independent:
            xy = np.empty((len(x),2))
            for split in SPLITS:
                mask = (meta.split==split).to_numpy()
                xy[mask] = project(x[mask],mask.sum())
        else:
            xy = project(x,n)
        assert np.isfinite(xy).all()
        frames.append(meta.assign(method=name,u1=xy[:,0],u2=xy[:,1],score=score))
        for col,(split,title) in enumerate(zip(SPLITS,["Train  ·  S01 D3","Cross-day  ·  S01 D4","Cross-subject  ·  S02 D3"])):
            mask = (meta.split==split).to_numpy()
            ax = axes[row,col]
            if row==0:
                ax.set_title(f"{title}   (n={mask.sum()})",fontsize=10,color=ink,pad=10,weight="bold")
            if col==0:
                ax.set_ylabel(name+"\n"+f"{x.shape[1]:,} features",rotation=0,ha="right",va="center",labelpad=10,color=ink,fontsize=10)
            else:
                auc = roc_auc_score(y[mask],score[mask])
                scores.append(dict(method=name,split=split,n=mask.sum(),auc=auc))
                ax.text(.5,-.035,f"Linear AUROC  {auc:.3f}",ha="center",va="top",transform=ax.transAxes,fontsize=9,color=ink)
            ax.set_facecolor("#F4F7F9")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.margins(.09)
            ax.scatter(*xy[mask].T,c=np.array(colors)[y[mask].astype(int)],s=24,alpha=.83,edgecolors="white",linewidths=.45)
    note = "Each panel fitted separately. Axes are not aligned." if independent else "Training coordinates fixed within each row."
    fig.text(.033,.034,f"umap-learn {umap.__version__}   /   "+note+" Linear probes use the original features.",color=ink,fontsize=9)
    fig.text(.033,.015,"EEGNet uses supervised convolutional features (seed 17). The three spectral representations use fixed filters.",color=ink,fontsize=9)
    stem = "independent" if independent else "tokenComparison"
    pd.concat(frames).to_csv(OUT/(stem+"Coordinates.csv"),index=False)
    df = pd.DataFrame(scores)
    print(df)
    df.to_csv(OUT/"metrics.csv",index=False)
    fig.savefig(OUT/(stem+".png"),dpi=220)
    fig.savefig(OUT/(stem+".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--extract"]:
        folder = Path(sys.argv[2])
        meta, arrays = extract()
        meta.to_csv(folder/"samples.csv", index=False)
        np.savez(folder/"features.npz", **dict(zip(NAMES, arrays)))
        sys.exit(0)
    OUT.mkdir(exist_ok=True)
    data = load_features()
    report(*data)
    report(*data, independent=True)
