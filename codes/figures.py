"""Rebuild multiday figures from recorded predictions without refitting."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde
from detectionBaselines import bootstrap,metrics

root=Path(__file__).resolve().parents[1]/'outputs/multiday/outputs'
out=root/'figures'
out.mkdir(exist_ok=True)
ink='#182939'
muted='#536476'
colors=['#3466A3','#C36B27','#8662A5','#008778']
names=['LR','LDA','EEGNet','IND']
splits=['validation','cross_day','cross_subject']
titles=['Blocked validation','Cross-day','Cross-subject']
sub=['5 temporal folds','33 pairs   /   9 hour blocks','13 pairs   /   6 hour blocks']
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,
 'axes.edgecolor':muted,'xtick.color':muted,'ytick.color':ink,'axes.spines.right':False,
 'axes.spines.top':False,'axes.linewidth':.75,'pdf.fonttype':42,'svg.fonttype':'none',
 'xtick.major.size':3,'ytick.major.size':3,'axes.labelpad':7,'axes.titleweight':'bold'})
files=[]

def save(fig,name):
    for ext in ['png','pdf','svg']:
        p=out/f'{name}.{ext}'
        fig.savefig(p,dpi=360,facecolor='white')
        files.append(p)
    pdf.savefig(fig)
    plt.close(fig)

def panel(ax,i,title,detail):
    ax.text(-.02,1.155,chr(65+i),fontsize=15,weight='bold',transform=ax.transAxes)
    ax.text(.076,1.16,title,fontsize=12,weight='bold',transform=ax.transAxes)
    ax.text(.076,1.065,detail,fontsize=9,color=muted,transform=ax.transAxes)

def density(ax,values,x,width,col,bw=.034):
    # Gaussian kernels reflected at both bounds of [0,1].
    y=np.linspace(0,1,401)
    v=np.asarray(values)
    if v.std()<1e-9:
        return
    kernel=gaussian_kde(v,bw_method=bw/v.std(ddof=1))
    z=kernel(y)+kernel(-y)+kernel(2-y)
    w=width*z/z.max()
    ax.fill_betweenx(y,x-w,x+w,where=z>0.005*z.max(),facecolor=mpl.colors.to_rgba(col,.21),edgecolor=col,lw=.95)

def grid(ax):
    ax.set_ylim(-.02,1.02)
    ax.set_yticks([0,.25,.5,.75,1])
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#E5EBF0',lw=.65)
    ax.axhline(.5,color='#66727B',ls=(0,(4,3)),lw=1,zorder=1)
    ax.set_xlim(-.5,3.5)
    ax.set_xticks(range(4),names)
    ax.tick_params(axis='x',length=0,pad=8)

def detection(pred):
    report=pd.read_csv(root/'experiment1/comparison.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,4.9),sharey=True)
    fig.subplots_adjust(left=.065,right=.985,bottom=.23,top=.76,wspace=.13)
    for i,(ax,s) in enumerate(zip(axes,splits)):
        panel(ax,i,titles[i],sub[i])
        grid(ax)
        for j,(name,c) in enumerate(zip(names,colors)):
            g=pred[(pred.model==name)&(pred.split==s)]
            r=report[(report.model==name)&(report.split==s)].iloc[0]
            if i:
                data=np.mean([bootstrap(v.sort_values(['pair_id','y'])).auc.to_numpy()
                              for _,v in g.groupby('seed')],axis=0)
                lo,hi=np.quantile(data,[.025,.975])
                np.testing.assert_allclose([lo,hi],[r.auc_low,r.auc_high])
                density(ax,data,j,.392,c,.021)
                ax.vlines(j,lo,hi,color=c,lw=2.7,zorder=3)
                ax.hlines([lo,hi],j-.055,j+.055,color=c,lw=1.4)
            else:
                folds=np.array([np.mean([metrics(w)['auc'] for _,w in v.groupby('seed')])
                                for _,v in g.groupby('fold')])
                assert len(folds)==5 and np.isclose(folds.mean(),r.auc)
                ax.scatter(j+np.linspace(-.21,.21,5),folds,s=27,facecolors='white',edgecolors=c,lw=1.35)
            ax.scatter(j,r.auc,s=62,color=c,edgecolor='white',lw=1.1,zorder=5)
            ax.text(j,.055,f'{r.auc:.3f}',color=c,weight='bold',fontsize=10,ha='center',
                    bbox=dict(facecolor='white',edgecolor='none',pad=.5))
    axes[0].set_ylabel('AUROC')
    fig.text(.06,.952,'Wrist movement detection',fontsize=16,weight='bold')
    fig.text(.985,.954,'ECoG   /   −1 to +1 s   /   210 training pairs',ha='right',color=muted)
    fig.text(.06,.085,'Filled dots show AUROC. Open dots show individual folds. Violins show 2,000 hour-block bootstrap draws, with 95% intervals.',fontsize=9)
    fig.text(.06,.041,'EEGNet and IND scores are averaged across three seeds. The dashed line marks chance.',fontsize=9,color=muted)
    save(fig,'01_detection')

def samples(pred):
    fig,axes=plt.subplots(1,2,figsize=(11,5.4),sharey=True)
    fig.subplots_adjust(left=.083,right=.98,bottom=.205,top=.76,wspace=.12)
    palette=['#4073AB','#CA5B38']
    rng=np.random.default_rng(17)
    for i,ax in enumerate(axes,1):
        panel(ax,i-1,titles[i],sub[i])
        grid(ax)
        ax.set_ylim(-.045,1.045)
        for j,name in enumerate(names):
            d=pred[(pred.split==splits[i])&(pred.model==name)]
            for y,c in enumerate(palette):
                v=d[d.y==y].groupby('pair_id').probability.mean().values
                assert len(v)==[33,13][i-1]
                x=j+(y-.5)*.442
                density(ax,v,x,.205,c,.072)
                # Spread nearly identical predictions horizontally, never vertically.
                jitter=np.zeros(len(v))
                for b in np.unique(np.rint(v*35)):
                    k=np.flatnonzero(np.rint(v*35)==b)
                    if len(k)>1:
                        jitter[k]=rng.permutation(np.linspace(-min(.17,.022*len(k)),min(.17,.022*len(k)),len(k)))
                ax.scatter(x+jitter,v,s=13,facecolor=c,alpha=.8,edgecolor='white',lw=.35,zorder=3)
                ax.hlines(np.median(v),x-.103,x+.103,color=ink,lw=2,zorder=5)
    axes[0].set_ylabel('Predicted movement probability')
    fig.text(.065,.947,'Movement scores by true class',fontsize=16,weight='bold')
    fig.legend([Line2D([],[],marker='o',color=c,ls='') for c in palette],['Low movement','Movement'],
               loc='upper right',bbox_to_anchor=(.99,.99),ncol=2,frameon=False,handletextpad=.3)
    fig.text(.065,.073,'Each dot represents one 2 s window. Black bars mark medians. The dashed line marks the 0.5 classification threshold.',fontsize=9)
    fig.text(.065,.033,'Probabilities are averaged over seeds for EEGNet and IND. Density curves are descriptive, particularly for the 13-pair test.',fontsize=9,color=muted)
    save(fig,'02_score_violins')

def anticipation():
    d=pd.read_csv(root/'experiment2/comparison.csv')
    pose=pd.read_csv(root/'experiment2/pose_metrics.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.5,5.2),sharey=True)
    fig.subplots_adjust(left=.08,right=.98,bottom=.23,top=.76,wspace=.12)
    for i,ax in enumerate(axes,1):
        panel(ax,i-1,titles[i],sub[i])
        ax.axhline(.5,c=muted,ls='--',lw=1)
        ax.axvline(500,c='#8B97A0',ls=':',lw=1.1)
        ax.grid(axis='y',color='#E5EBF0',lw=.6)
        for n,c,m in zip(names,colors,'os^D'):
            g=d[(d.split==splits[i])&(d.model==n)].sort_values('lag_ms')
            ax.plot(g.lag_ms,g.auc,marker=m,color=c,label=n,ms=6,mec='white',mew=.7,lw=1.9)
        g=pose[pose.split==splits[i]].sort_values('lag_ms')
        ax.plot(g.lag_ms,g.auc,color=ink,label='Wrist speed',ls=(0,(4,2)),lw=1.5)
        ax.set(xticks=g.lag_ms,ylim=(.25,.75),xlabel='Lead time (ms)')
    axes[0].set_ylabel('AUROC')
    fig.text(.06,.95,'Wrist movement anticipation',fontsize=16,weight='bold')
    fig.text(.98,.95,'2 s history   /   500 ms primary comparison',ha='right',color=muted)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.02),ncol=5,frameon=False)
    save(fig,'03_anticipation')

if __name__=='__main__':
    p=pd.concat([pd.read_csv(root/'experiment1/baselines/predictions.csv').assign(seed=0),
                 pd.read_csv(root/'experiment1/deep/predictions.csv')])
    with PdfPages(out/'multiday_figures.pdf') as pdf:
        detection(p)
        samples(p)
        anticipation()
    with ZipFile(out/'multiday_figures.zip','w',ZIP_DEFLATED) as z:
        for f in files+[out/'multiday_figures.pdf',Path(__file__)]:
            z.write(f,f.name)
