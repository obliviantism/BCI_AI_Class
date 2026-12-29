"""Render slide-ready sample construction figures from the final p90_span split."""
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

root = Path(__file__).resolve().parents[1]
out = root/'outputs'/'construction'
out.mkdir(exist_ok=True, parents=True)
df = pd.read_csv(root/'data/processed/step3/samples.csv')
assert df.protocol.eq('p90_span').all() and df.fold.eq(0).all()
assert df.groupby('pair_id').label.apply(lambda x: sorted(x)==[0,1]).all()
df['span'] = df[['L_span_px','R_span_px']].max(axis=1)
neg = df[df.label==0]
assert (neg[['L_quiet_frames','R_quiet_frames']]>=122).all().all()
assert ((neg[['L_span_px','R_span_px']]>0)&(neg[['L_span_px','R_span_px']]<=15)).all().all()
red,blue,ink = '#b20510','#226293','#192e42'
plt.rcParams.update({'font.family': 'Arial', 'font.size':14,'text.color':ink,'axes.labelcolor':ink,
 'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#abbcca','pdf.fonttype':42})
fig = plt.figure(figsize=(16,7.6))
grid = fig.add_gridspec(2,2,width_ratios=[1.35,1],left=.065,right=.97,top=.87,bottom=.15,wspace=.3,hspace=.67)
session = 'sub-01_ses-4'
moves = df[(df.session==session)&(df.label==1)&(df.wrist=='r_wrist')]
pair = moves.iloc[(moves.span-moves.span.median()).abs().argmin()].pair_id
t = np.arange(-105,30)/30
with h5py.File(root/f'data/raw/{session}_behavior+ecephys.nwb') as f:
    for i,(name,color) in enumerate([('Reach',red),('Low-motion control',blue)]):
        row = df[(df.pair_id==pair)&(df.label==1-i)].iloc[0]
        ax = fig.add_subplot(grid[i,0])
        for w,style in [('R','-'),('L','--')]:
            p = row.pose_first_ge
            xy = f[f'processing/behavior/Position/{w}_Wrist/data'][p-106:p+30]
            speed = np.linalg.norm(np.diff(xy,axis=0),axis=1)*30
            assert (speed<=row.threshold_px_s).sum()==row[w+'_quiet_frames']
            ax.plot(t,speed,style,color=color,lw=2 if w=='R' else 1.3,alpha=1 if w=='R' else .6,label={'R':'Right','L':'Left'}[w])
        if not i:
            first=ax
            ax.legend(ncol=2,loc='upper left',frameon=False)
        else:
            ax.sharey(first)
            ax.axhline(row.threshold_px_s,color=ink,ls=':')
            ax.text(-3.4,first.get_ylim()[1]*.78,f'Training P90 = {row.threshold_px_s:.1f} px/s',fontsize=12)
            ax.set_xlabel('Time from onset or control anchor (s)')
        ax.axvline(0,color='#889baa',lw=1)
        ax.set(xlim=(-3.5,1),ylabel='Speed (px/s)',ylim=(0,None))
        ax.set_title(name,loc='left',weight='bold',color=color)
        ax.set_title(f'P01 / S4    {row.anchor_s:.1f} s',loc='right',fontsize=12)
ax=fig.add_subplot(grid[0,1])
for label,color,y in [(1,red,1),(0,blue,0)]:
    values=df[df.label==label].span
    ax.scatter(values,y+np.random.default_rng(8).uniform(-.24,.24,len(values)),s=20,color=color,alpha=.55,edgecolors='none')
ax.axvline(15,color=ink,ls=':')
ax.text(15,.5,' 15 px',va='center')
ax.set_xscale('log')
ax.set_xticks([1,5,15,50,150,500],['1','5','15','50','150','500'])
ax.set_yticks([0,1],['Control','Reach'])
ax.set_xlabel('Larger of the two wrist spans (px, log scale)')
ax.set_title(f'Wrist span across {len(df)} samples',loc='left',weight='bold')
ax=fig.add_subplot(grid[1,1])
counts=neg.groupby('session').size()
for j,(session,n) in enumerate(counts.items()):
    ax.barh(2-j,n,color=red,height=.5)
    ax.barh(2-j,n,left=n,color=blue,height=.5)
    for x in [n/2,1.5*n]:
        ax.text(x,2-j,str(n),ha='center',va='center',color='white',weight='bold',fontsize=12)
ax.set_yticks([2,1,0],['P01 / S3   Train','P01 / S4   Test','P02 / S3   Test'])
ax.set_xlabel('Samples')
ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
ax.set_title(f'{len(neg)} reaches + {len(neg)} matched controls',loc='left',weight='bold')
fig.text(.065,.965,'Control: each wrist   •   ≥122 of 135 frames at or below training P90   •   0 < span ≤ 15 px',weight='bold',fontsize=19,color=blue,va='top')
fig.text(.065,.025,'1:1 matching within session, block, hour and activity label. Closest eligible control, with no overlap between controls.',fontsize=15)
for fmt in ['png','pdf']:
    fig.savefig(out/f'construction.{fmt}',dpi=190,transparent=False)
print(pair,counts)
