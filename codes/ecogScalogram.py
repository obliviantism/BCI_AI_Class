from windows import AJILEDataset
import ecog, torch, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
root=Path(__file__).resolve().parents[1]
ds=AJILEDataset('train',task='detection',lag_ms=None)
r=ds[int(np.flatnonzero(ds.rows.label==1)[0])]
print(r['session'],r['anchor_s'])
x=r['x'][None]
powers=[]
conv=ecog.fftconvolve
def record(*args,**kw):
    v=conv(*args,**kw)
    powers.append(abs(v[0])**2)
    return v
from unittest.mock import patch
with patch.object(ecog,'fftconvolve',record):
    tok=ecog.tokens(x)
p=np.stack(powers,1)
np.testing.assert_allclose(p.reshape(64,7,10,100).mean(-1).reshape(448,10),tok[0].numpy().T,rtol=1e-6)
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import Normalize
fig=plt.figure(figsize=(16,9))
def txt(a,b,s,n=12,w='normal',ha='center'):
    fig.text(a,b,s,ha=ha,va='center',weight=w,size=n)
def box(a,b,w,h,d=False):
    fig.add_artist(Rectangle((a,b),w,h,transform=fig.transFigure,fill=False,lw=1.3,ls=(0,(5,4)) if d else '-'))
def arr(a,b,y,s):
    fig.add_artist(FancyArrowPatch((a,y),(b,y),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=15,lw=1.6,color='k'))
    txt((a+b)/2,y+.028,s,11,'bold')
box(.007,.568,.986,.422)
box(.007,.038,.986,.522)
txt(.02,.965,'(a)  From a single ECoG channel to a scalogram',17,'bold','left')
txt(.02,.532,'(b)  From multichannel ECoG to a sequence of 10 tokens',17,'bold','left')
z=x[0].numpy().astype(float)
z=(z-z.mean(1,keepdims=True))/z.std(1,keepdims=True).clip(1e-8)
t=np.arange(1000)/500-1
db=lambda v:10*np.log10(v+1e-12)
norm=Normalize(-20,12,clip=True)
kw=dict(cmap='jet',norm=norm)
def wave(a,i):
    a.plot(t,z[i],lw=.65,color='#1439bb')
    a.set_xlim(-1,1)
a=fig.add_axes([.062,.703,.22,.19])
wave(a,1)
a.set(xticks=[-1,-.5,0,.5,1],xlabel='Time from onset (s)',ylabel='Amplitude (z-score)')
arr(.292,.355,.793,'CWT')
a=fig.add_axes([.347,.622,.284,.345],projection='3d')
u,v=np.meshgrid(t,np.arange(7))
a.plot_surface(u,v,db(p[1]).clip(-20,12),rstride=1,cstride=3,linewidth=0,antialiased=False,rasterized=True,**kw)
a.set_box_aspect((2,1.3,1),zoom=1.04)
a.view_init(28,-58)
a.set(xticks=[-1,0,1],yticks=[0,2,4,6],yticklabels=[10,40,80,125],zlim=(-20,12),zticks=[-20,-10,0,10])
a.tick_params(labelsize=8,pad=0)
a.set_xlabel('Time (s)',labelpad=-4);a.set_ylabel('Hz',labelpad=-6)
arr(.625,.687,.793,'Top view')
a=fig.add_axes([.731,.703,.211,.19])
im=a.imshow(db(p[1]),aspect='auto',origin='lower',extent=(-1,1,-.5,6.5),interpolation='nearest',**kw)
a.set(xticks=[-1,-.5,0,.5,1],yticks=range(7),yticklabels=ecog.FREQS,xlabel='Time from onset (s)',ylabel='Hz')
fig.colorbar(im,cax=fig.add_axes([.951,.703,.009,.19]),ticks=[-20,-10,0,10]).ax.set_title('dB',size=10)
for xx,s in zip([.172,.489,.835],['Channel 2   ·   1,000 samples','Morlet wavelet power (dB)','Scalogram   ·   7 × 1,000']):
    txt(xx,.598,s,13,'bold')
for xx,s in zip([.139,.418,.686,.906],['ECoG signals','Channel scalograms','200 ms mean power','Flatten channels']):
    txt(xx,.478,s,13,'bold')
for a,b in [(.294,.248),(.582,.208),(.842,.128)]:box(a,.112,b,.335,True)
for y,i in zip([.375,.299,.223,.127],[0,1,2,63]):
    txt(.032,y+.027,'Ch '+str(i+1),11,'bold')
    a=fig.add_axes([.057,y,.166,.055]);wave(a,i);a.axis('off')
    for xx,w,q in [(.304,.228,p[i]),(.592,.188,tok[0,:,7*i:7*i+7].numpy().T)]:
        a=fig.add_axes([xx,y,w,.055]);a.axis('off')
        a.imshow(db(q),origin='lower',aspect='auto',interpolation='nearest',**kw)
        for k in range(1,10):a.axvline(q.shape[1]*k/10-.5,color='white',lw=.85)
for xx in [.139,.418,.686]:txt(xx,.202,'⋮',18)
arr(.226,.292,.285,'CWT');arr(.544,.58,.285,'Pool');arr(.791,.84,.285,'Stack')
a=fig.add_axes([.852,.127,.108,.303])
a.imshow(db(tok[0].numpy().T),aspect='auto',interpolation='nearest',**kw)
for k in range(1,10):a.axvline(k-.5,color='white',lw=1)
a.axis('off')
for xx,w in [(.592,.188),(.852,.108)]:
    for k in [0,9]:txt(xx+w*(k+.5)/10,.099,'T'+str(k+1),9)
    txt(xx+w*.5,.099,'···')
for xx,s in zip([.139,.418,.686,.906],['64 channels × 2 s','64 × 7 × 1,000','64 × 7 × 10','10 × 448']):
    txt(xx,.066,s,12,'bold')
txt(.5,.017,'AJILE12   /   S01, day 3   /   Movement onset at 3,520.224 s     •     Color shows power in dB. Pooling uses linear power. Each column in the final matrix is one token.',10)
for ext in ['png','pdf']:
    fig.savefig(root/f'outputs/tokenComparison/ECoGScalogram.{ext}',dpi=220)
