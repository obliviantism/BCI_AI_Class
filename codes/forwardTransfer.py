"""Forward check of fixed day-3 models on day 5. Also verify day-4 scores.

Use the existing paired day-5 manifest. No day-5 data enter these day-3 fits.
In a separate analysis, check day-4 results for the pooled day-3+5 baselines.
"""
import h5py
import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from anticipationPose import history
from detectionBaselines import bootstrap,fit,metrics
from ecog import EEGNet, IND, tokens
from supplementAnalysis import (ROOT, FIRST, SECOND, PROC, DEST, RUNS, TEST, LAGS,
                                context, slice_at, spatial, causal_features, power)


def evaluate_day(ms, x, roi, target, mode):
    use = (ms.session==FIRST) if mode=='single' else (ms.split=='train')
    day = ms.loc[ms.session==target].copy()
    assert not use[day.index].any()
    root = RUNS[mode]
    with h5py.File(ROOT/'data/raw'/f'{target}_behavior+ecephys.nwb','r') as f:
        coords = np.stack([f[f'processing/behavior/Position/{w}_Wrist/data'][:] for w in 'LR'],axis=1)
    rows = []
    for lag in (-1,*LAGS):
        folder = root/('experiment1' if lag==-1 else 'experiment2')
        rel = folder/('baselines' if lag==-1 else f'{lag}ms')
        deep = folder/('deep' if lag==-1 else f'{lag}ms')
        z = slice_at(x,ms,-1000 if lag==-1 else lag)
        X = np.concatenate([power(b) for b in np.array_split(z,24)])
        test = z[day.index]
        vec = torch.from_numpy(test)
        wave = torch.cat([tokens(b) for b in vec.split(8)])
        scores = {}
        for name in ('LR','LDA'):
            scores[name]=[joblib.load(rel/f'{name}.joblib').decision_function(X[day.index])]
        for name,cls,inputs in [('IND',IND,wave),('EEGNet',EEGNet,vec)]:
            scores[name]=[]
            for seed in (17,29,43):
                model = cls()
                model.load_state_dict(torch.load(deep/f'{name}_{seed}.pt',map_location='cpu',weights_only=True))
                model.eval()
                with torch.no_grad():
                    logits = torch.cat([model(b) for b in inputs.split(8)]).double().numpy()
                scores[name].append(logits[:,1]-logits[:,0])
        for k,v in roi.items():
            feat = X.reshape(len(ms),64,5)[:,v].reshape(len(ms),-1)
            scores[k]=[fit('LR',feat[use],ms.label[use]).decision_function(feat[day.index])]
        if lag in [-1,0,500,1000,1500]:
            slow = np.concatenate([causal_features(b)[:,:,-1] for b in np.array_split(z,24)])
            for name in ('LR','LDA'):
                scores['slow_'+name]=[fit(name,slow[use],ms.label[use]).decision_function(slow[day.index])]
        masks={'all':np.ones(len(day),dtype=bool)}
        if lag==500:
            _,avg=history(coords,day,lag)
            g=pd.DataFrame(np.log1p(avg)).groupby(day.pair_id.to_numpy())
            masks['matched']=((g.transform('max')-g.transform('min'))<=np.log(2)).all(axis=1).values
        comp = pd.read_csv(folder/'comparison.csv')
        if lag>=0:
            comp=comp[comp.lag_ms==lag]
        for name,seed_scores in scores.items():
            for tag,sel in masks.items():
                vals,boots=[],[]
                for score in seed_scores:
                    pred=day.assign(y=day.label,score=score,prediction=(score>=0).astype(int))[sel]
                    vals.append(metrics(pred)['auc'])
                    boots.append(bootstrap(pred).auc.values)
                auc=np.mean(vals)
                if target==TEST['cross_day'] and name in ('LR','LDA','EEGNet','IND') and tag=='all':
                    np.testing.assert_allclose(auc,comp.query("split=='cross_day' and model==@name").auc.iloc[0])
                low,high=np.quantile(np.mean(boots,axis=0),[.025,.975])
                rows.append(dict(mode=mode,target=target,lag_ms=lag,model=name,subset=tag,
                                 pairs=len(pred)//2,hours=pred.hour.nunique(),auc=auc,low=low,high=high))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    torch.set_num_threads(2)
    DEST.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        meta=pd.read_csv(PROC/'step3/samples.csv').sort_values(['session','id','label']).reset_index(drop=True)
        channels=pd.read_csv(PROC/'step2/channels64.csv')
        x=context(meta,channels)
        groups=spatial(channels)
        frames=[]
        for target,mode in [(TEST['cross_day'],'single'),(SECOND,'single'),(TEST['cross_day'],'double')]:
            print(target,mode,flush=True)
            frames.append(evaluate_day(meta,x,groups,target,mode))
        pd.concat(frames,ignore_index=True).to_csv(DEST/'forward.csv',index=False)
