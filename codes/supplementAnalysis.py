"""Supplement the AJILE12 project using the original paired manifests and predictions.
Run in ajile after the single-day and pooled experiments. No test-set tuning.
"""
import hashlib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.io import loadmat
from scipy.signal import butter, sosfilt
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from windows import ROOT, read_context, LAGS
from detectionBaselines import BANDS, fit
from continuousWarning import DEST, RUNS, get_models, TEST, power

MD = ROOT/'outputs/multiday'
PROC = MD/'data/processed'
FIRST = 'sub-01_ses-3'
SECOND = 'sub-01_ses-5'
GRID = list(range(0, 1501, 125))


def context(meta, channels):
    parts = []
    for s, df in meta.groupby('session', sort=False):
        path = ROOT/'data/raw'/f'{s}_behavior+ecephys.nwb'
        cols = channels.loc[channels.session == s].sort_values('input_index').signal_col.to_numpy()
        stat = path.stat()
        key = f"{s}-{stat.st_size}-{stat.st_mtime_ns}-{cols.tolist()}"
        folder = MD/'outputs/ajile_windows_v1'/s/hashlib.sha256(key.encode()).hexdigest()[:16]
        assert len(cols) == 64 and (df.index == np.arange(len(df))+len(parts)).all()
        for k in df.k_0ms:
            parts.append(read_context((path, cols, folder), int(k), cache=(folder/f'{k}.npy').is_file()))
    return np.stack(parts)


def spatial(channels):
    """Rank subject 01 GRID channels by overlap with two pairs of AJILE AAL masks."""
    data = ROOT/'external/ajile12-nwb-data'
    h = loadmat(data/'headGrid.mat', simplify_cells=True)['headGrid']
    r = loadmat(data/'aal_rois.mat', simplify_cells=True)['aal_rois']
    mask = h['insideBrainCube'].astype(bool)
    pos = np.stack([h[a+'Cube'] for a in 'xyz'], axis=-1)
    for roi in r:
        np.testing.assert_allclose(pos[roi['membershipProbabilityCube'].astype(bool)].mean(0),
                                   [roi[a+'Centroid'] for a in 'xyz'], atol=1e-5)
    c = channels.loc[channels.session==FIRST].sort_values('input_index').copy()
    d = cdist(c[['x','y','z']],pos[mask])
    w = np.exp(-.5*(d/(20/2.355))**2)
    w /= w.sum(1,keepdims=True)
    masks = {i['label']:i['membershipProbabilityCube'][mask].astype(bool) for i in r}
    out = {}
    for name,regions in [('central',('Precentral_L','Postcentral_L')),
                         ('temporal',('Temporal_Mid_L','Temporal_Inf_L'))]:
        c[name] = w @ (masks[regions[0]] | masks[regions[1]]).astype(float)
        out[name] = c[c.group=='GRID'].nlargest(8,name).input_index.to_numpy()
        c['selected_'+name] = c.input_index.isin(out[name])
    assert not set(out['central']) & set(out['temporal'])
    c.to_csv(DEST/'spatial_channels.csv',index=False)
    return out


def test_null(df, score):
    # Exchange movement and control within every pair of a given test hour
    # together. Use the same complete set of masks at all leads.
    y = df.label.to_numpy()
    h, idx = np.unique(df.hour, return_inverse=True)
    flip = (np.arange(2**len(h))[:,None] >> np.arange(len(h))) & 1
    alt = y[None,:] ^ flip[:,idx]
    n = y.sum()
    assert (alt.sum(1)==n).all() and n*2 == len(y)
    auc = ((alt * rankdata(score)[None,:]).sum(1) - n*(n+1)/2)/n**2
    np.testing.assert_allclose(auc[0],roc_auc_score(y,score))
    return auc


def get_predictions(base, lag):
    if lag == -1:
        p = base/'experiment1'
        data = pd.concat([pd.read_csv(p/'baselines/predictions.csv').assign(seed=0),
                          pd.read_csv(p/'deep/predictions.csv')])
    else:
        data = pd.read_csv(base/f'experiment2/{lag}ms/all_predictions.csv')
    return data[data.split.isin(TEST)].copy()


def audit(meta):
    events = pd.read_csv(PROC/'step2/events.csv')
    info = meta[meta.label==1][['session','id','pair_id']].merge(
        events[['session','id','Bimanual_class']],on=['session','id'],validate='1:1')
    detailed, nulls = [], []
    for mode, base in RUNS.items():
        for lag in [-1, *LAGS]:
            pred = get_predictions(base,lag).merge(info[['pair_id','Bimanual_class']],
                                                 on='pair_id',validate='m:1')
            comp = pd.read_csv(base/f'experiment{1 if lag==-1 else 2}/comparison.csv')
            if lag >= 0:
                comp = comp[comp.lag_ms==lag]
            for (split,name), group in pred.groupby(['split','model']):
                reference = comp[(comp.model==name)&(comp.split==split)].iloc[0]
                vals = []
                for seed, g in group.groupby('seed'):
                    g = g.sort_values(['pair_id','y'])
                    assert len(g)==2*reference.pairs
                    expected = meta.loc[meta.session==TEST[split]].sort_values(['pair_id','label'])
                    assert np.array_equal(g.pair_id,expected.pair_id)
                    assert np.array_equal(g.y,expected.label)
                    field = 'detection_end_excl' if lag==-1 else f'k_{lag}ms'
                    assert np.array_equal(g.stop_sample,expected[field])
                    assert np.array_equal(g.stop_sample-1000,g.start_sample)
                    assert np.array_equal(g.prediction,g.score>=0)
                    vals.append(test_null(g.rename(columns={'y':'label'}),g.score.values))
                    for kind, sub in [('all',g),('one',g[g.Bimanual_class==0]),('both',g[g.Bimanual_class==1])]:
                        a,b = sub.y.values,sub.prediction.values
                        counts = np.bincount(a*2+b,minlength=4)
                        detailed.append(dict(mode=mode,split=split,model=name,seed=seed,lag_ms=lag,
                            group=kind,pairs=len(a)//2,auc=roc_auc_score(a,sub.score),
                            tn=counts[0],fp=counts[1],fn=counts[2],tp=counts[3]))
                v = np.mean(vals,axis=0)
                np.testing.assert_allclose(v[0],reference.auc,atol=1e-7)
                nulls.append(dict(mode=mode,split=split,model=name,lag_ms=lag,
                                  auc=v[0],low=np.quantile(v,.025),high=np.quantile(v,.975),
                                  p_above=np.mean(v>=v[0]-1e-12),masks=len(v)))
    pd.DataFrame(detailed).to_csv(DEST/'stratified.csv',index=False)
    pd.DataFrame(nulls).to_csv(DEST/'heldout_null.csv',index=False)


def slice_at(x, meta, lag):
    msec = np.rint(meta.anchor_s.values * 1000).astype(np.int64) - lag
    stop = (msec+1)//2
    k = 1750 + stop - meta.k_0ms.values
    assert ((stop-1)*2 < msec).all() and (stop*2>=msec).all()
    assert k.min()>=1000 and k.max()<=2250
    return np.stack([a[:,j-1000:j] for a,j in zip(x,k)])


def verify_replay(x, meta):
    rows = []
    for (mode,lag,name), clf in get_models().items():
        sub = meta[meta.split=='test']
        z = slice_at(x[sub.index],sub,lag)
        a = np.concatenate([power(t) for t in np.array_split(z,6)])
        scores = clf.decision_function(a)
        orig = get_predictions(RUNS[mode],lag)
        orig = orig[orig.model==name].set_index(['pair_id','y'])
        saved = orig.loc[list(zip(sub.pair_id,sub.label))].score.to_numpy()
        np.testing.assert_allclose(scores, saved, atol=1e-7,rtol=1e-7)
        rows.append(dict(mode=mode,lag_ms=lag,model=name,n=len(scores),max_abs_error=abs(scores-saved).max()))
    pd.DataFrame(rows).to_csv(DEST/'replay_checks.csv',index=False)


def causal_features(z):
    # Each 2 s window has independent zero initial conditions. Skip 0.5 s at left.
    out = []
    for band in BANDS:
        y = sosfilt(butter(2,band,btype='bandpass',fs=500,output='sos'),z,axis=-1)
        out.append(.5*np.log(np.mean(y[...,250:]**2,-1).clip(1e-12)))
    slow = sosfilt(butter(2,4,fs=500,output='sos'),z,axis=-1)
    out.append(slow[...,900:].mean(-1)-slow[...,250:350].mean(-1))
    return np.stack(out,axis=-1)


def traces(x, meta, central):
    rows = []
    for s,group in meta[meta.session.str.startswith('sub-01_')].groupby('session'):
        one = group[group.label==1].sort_values('id')
        zero = group[group.label==0].sort_values('id')
        assert np.array_equal(one.pair_id,zero.pair_id)
        # Bin endpoints relative to first 500 Hz sample at or after onset.
        for name,band in [('slow',4),('beta',(13,30)),('high',(70,150))]:
            filt = butter(2,band,btype='lowpass' if name=='slow' else 'bandpass',fs=500,output='sos')
            def value(ind):
                z = sosfilt(filt,x[ind][:,central,:],axis=-1)[...,250:]
                z = z.reshape(len(ind),len(central),40,50)
                if name=='slow':
                    return z.mean(-1).mean(1)
                return (10*np.log10(np.mean(z*z,axis=-1).clip(1e-12))).mean(1)
            diff = value(one.index)-value(zero.index)
            for i,v in enumerate(diff.T):
                rows.append(dict(session=s,feature=name,end_ms=-2900+100*i,
                                 paired_mean=v.mean(),pairs=len(v)))
    pd.DataFrame(rows).to_csv(DEST/'onset_traces.csv',index=False)


def extra(x, meta, regions):
    rows, nulls = [], {}
    for lag in [-1,*GRID]:
        print("Lead",lag,flush=True)
        z = slice_at(x,meta,-1000 if lag==-1 else lag)
        f = np.concatenate([power(b) for b in np.array_split(z,24)]).reshape(len(z),64,5)
        banks = {k:f[:,v,:] for k,v in regions.items()}
        if lag in (-1,0,500,1000,1500):
            causal = np.concatenate([causal_features(b) for b in np.array_split(z,24)])
            banks.update(rms=causal[:,:,:5],rms_slow=causal,slow=causal[:,:,5:])
        if lag in (-1,500):
            for j,(a,b) in enumerate(BANDS):
                banks[f'omit{a}_{b}'] = np.delete(f,j,axis=2)
        banks['full'] = f
        for mode in RUNS:
            tr = (meta.session==FIRST) if mode=='single' else (meta.split=='train')
            for key, val in banks.items():
                flat = val.reshape(len(z),-1)
                for model in (['LR','LDA'] if key in ['full','rms','rms_slow','slow'] else ['LR']):
                    clf = fit(model,flat[tr],meta.label[tr])
                    for split,s in TEST.items():
                        if split=='cross_subject' and key in regions:
                            continue
                        df = meta[meta.session==s]
                        scores = clf.decision_function(flat[df.index])
                        u = test_null(df,scores)
                        if lag>=0 and key=='full':
                            nulls.setdefault((mode,model,split),[]).append(u)
                        rows.append(dict(mode=mode,split=split,model=model,lag_ms=lag,features=key,
                            n_features=flat.shape[1],auc=u[0],lo_null=np.quantile(u,.025),hi_null=np.quantile(u,.975),
                            p_above=np.mean(u>=u[0]-1e-12)))
    out = pd.DataFrame(rows)
    for (mode,model,split),runs in nulls.items():
        arr = np.stack(runs,axis=1)
        assert arr.shape[1]==len(GRID)
        sel = (out['mode']==mode)&(out.model==model)&(out.split==split)&(out.features=='full')&(out.lag_ms>=0)
        out.loc[sel,'p_max13'] = (arr.max(1)[:,None] >= arr[0]-1e-12).mean(0)
    out.to_csv(DEST/'extra_models.csv',index=False)


if __name__ == '__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    samples = pd.read_csv(PROC/'step3/samples.csv').sort_values(['session','id','label']).reset_index(drop=True)
    ch = pd.read_csv(PROC/'step2/channels64.csv')
    with threadpool_limits(limits=1):
        audit(samples)
        print('Existing scores verified',flush=True)
        roi = spatial(ch)
        print(roi,flush=True)
        signals = context(samples,ch)
        verify_replay(signals,samples)
        traces(signals,samples,roi['central'])
        extra(signals,samples,roi)
