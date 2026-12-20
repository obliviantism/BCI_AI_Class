"""Run from BCI_AI_Class with the existing PodcastECoG interpreter.
Usage: python codes/run.py --root /Users/czh/codes/BCI_AI_Class
Requires the original scripts and step2/step3. No original files are modified.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import shutil
import os

DAYS = ["sub-01_ses-3","sub-01_ses-5"]
TEST = ["sub-01_ses-4","sub-02_ses-3"]


def adapt(code):
    changes = [
        ('(rows.session == session)', '(rows.session.isin(TRAIN_DAYS) if split in ("train","validation") else rows.session == session)'),
        ('self.src, self.cache = source(session), cache',
         'self.sources = {s:source(s) for s in rows.session.unique()}\n        self.src, self.cache = self.sources[session], cache'),
        ('read_context(self.src, k, self.cache)', 'read_context(self.sources[row.session], k, self.cache)')]
    for before,after in changes:
        if code.count(before)!=1:
            raise RuntimeError("Unexpected windows.py revision: "+before)
        code=code.replace(before,after)
    return code.replace('SESSIONS = {','TRAIN_DAYS = '+repr(DAYS)+'\nSESSIONS = {')


def layout(root,out):
    src=root/'codes'
    if not (src/'windows.py').is_file():
        raise FileNotFoundError(f"Missing original project under {root}")
    if out.exists():
        raise FileExistsError("Use a new --out directory to protect prior results")
    for s in DAYS+TEST:
        if not (root/'data/raw'/f'{s}_behavior+ecephys.nwb').is_file():
            raise FileNotFoundError(s)
    code=adapt((src/'windows.py').read_text())
    compile(code,'windows.py','exec')
    out.mkdir(parents=True)
    dest=out/'scripts'
    dest.mkdir()
    for p in src.glob('*.py'):
        shutil.copy2(p,dest/p.name)
    (dest/'windows.py').write_text(code)
    (out/'data/processed/step2').mkdir(parents=True)
    (out/'data/processed/step3').mkdir()
    # Scope label-swap masks by session as well as hour in the pooled data.
    base=dest/'detectionBaselines.py'
    text=base.read_text().replace('flip = rng.integers(2, size=24)', 'flip = rng.integers(2, size=72)')
    for v in ('train','val'):
        text=text.replace('flip['+v+'.hour.to_numpy()]',
                          'flip['+v+'.hour.to_numpy()+24*'+v+'.session.map('+repr(dict(zip(DAYS,range(3))))+').to_numpy()]')
    base.write_text(text)
    deep=dest/'anticipationShuffle.py'
    text=deep.read_text().replace('rng.integers(2,size=24)','rng.integers(2,size=72)')
    for v in ('tr','val'):
        text=text.replace('flip['+v+'.hour.to_numpy()]',
                          'flip['+v+'.hour.to_numpy()+24*'+v+'.session.map('+repr(dict(zip(DAYS,range(3))))+').to_numpy()]')
    deep.write_text(text)
    shutil.copy2(root/'data/processed/step3/blocks.csv',out/'data/processed/step3')
    (out/'data/raw').symlink_to(root/'data/raw',target_is_directory=True)
    return dest


def validate(s, f, ref, verify):
    import numpy as np
    sig=f['acquisition/ElectricalSeries']
    series=sig['data']
    assert f['general/subject/subject_id'].asstr()[()]=='01'
    assert f['general/session_id'].asstr()[()]==s.split('-')[-1]
    assert f['session_start_time'][()]==f['timestamps_reference_time'][()]
    assert series.shape==(43200000,94) and sig['starting_time'][()]==0
    assert sig['starting_time'].attrs['rate']==500
    assert f['processing/behavior/ReachEvents'].attrs['description']=='r_wrist'
    region=sig['electrodes']
    good=int(f[region.attrs['table']]['good'][:][region[:]].sum())
    table=verify.channels(f,sig,s,'r_wrist',94,good)
    missing=set(ref.electrode_id)-set(table[table.good].electrode_id)
    if missing:
        raise ValueError(f"{s}: original channels bad or absent {sorted(missing)}. "
                         "Rebuild a shared montage and rerun the single-day control before comparing.")
    mapped=verify.align(table,ref,False)
    for i in [0,len(series)//2,len(series)-1]:
        assert series[i,:].shape==(94,)
    events=verify.events(f,s,'r_wrist',len(f['intervals/reaches/id']),series,mapped.signal_col.to_numpy())
    assert len(events)>=5 and np.all(np.diff(events.start_time)>0)
    events["blocklist"] = events["blocklist"].replace("",np.nan)
    return mapped,events


def prepare(root,out):
    import h5py
    import numpy as np
    import pandas as pd
    import verifyEvents as verify
    from matchRest import Day,blocks
    base=root/'data/processed'
    target=out/'data/processed'
    channels=pd.read_csv(base/'step2/channels64.csv')
    ref=channels[channels.session==DAYS[0]].sort_values('input_index')
    assert len(ref)==64
    events=pd.read_csv(base/'step2/events.csv')
    old=pd.read_csv(base/'step3/samples.csv')
    cv=pd.read_csv(base/'step3/samples_cv.csv')
    assert old.groupby('session').size().to_dict()==dict(zip([DAYS[0]]+TEST,[156,66,26]))
    assert set(cv.session)=={DAYS[0]}
    audit=[]
    final=[old]
    folds=[cv]
    for s in DAYS[1:]:
        print("Checking",s,flush=True)
        with h5py.File(root/'data/raw'/f'{s}_behavior+ecephys.nwb','r') as f:
            mapping,ev=validate(s,f,ref,verify)
            channels=pd.concat([channels,mapping],ignore_index=True)
            events=pd.concat([events,ev],ignore_index=True)
            bounds=blocks(ev)
            np.savetxt(target/'step3'/f'{s}_bounds.csv',bounds,fmt='%d')
            day=Day(f,s,ev.set_index('id',drop=False),bounds,mapping)
            for fold in range(6):
                # Freeze the original training-day cutoff within each fold.
                threshold=(cv[cv.fold==fold] if fold else old).threshold_px_s.unique()
                assert len(threshold)==1
                rows=day.pair(fold,threshold[0],False)
                if not fold:
                    for r in rows:
                        r['split']='train'
                audit.extend(rows)
                df=pd.DataFrame(day.samples(rows))
                if df.empty:
                    raise RuntimeError(f'{s} has no paired samples at fold {fold}')
                print(s,fold,len(df)//2,'pairs',flush=True)
                (folds if fold else final).append(df)
            del day
    channels.to_csv(target/'step2/channels64.csv',index=False)
    events.to_csv(target/'step2/events.csv',index=False)
    pd.DataFrame(audit).to_csv(target/'step3/added_audit.csv',index=False)
    for parts,file in [(final,'samples.csv'),(folds,'samples_cv.csv')]:
        df=pd.concat(parts,ignore_index=True)
        assert not df.duplicated(['fold','pair_id','label']).any()
        assert (df.groupby(['fold','pair_id']).split.nunique()==1).all()
        assert (df.groupby(['fold','pair_id']).size()==2).all()
        assert (df.groupby(['fold','pair_id']).label.sum()==1).all()
        assert set(df[df.split=='train'].session)==set(DAYS)
        if file=='samples.csv':
            pd.testing.assert_frame_equal(df[df.split=='test'].reset_index(drop=True),
                                          old[old.split=='test'].reset_index(drop=True),check_dtype=False)
        else:
            assert (df.split.eq('validation')==df.block.eq(df.fold)).all()
        df.to_csv(target/'step3'/file,index=False)
    import windows as data
    for fold in range(6):
        for split in (['train','validation'] if fold else ['train','cross_day','cross_subject']):
            ds=data.AJILEDataset(split,fold=fold,lag_ms=500)
            assert len(ds)==len(ds.rows)
            for idx in ds.rows.groupby('session').head(1).index:
                r=ds[idx]
                assert r['x'].shape==(64,1000)
    subprocess.run([sys.executable,"scripts/checkWindows.py"],cwd=out,check=True)
    print("Expanded training pairs:",sum(len(d[d.split=='train']) for d in final)//2,flush=True)


def run(root,out):
    env=dict(os.environ,MPLCONFIGDIR=str(out/'mpl'),PYTHONNOUSERSITE='1')
    # Existing output snapshots keep their original module names on resume.
    legacy = (out/'scripts/run_baselines.py').is_file()
    aliases = {
        'detectionBaselines': 'run_baselines',
        'detectionCheck': 'check_baselines',
        'detectionTrain': 'train_detection',
        'detectionReport': 'compare_detection',
        'anticipationTrain': 'train_anticipation',
        'anticipationShuffle': 'shuffle_anticipation',
        'anticipationCheck': 'check_anticipation',
        'anticipationReport': 'report_anticipation',
        'ablationTrain': 'train_ablation',
        'ablationCheck': 'check_ablation',
        'ablationReport': 'report_ablation'
    } if legacy else {}
    baseline = aliases.get("detectionBaselines", "detectionBaselines")
    shuffle = aliases.get("anticipationShuffle", "anticipationShuffle")
    for script in ['detectionBaselines','detectionCheck','detectionTrain','detectionReport',
                   'anticipationTrain','anticipationCheck','anticipationReport',
                   'ablationTrain','ablationCheck','ablationReport']:
        if script=='anticipationCheck':
            # Run speed control with all training sessions pooled by lag.
            subprocess.run([sys.executable,'-W','once','scripts/pooled_pose.py'],cwd=out,env=env,check=True)
            subprocess.run([sys.executable,'-W','once','-c',
                            f"import sys; sys.path.insert(0,'scripts'); from {baseline} import load,shuffle_control; shuffle_control([(load('train',f,500),load('validation',f,500)) for f in range(1,6)]).to_csv('outputs/experiment2/shuffle_500ms.csv',index=False)"],
                            cwd=out,env=env,check=True)
            subprocess.run([sys.executable,f"scripts/{shuffle}.py" ],cwd=out,env=env,check=True)
        script = aliases.get(script, script)
        print("Running",script,flush=True)
        subprocess.run([sys.executable,'-W','once',f'scripts/{script}.py'],cwd=out,env=env,check=True)
    subprocess.run([sys.executable,str(root/"codes/compare.py"),"--out",str(out)],
                   cwd=root,env=env,check=True)


POSE = """
import pandas as pd
import numpy as np
import h5py
from anticipationPose import history,DATA,MANIFEST,LAGS,OUT,fit,predict,metrics
samples=pd.read_csv(MANIFEST/'samples.csv')
bank={lag:{} for lag in LAGS}
for name,meta in samples.groupby('session'):
    meta=meta.rename(columns={'label':'y'}).reset_index(drop=True)
    with h5py.File(DATA/'raw'/f'{name}_behavior+ecephys.nwb','r') as f:
        xy=np.stack([f[f'processing/behavior/Position/{w}_Wrist/data'][:] for w in 'LR'],axis=1)
    for lag in LAGS:
        x,avg=history(xy,meta,lag)
        bank[lag][name]=(x,avg,meta)
rows=[]
reports=[]
for lag,day in bank.items():
    train=[v for v in day.values() if v[2].split.iloc[0]=='train']
    clf=fit('LR',np.vstack([v[0] for v in train]),np.concatenate([v[2].y for v in train]))
    for name,split in [('sub-01_ses-4','cross_day'),('sub-02_ses-3','cross_subject')]:
        x,avg,m=day[name]
        m=m.assign(split=split,lag_ms=lag,left=avg[:,0],right=avg[:,1])
        z=np.log1p(m[['left','right']]).groupby(m.pair_id)
        m['matched']=((z.transform('max')-z.transform('min'))<=np.log(2)).all(axis=1)
        pred=predict(clf,'pose_LR',(x,m))
        rows.append(pred)
        reports.append(dict(split=split,lag_ms=lag,**metrics(pred)))
pd.concat(rows).to_csv(OUT/'pose_predictions.csv',index=False)
pd.DataFrame(reports).to_csv(OUT/'pose_metrics.csv',index=False)
"""


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without python -O to retain checks')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--out',type=Path)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Reuse completed preparation and restart model runs')
    args=parser.parse_args()
    root=args.root.resolve()
    out=(args.out or root/'outputs/multiday').resolve()
    if args.resume:
        if not (out/'prepared.ok').exists():
            raise RuntimeError('No successful preparation')
    else:
        dest=layout(root,out)
        sys.path.insert(0,str(dest))
        (dest/'pooled_pose.py').write_text(POSE)
        prepare(root,out)
        (out/'prepared.ok').write_text(str(root))
    if not args.prepare_only:
        run(root,out)
