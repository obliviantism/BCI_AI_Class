"""Check exported manifests independently against NWB timestamps and wrist traces."""
import h5py
import numpy as np
import pandas as pd
from build_rest import DATA, BASE, OUT, TRAIN, LAGS


def main():
    edges = pd.read_csv(OUT/"blocks.csv")
    events = pd.read_csv(BASE/"events.csv")
    audit = pd.read_csv(OUT/"audit.csv")
    for stem in ("samples","strict"):
        df = pd.concat([pd.read_csv(OUT/f"{stem}{suffix}.csv") for suffix in ("","_cv")])
        protocol = "p25" if stem == "strict" else "p90_span"
        paired = audit[(audit.protocol == protocol) & (audit.reason == "paired")]
        assert len(df) == 2*len(paired)
        if df.empty:
            print(stem, "no eligible pairs")
            continue
        assert not df.duplicated(["fold","session","id","label"]).any()
        assert (df.groupby(["fold","pair_id"]).label.agg(["sum","size"]).values == [1,2]).all()
        assert df[df.fold==0].threshold_px_s.nunique()==1
        for name, group in df.groupby("session"):
            ev = events[events.session == name].set_index("id")
            with h5py.File(DATA/"raw"/f"{name}_behavior+ecephys.nwb","r") as f:
                xy = np.stack([f[f"processing/behavior/Position/{s}_Wrist/data"][:] for s in "LR"], axis=1)
                ep = f["intervals/epochs"]
                a,z,labels = ep["start_time"][:],ep["stop_time"][:],ep["labels"].asstr()[:]
            for fold, g in group.groupby("fold"):
                neg = g[g.label==0].anchor_s.sort_values()
                assert (np.diff(neg)>=4.5-1e-8).all()
                assert g.threshold_px_s.nunique()==1
                for r in g.itertuples():
                    t = r.anchor_s
                    source = ev.loc[r.id]
                    assert int(t//3600)==r.hour==int(source.start_time//3600)
                    assert labels[np.searchsorted(z,t,side="right")]==r.epoch==source.epoch
                    assert r.detection_end_excl-r.detection_start==1000
                    for lag in LAGS:
                        k = getattr(r,f"k_{lag}ms")
                        assert 2*(k-1)<round(t*1000)-lag<=2*k
                    if name == TRAIN:
                        b = edges.iloc[r.block-1]
                        assert b.start_s+1<=t-3.5 and t+1<=b.end_s-1
                        assert r.split==("validation" if fold==r.block else "train")
                    else:
                        assert fold==0 and r.split=="test"
                    p = r.pose_first_ge
                    assert (p-1)*1000 < round(t*1000)*30 <= p*1000
                    path = xy[p-106:p+30]
                    speed = np.linalg.norm(np.diff(path,axis=0),axis=2)*30
                    assert (speed<3000).all()
                    if r.label:
                        assert abs(t-source.start_time)<1e-9
                        w = int(r.wrist=="r_wrist")
                        assert (speed[90:105,w]<=r.threshold_px_s).sum()>=14
                    else:
                        assert ((ev.start_time-3.5 >= t+1-1e-8) |
                                (np.maximum(ev.stop_time,ev.start_time+1)<=t-3.5+1e-8)).all()
                        assert ((speed<=r.threshold_px_s).sum(axis=0)>=122).all()
                        if stem=="samples":
                            box = np.linalg.norm(np.ptp(path[1:],axis=0),axis=1)
                            assert ((box>0)&(box<=15)).all()
        print(stem, len(df)//2, "pair instances verified including CV")


if __name__=="__main__":
    main()
