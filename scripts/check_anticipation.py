"""Reload Experiment 2 models. Test future invariance at fixed anchors and labels."""
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
import torch
from ajile_dataset import LAGS, AJILEDataset, read_context
from motor_models import EEGNet, IND, tokens
from run_baselines import features
from train_anticipation import OUT
from train_detection import SEEDS


def verify(lag):
    path = OUT/f"{lag}ms"
    df = pd.read_csv(path/"all_predictions.csv")
    assert (df.lag_ms==lag).all() and np.isfinite(df.score).all()
    ms = np.rint(df.anchor_s*1000).astype(int)-lag
    assert ((df.stop_sample-1)*2 < ms).all() and (df.stop_sample*2 >= ms).all()
    assert (df.stop_sample-df.start_sample==1000).all()
    assert (df.prediction==(df.score>=0)).all()
    keys = ["session","pair_id","fold","split","y","hour","anchor_s"]
    ref = df[df.model=="LR"].set_index(keys).sort_index().index
    assert ref.is_unique and len(ref)==92 + sum(len(AJILEDataset("validation",fold=f,lag_ms=lag)) for f in range(1,6))
    for _,g in df.groupby(["model","seed"]):
        assert g.set_index(keys).sort_index().index.equals(ref)
    rng = np.random.default_rng(17)
    checks = []
    for split in ("cross_day","cross_subject"):
        ds = AJILEDataset(split,lag_ms=lag)
        x = torch.stack([item["x"] for item in ds])
        altered = []
        for i,row in ds.rows.iterrows():
            k = int(row.k_0ms)
            ctx = read_context(ds.src,k)
            stop = int(row.stop_sample)-k+1750
            ctx[:,stop:] = rng.normal(0,1e4,ctx[:,stop:].shape)
            with patch("ajile_dataset.read_context",return_value=ctx):
                altered.append(ds[i]["x"])
        after = torch.stack(altered)
        assert torch.equal(x,after)
        power = features(x.numpy())
        power2 = features(after.numpy())
        np.testing.assert_array_equal(power,power2)
        wave = torch.cat([tokens(t) for t in x.split(8)])
        wave2 = torch.cat([tokens(t) for t in after.split(8)])
        assert torch.equal(wave,wave2)
        for (name,seed),g in df[df.split==split].groupby(["model","seed"]):
            np.testing.assert_array_equal(g.pair_id,ds.rows.pair_id)
            np.testing.assert_array_equal(g.y,ds.rows.label)
            if name in ("LR","LDA"):
                model = joblib.load(path/f"{name}.joblib")
                p,q = [model.predict_proba(v)[:,1] for v in (power,power2)]
                scaled = model[0].transform(power)
                manual = (scaled*model[-1].coef_[0]).sum(1)+model[-1].intercept_[0]
                np.testing.assert_allclose(manual,g.score,atol=1e-8)
            else:
                assert seed in SEEDS
                model = EEGNet() if name=="EEGNet" else IND()
                model.load_state_dict(torch.load(path/f"{name}_{seed}.pt",map_location="cpu",weights_only=True))
                model.eval()
                with torch.no_grad():
                    p,q = [torch.cat([model(b) for b in v.split(8)]).double().softmax(1)[:,1].numpy()
                           for v in ((x,after) if name=="EEGNet" else (wave,wave2))]
            np.testing.assert_allclose(p,q,rtol=0,atol=1e-7)
            np.testing.assert_allclose(p,g.probability,rtol=1e-4,atol=1e-4)
            checks.append(dict(lag_ms=lag,split=split,model=name,seed=seed,n=len(g),
                               max_future_change=abs(p-q).max(),max_reload_change=abs(p-g.probability).max()))
    pd.DataFrame(checks).to_csv(path/"checks.csv",index=False)
    print(lag,"passed",flush=True)
    return ref


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.backends.nnpack.set_flags(False)
    reference = None
    for lag in LAGS:
        idx = verify(lag)
        if reference is not None:
            assert reference.equals(idx)
        reference = idx
