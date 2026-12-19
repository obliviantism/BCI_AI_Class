"""Verify masks, reference reproducibility, checkpoint predictions and future invariance."""
import numpy as np
import pandas as pd
import torch
from ajile_dataset import read_context, crop
from train_ablation import (IND, LAGS, FREQS, LOW, SEEDS, OUT, PREV, CONDITIONS, AJILEDataset,
                            transform, masked, evaluate, tokens)


def verify(lag):
    src = OUT/f"{lag}ms"
    preds = pd.read_csv(src/"predictions.csv")
    prev = pd.read_csv(PREV/f"{lag}ms/predictions.csv")
    keys = ["split","pair_id","y","seed","start_sample","stop_sample","hour"]
    prev = prev[(prev.model=="IND") & (prev.fold==0)].set_index(keys).sort_index()
    assert len(prev)==276 and prev.index.is_unique
    for name,group in preds.groupby("condition"):
        ordered = group.set_index(keys).sort_index()
        assert ordered.index.equals(prev.index)
        assert np.isfinite(ordered.score).all()
        if name=="full":
            error = abs(ordered.score-prev.score).max()
            np.testing.assert_allclose(ordered.score,prev.score,atol=1e-5,rtol=1e-5)
    assert set(preds.condition)==set(CONDITIONS)
    results = []
    for split in ("cross_day","cross_subject"):
        ds = AJILEDataset(split,lag_ms=lag)
        x = torch.stack([item["x"] for item in ds])
        rng = np.random.default_rng(17)
        changed = []
        for r in ds.rows.itertuples():
            ctx = read_context(ds.src,r.k_0ms)
            end = 1750+r.stop_sample-r.k_0ms
            ctx[:,end:] = rng.normal(0,10000,ctx[:,end:].shape)
            changed.append(crop(ctx,end))
        other = torch.stack(changed)
        assert torch.equal(x,other)
        bank = torch.cat([transform(b) for b in x.split(8)])
        # Recompute the added bands after perturbation. Base bands already checked in Exp 2.
        for correct,start in [(False,7),(True,9)]:
            after = torch.cat([tokens(b,LOW,edge_correct=correct) for b in other.split(8)])
            assert torch.equal(bank[...,start:start+2].flatten(2),after)
        for name,active in CONDITIONS.items():
            v = masked(bank,name)
            n = 7 if name=="full" or name.startswith("drop") else 9
            assert v.shape==(len(x),10,64*n)
            for i,f in enumerate((FREQS+LOW)[:n]):
                j = i+2 if name.startswith("edge_") and i>=7 else i
                expected = bank[...,j] if f in active else torch.zeros_like(bank[...,j])
                assert torch.equal(v[...,i::n],expected)
            for seed in SEEDS:
                model = IND(n)
                model.load_state_dict(torch.load(src/f"{name}_{seed}.pt",weights_only=True,map_location="cpu"))
                score = evaluate(model,(v,),torch.arange(len(x)))
                rows = preds[(preds.split==split)&(preds.condition==name)&(preds.seed==seed)]
                np.testing.assert_array_equal(rows.pair_id,ds.rows.pair_id)
                np.testing.assert_array_equal(rows.y,ds.rows.label)
                np.testing.assert_allclose(score,rows.score,atol=1e-5,rtol=1e-5)
                results.append(dict(lag_ms=lag,split=split,condition=name,seed=seed,n=len(rows),
                                    reference_error=error,reload_error=abs(score-rows.score).max()))
    print(lag,"passed",error,flush=True)
    return results


if __name__=="__main__":
    torch.set_num_threads(2)
    checks = [row for lag in LAGS for row in verify(lag)]
    pd.DataFrame(checks).to_csv(OUT/"checks.csv",index=False)
