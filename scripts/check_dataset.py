"""Integration checks for the step 4 loaders against the original NWBs."""
import argparse

import h5py
import numpy as np
import pandas as pd
import torch

from ajile_dataset import DATA, LAGS, ROOT, AJILEDataset, make_loader, crop, read_context


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    summary = []
    rng = np.random.default_rng(17)
    mapping = pd.read_csv(DATA/"processed/step2/channels64.csv")
    for fold in range(6):
        seen = set()
        splits = ("train", "validation") if fold else ("train", "cross_day", "cross_subject")
        for split in splits:
            reference = None
            for lag in (None, *LAGS):
                task = "detection" if lag is None else "anticipation"
                loader = make_loader(split, fold=fold, task=task, lag_ms=lag)
                ds = loader.dataset
                sequence = []
                zero_count = 0
                for b in loader:
                    x, y = b["x"], b["y"]
                    assert x.shape == (len(y),64,1000) and x.dtype == torch.float32
                    assert y.dtype == torch.long and torch.isfinite(x).all()
                    assert (b["stop_sample"]-b["start_sample"] == 1000).all()
                    zero_count += int((x == 0).all(dim=1).any(dim=1).sum())
                    t = torch.round(b["anchor_s"]*1000).long()
                    boundary = t + 1000 if lag is None else t - lag
                    k = b["stop_sample"]
                    assert ((2*(k-1) < boundary) & (2*k >= boundary)).all()
                    sequence.extend(zip(b["pair_id"], y.tolist(), t.tolist()))
                assert len(sequence) == len(ds) and sum(y for _,y,_ in sequence)*2 == len(ds)
                if reference is None:
                    reference = sequence
                    ids = set(ds.rows.pair_id)
                    assert not seen.intersection(ids)
                    seen.update(ids)
                assert sequence == reference
                if not fold:
                    # Independent direct slice in the source's original channel order.
                    r = ds.rows.iloc[0]
                    cols = mapping[mapping.session == r.session].sort_values("input_index").signal_col
                    stop = int(r.stop_sample)
                    with h5py.File(ds.src[0], "r") as f:
                        raw = f["acquisition/ElectricalSeries/data"][stop-1000:stop]
                    np.testing.assert_array_equal(ds[0]["x"].numpy(), raw[:,cols].T)
                    if lag is not None:
                        context = read_context(ds.src, int(r.k_0ms))
                        end = 1750-lag//2
                        context[:,end:] = rng.normal(size=context[:,end:].shape)
                        assert torch.equal(crop(context,end),ds[0]["x"])
                summary.append(dict(fold=fold, split=split, task=task, lag_ms=lag,
                                    samples=len(ds), pairs=len(ds)//2, batches=len(loader),
                                    windows_with_all_channel_zero=zero_count))
            print(fold, split, len(ds), "samples x 7 passed", flush=True)
    for split, fold in [("cross_day",1),("validation",0),("train",6)]:
        try:
            AJILEDataset(split,fold=fold)
        except ValueError:
            continue
        raise AssertionError("Invalid split accepted")
    one = next(iter(make_loader("train",fold=1)))
    repeat = next(iter(make_loader("train",fold=1,num_workers=args.workers)))
    assert one["pair_id"] == repeat["pair_id"] and torch.equal(one["x"],repeat["x"])
    report = pd.DataFrame(summary)
    report["lag_ms"] = report.lag_ms.astype("Int64")
    out = ROOT / "data/processed/step4"
    out.mkdir(exist_ok=True)
    report.to_csv(out/"loader_checks.csv",index=False)
    print(report.samples.sum(),"windows passed, zero flags:",report.windows_with_all_channel_zero.sum())


if __name__ == "__main__":
    main()
