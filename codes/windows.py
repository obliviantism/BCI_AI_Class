"""Shared AJILE12 time-domain inputs. Run as a script to warm the optional cache."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MANIFEST = DATA / "processed/step3"
CACHE = ROOT / "outputs/ajile_windows_v1"
LAGS = (0, 250, 500, 750, 1000, 1500)
SESSIONS = {"train": "sub-01_ses-3", "validation": "sub-01_ses-3",
            "cross_day": "sub-01_ses-4", "cross_subject": "sub-02_ses-3"}


def source(session):
    path = DATA / "raw" / f"{session}_behavior+ecephys.nwb"
    table = pd.read_csv(DATA / "processed/step2/channels64.csv")
    m = table[table.session == session].sort_values("input_index")
    cols = m.signal_col.to_numpy(dtype=np.int64)
    if not (np.array_equal(m.input_index, np.arange(64)) and m.good.all()
            and len(set(cols)) == 64 and min(cols) >= 0):
        raise ValueError(f"Invalid channels for {session}")
    stat = path.stat()
    key = f"{session}-{stat.st_size}-{stat.st_mtime_ns}-{cols.tolist()}"
    return path, cols, CACHE / session / hashlib.sha256(key.encode()).hexdigest()[:16]


def read_context(src, k, cache=True):
    """Untransformed [−3.5,+1) s neighbourhood, 64 channels in input order."""
    path, cols, folder = src
    target = folder / f"{k}.npy"
    if cache and target.exists():
        x = np.load(target, allow_pickle=False)
    else:
        with h5py.File(path, "r") as f:
            s = f["acquisition/ElectricalSeries"]
            d = s["data"]
            if (s["starting_time"][()] != 0 or s["starting_time"].attrs["rate"] != 500
                    or d.attrs["conversion"] != 1e-6 or d.attrs["unit"] != "volts"
                    or d.attrs.get("offset", 0) != 0 or "channel_conversion" in s
                    or k < 1750 or k+500 > len(d)):
                raise ValueError(f"Unexpected timebase, scale or bounds: {path} at {k}")
            x = np.ascontiguousarray(d[k-1750:k+500, :][:, cols].T, dtype=np.float32)
        if cache:
            folder.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                np.save(tmp, x, allow_pickle=False)
            os.replace(tmp.name, target)
    if x.shape != (64, 2250) or x.dtype != np.float32:
        raise ValueError(f"Bad context: {target}")
    return x


def crop(context, stop):
    """Copy only the requested time range so later transforms cannot see the rest."""
    x = context[:, stop-1000:stop].copy()
    if x.shape != (64, 1000) or not np.isfinite(x).all() or (np.ptp(x, axis=1) == 0).any():
        raise ValueError("Invalid ECoG window")
    return torch.from_numpy(x)


class AJILEDataset(Dataset):
    def __init__(self, split, *, fold=0, task="anticipation", lag_ms=500, cache=True):
        allowed = ("train", "validation") if fold else ("train", "cross_day", "cross_subject")
        if fold not in range(6) or split not in allowed:
            raise ValueError(f"Incompatible split={split}, fold={fold}")
        if task == "detection" and lag_ms is None:
            field = "detection_end_excl"
        elif task == "anticipation" and lag_ms in LAGS:
            field = f"k_{lag_ms}ms"
        else:
            raise ValueError("Use detection with lag_ms=None or anticipation with a supported lag")
        session = SESSIONS[split]
        rows = pd.read_csv(MANIFEST / ("samples_cv.csv" if fold else "samples.csv"))
        role = "test" if split.startswith("cross_") else split
        rows = rows[(rows.fold == fold) & (rows.session == session) & (rows.split == role)]
        pairs = rows.groupby("pair_id").label.apply(lambda y: sorted(y.tolist()))
        if rows.empty or any(y != [0, 1] for y in pairs) or not rows.protocol.eq("p90_span").all():
            raise ValueError("Empty or incomplete paired manifest")
        if fold and not ((rows.block == fold) == (split == "validation")).all():
            raise ValueError("Unexpected validation block")
        ms = np.rint(rows.anchor_s*1000).astype(np.int64)
        decision = ms + 1000 if task == "detection" else ms - lag_ms
        if not ((rows.k_0ms == (ms+1)//2) & (rows[field] == (decision+1)//2)
                & (rows.detection_start == rows.k_0ms-500)).all():
            raise ValueError("Inconsistent anchor or window boundary")
        self.rows = rows.assign(stop_sample=rows[field]).reset_index(drop=True)
        self.src, self.cache = source(session), cache

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        k = int(row.k_0ms)
        end = int(row.stop_sample)
        x = crop(read_context(self.src, k, self.cache), 1750 + end - k)
        return dict(x=x, y=int(row.label), pair_id=row.pair_id, session=row.session,
                    anchor_s=float(row.anchor_s), start_sample=end-1000, stop_sample=end)


def make_loader(split, *, batch_size=32, seed=17, num_workers=0, **kwargs):
    return DataLoader(AJILEDataset(split, **kwargs), batch_size=batch_size,
                      shuffle=split == "train", num_workers=num_workers,
                      generator=torch.Generator().manual_seed(seed), drop_last=False)


if __name__ == "__main__":
    rows = pd.concat([pd.read_csv(MANIFEST / name) for name in ("samples.csv", "samples_cv.csv")])
    for session, group in rows.groupby("session"):
        src = source(session)
        indices = sorted(group.k_0ms.unique())
        print(session, len(indices), flush=True)
        for k in indices:
            read_context(src, int(k))
