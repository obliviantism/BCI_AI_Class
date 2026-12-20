"""Pair AJILE12 reaches with quiet controls. Run after verifyEvents.py."""
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
BASE = DATA / "processed" / "step2"
OUT = DATA / "processed" / "step3"
TRAIN = "sub-01_ses-3"
DAY = 86400
FPS = 30
JUMP = 100 * FPS  # pixels/s
MAX_SPAN = 15  # bounding box diagonal, pixels
LAGS = (0, 250, 500, 750, 1000, 1500)


def blocks(events):
    # Define boundaries before any quality filtering, using only raw training onsets.
    t = events.start_time.to_numpy()
    j = np.arange(1, 5) * len(t) // 5
    return np.r_[0, np.rint((t[j-1] + t[j]) / 2).astype(int), DAY]


def rolling_sum(x):
    cs = np.r_[0, np.cumsum(x, dtype=np.int32)]
    return cs[135:] - cs[:-135]


def span(x):
    return np.linalg.norm(np.ptp(x, axis=1), axis=-1)


class Day:
    def __init__(self, f, name, events, bounds, channels):
        self.name, self.ev, self.bounds = name, events, bounds
        self.signal = f["acquisition/ElectricalSeries/data"]
        self.cols = channels.sort_values("input_index").signal_col.to_numpy()
        assert len(set(self.cols)) == 64 and channels.good.all()
        self.xy = np.stack([f[f"processing/behavior/Position/{w}_Wrist/data"][:]
                            for w in "LR"], axis=1)
        self.speed = np.linalg.norm(np.diff(self.xy, axis=0, prepend=np.nan), axis=2) * FPS
        epochs = f["intervals/epochs"]
        self.labels = epochs["labels"].asstr()[:]
        self.a, self.z = epochs["start_time"][:], epochs["stop_time"][:]
        assert self.a[0] == 0 and self.z[-1] == DAY and np.array_equal(self.a[1:], self.z[:-1])
        awake = np.array([bool(s) and not s.startswith(("Sleep", "Blocklist")) for s in self.labels])
        frames = np.rint(np.r_[self.a, DAY]*FPS).astype(int)
        assert np.allclose(self.a*FPS, frames[:-1], atol=1e-5, rtol=0)
        self.valid = np.repeat(awake, np.diff(frames)) & (self.speed < JUMP).all(axis=1)
        for edge in bounds:
            self.valid[max(0, edge*FPS-FPS):edge*FPS+FPS] = False
        # Keep each control disjoint from every labelled reach and its analysis windows.
        free = self.valid.copy()
        for r in events.itertuples():
            free[int(np.floor(r.start_time*FPS))-105:int(np.ceil(max(r.stop_time, r.start_time+1)*FPS))] = False
        starts = np.flatnonzero(rolling_sum(free) == 135)
        p = starts[starts % 6 == 3] + 105  # pseudo-onset every 200 ms
        ep = np.searchsorted(self.z, p/FPS, side="right")
        keep = (self.a[ep] <= p/FPS-3.5+1e-9) & (self.z[ep] >= p/FPS+1-1e-9)
        self.p, self.ep = p[keep], ep[keep]
        self.target = 1 if events.wrist.iloc[0] == "r_wrist" else 0
        self.signal_ok = lru_cache(None)(self._signal_ok)

    def fit(self, fold):
        assert self.name == TRAIN
        use = self.valid.copy()
        if fold:
            use[self.bounds[fold-1]*FPS:self.bounds[fold]*FPS] = False
        return np.quantile(self.speed[use], [.25, .90])

    def _signal_ok(self, p):
        k = p * 500 // FPS
        x = self.signal[k-1750:k+500, :][:, self.cols]
        return bool(np.isfinite(x).all() and (np.ptp(x, axis=0)>0).all()
                    and not (x == 0).all(axis=1).any())

    def pool(self, threshold, strict):
        p = self.p
        keep = np.ones(len(p), dtype=bool)
        for w in (0, 1):
            keep &= rolling_sum(self.speed[:, w] <= threshold)[p-105] >= 122
        candidates = {}
        positions = np.flatnonzero(keep)
        for i in range(0, len(positions), 4096):
            ix = positions[i:i+4096]
            boxes = span(self.xy[p[ix,None] + np.arange(-105,30)])
            if not strict:
                ix = ix[((boxes > 0) & (boxes <= MAX_SPAN)).all(axis=1)]
            for j in ix:
                b = np.searchsorted(self.bounds, p[j]//FPS, side="right")
                key = (b, p[j]//(3600*FPS), self.labels[self.ep[j]])
                candidates.setdefault(key, []).append(p[j])
        return {key: np.array(values) for key, values in candidates.items()}

    def reason(self, r, threshold, strict):
        if r.prior_reach_overlap:
            return "prior_reach"
        if pd.notna(r.blocklist):
            return "blocklist"
        if r.nonfinite_values or r.flat_channels or r.all_zero_samples:
            return "ecog"
        p = r.pose_first_ge
        if np.min(abs(self.bounds - (r.start_time-1.25))) < 3.25:
            return "boundary"
        if not self.valid[p-105:p+30].all():
            return "pose_or_state"
        if (self.speed[p-15:p, self.target] <= threshold).sum() < 14:
            return "pre_speed"
        if not strict:
            distance = np.linalg.norm(np.ptp(self.xy[p-15:p,self.target], axis=0))
            if not 0 < distance <= MAX_SPAN:
                return "pre_span"
        return ""

    def pair(self, fold, threshold, strict):
        pool = self.pool(threshold, strict)
        used, rows = [], []
        for r in self.ev.itertuples():
            block = np.searchsorted(self.bounds, r.start_time, side="right")
            role = ("validation" if block == fold else "train") if fold else (
                "train" if self.name == TRAIN else "test")
            key = (block, int(r.start_time//3600), r.epoch)
            opts = pool.get(key, np.array([], dtype=int))
            reason = self.reason(r, threshold, strict)
            control, rejected = None, 0
            if not reason:
                for p in opts[np.argsort(abs(opts - r.start_time*FPS), kind="stable")]:
                    if any(abs(p-other) < 135 for other in used):
                        continue
                    if not self.signal_ok(int(p)):
                        rejected += 1
                        continue
                    control = int(p)
                    used.append(control)
                    break
                if control is None:
                    reason = "no_control"
            rows.append(dict(protocol="p25" if strict else "p90_span", fold=fold,
                             session=self.name, block=block, split=role, id=r.id,
                             hour=key[1], epoch=r.epoch, wrist=r.wrist, threshold_px_s=threshold,
                             start_time=r.start_time, candidates=len(opts), rejected_ecog=rejected,
                             reason=reason or "paired", rest_frame=control))
        return rows

    def samples(self, rows):
        for row in rows:
            if row["reason"] != "paired":
                continue
            r = self.ev.loc[row["id"]]
            for label in (1, 0):
                p = int(r.pose_first_ge if label else row["rest_frame"])
                ms = int(round(r.start_time*1000)) if label else p*1000//FPS
                k = (ms+1)//2
                record = {key: row[key] for key in ("protocol","fold","session","block","split",
                                                     "id","hour","epoch","wrist","threshold_px_s")}
                record.update(pair_id=f"{self.name}_{row['id']}", label=label,
                              anchor_s=ms/1000, pose_first_ge=p, detection_start=k-500,
                              detection_end_excl=k+500)
                for lag in LAGS:
                    record[f"k_{lag}ms"] = k-lag//2
                for w, side in enumerate("LR"):
                    sl = slice(p-105,p+30)
                    record[side+"_quiet_frames"] = int((self.speed[sl,w]<=row["threshold_px_s"]).sum())
                    record[side+"_span_px"] = np.linalg.norm(np.ptp(self.xy[sl,w], axis=0))
                yield record


def main():
    events = pd.read_csv(BASE/"events.csv")
    channels = pd.read_csv(BASE/"channels64.csv")
    pairs, samples, thresholds = [], [], {}
    for name, ev in events.groupby("session", sort=True):
        ev = ev.set_index("id", drop=False)
        edges = blocks(ev) if name == TRAIN else np.array([0,DAY])
        print(name, edges, flush=True)
        with h5py.File(DATA/"raw"/f"{name}_behavior+ecephys.nwb", "r") as f:
            day = Day(f, name, ev, edges, channels[channels.session == name])
            for fold in (range(6) if name == TRAIN else [0]):
                if name == TRAIN:
                    thresholds[fold] = day.fit(fold)
                for strict, threshold in zip((True,False), thresholds[fold]):
                    rows = day.pair(fold, threshold, strict)
                    pairs.extend(rows)
                    samples.extend(day.samples(rows))
                    print(fold, round(threshold,3), sum(x["reason"]=="paired" for x in rows),
                          sum(x["reason"]=="paired" and x["split"]=="validation" for x in rows),flush=True)
            del day
    audit = pd.DataFrame(pairs)
    audit["rest_frame"] = audit.rest_frame.astype("Int64")
    summary = audit.groupby(["protocol","fold","session","split","threshold_px_s","reason"]).size().unstack(fill_value=0)
    summary["raw"] = summary.sum(axis=1)
    df = pd.DataFrame(samples)
    OUT.mkdir(exist_ok=True)
    audit.to_csv(OUT/"audit.csv",index=False)
    summary.to_csv(OUT/"summary.csv")
    edges = blocks(events[events.session == TRAIN])
    pd.DataFrame({"block":range(1,6),"start_s":edges[:-1],"end_s":edges[1:]}).to_csv(OUT/"blocks.csv",index=False)
    for protocol, stem in [("p25","strict"), ("p90_span","samples")]:
        group = df[df.protocol == protocol]
        group[group.fold == 0].to_csv(OUT/f"{stem}.csv",index=False)
        group[group.fold != 0].to_csv(OUT/f"{stem}_cv.csv",index=False)


if __name__ == "__main__":
    main()
