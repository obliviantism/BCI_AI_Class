"""Step 2. Audit the three AJILE12 sessions and export zero-based indices."""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

DATA = Path(__file__).resolve().parents[1] / "data"
SESSIONS = {"sub-01_ses-3": ("r_wrist", 94, 85, 156),
            "sub-01_ses-4": ("r_wrist", 94, 91, 196),
            "sub-02_ses-3": ("l_wrist", 86, 85, 51)}
XYZ = ["x", "y", "z"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def channels(f, series, name, wrist, total, good):
    region = series["electrodes"]
    table = f[region.attrs["table"]]
    rows = region[:]
    check(len(rows) == total and len(set(rows)) == total and
          np.all((rows >= 0) & (rows < len(table["id"]))), "Invalid electrode region")
    df = pd.DataFrame(dict(session=name, signal_col=np.arange(total), electrode_row=rows,
                           electrode_id=table["id"][:][rows],
                           group=table["group_name"].asstr()[:][rows],
                           good=table["good"][:][rows]))
    for axis in XYZ:
        df[axis] = table[axis][:][rows]
    check(df.good.dtype == bool and df.good.sum() == good and df.electrode_id.is_unique
          and np.isfinite(df[XYZ]).all().all(), "Check electrode metadata")
    check((df.x < 0).all() if wrist == "r_wrist" else (df.x > 0).all(), "Hemisphere")
    return df


def align(df, reference, mirror):
    pool = df[df.good].copy()
    coords = pool[XYZ].to_numpy(copy=True)
    if mirror:
        coords[:, 0] *= -1
    cost = cdist(reference[XYZ], coords)
    if mirror:
        row, col = linear_sum_assignment(cost)
        check(np.array_equal(row, np.arange(64)), "Incomplete matching")
    else:
        col = pd.Index(pool.electrode_id).get_indexer(reference.electrode_id)
        check((col >= 0).all(), "Missing reference channel")
    matched = pool.iloc[col].copy().reset_index(drop=True)
    matched.insert(1, "input_index", np.arange(64))
    matched["reference_col"] = reference.signal_col.to_numpy()
    matched["mirrored_x"] = mirror
    matched["distance_mm"] = cost[np.arange(64), col]
    if not mirror:
        check(matched.distance_mm.max() < 1e-6 and
              np.array_equal(matched.group, reference.group), "Cross-day mismatch")
    return matched


def milliseconds(times):
    ms = np.rint(times * 1000).astype(np.int64)
    check(np.all(np.abs(times * 1000 - ms) < 1e-5), "Expected millisecond timestamps")
    return ms


def events(f, name, wrist, count, data, cols):
    r = f["intervals/reaches"]
    b = f["processing/behavior/ReachEvents"]
    t, end, u = r["start_time"][:], r["stop_time"][:], b["timestamps"][:]
    check(b.attrs["description"] == wrist and len(t) == len(u) == count and
          len(set(r["id"][:])) == count, "Reach metadata mismatch")
    check(np.all(np.diff(t) > 0) and np.all(np.diff(u) > 0) and
          np.all((end > t) & (end <= 86400)) and np.all(end[:-1] <= t[1:]),
          "Invalid intervals or event order")
    ms, alt = milliseconds(t), milliseconds(u)
    check(np.all(abs(ms - alt) <= 1), "Onset discrepancy exceeds 1 ms")
    # A 500 Hz sample occupies 2 ms. Integer ceiling avoids float rounding at ties.
    k = (ms + 1) // 2
    df = pd.DataFrame({key: r[key][:] for key in r})
    df.insert(0, "session", name)
    df["wrist"] = wrist
    df["reach_events_s"] = u
    df["start_minus_reach_ms"] = ms - alt
    df["alternate_k_differs"] = k != (alt + 1) // 2
    for side in ["L_Wrist", "R_Wrist"]:
        pose = f["processing/behavior/Position/" + side]
        check(pose["starting_time"][()] == 0 and pose["starting_time"].attrs["rate"] == 30
              and pose["data"].shape == (2592000, 2), "Pose timebase")
    df["pose_first_ge"] = (ms * 30 + 999) // 1000
    df["detection_start"] = k - 500
    df["detection_end_excl"] = k + 500
    for lag in [0, 250, 500, 750, 1000, 1500]:
        stop = k - lag // 2
        check(np.all(((stop - 1) * 2 < ms - lag) & (stop * 2 >= ms - lag)),
              "Decision boundary error")
        df[f"k_{lag}ms"] = stop
    check(np.all((k >= 1750) & (k + 500 <= len(data))), "Window outside recording")
    df["prior_reach_overlap"] = np.r_[False, end[:-1] > t[1:] - 3.5 + 1e-9]
    epochs = f["intervals/epochs"]
    a, z, labels = epochs["start_time"][:], epochs["stop_time"][:], epochs["labels"].asstr()[:]
    df["epoch"] = ["|".join(labels[(a <= x) & (z > x)]) for x in t]
    df["blocklist"] = ["|".join(sorted({label for label in labels[(a < x+1) & (z > x-3.5)]
                                       if label.startswith("Blocklist")})) for x in t]
    # Read only the full event neighbourhoods. These flags are diagnostics, not exclusions.
    stats = []
    for idx in k:
        x = data[idx-1750:idx+500, :][:, cols]
        stats.append((np.count_nonzero(~np.isfinite(x)), np.sum(np.ptp(x, axis=0) == 0),
                      np.sum(np.all(x == 0, axis=1))))
    df[["nonfinite_values", "flat_channels", "all_zero_samples"]] = stats
    return df


def main():
    tables, maps, reaches, summary = [], [], [], []
    for name, (wrist, total, good, count) in SESSIONS.items():
        print(name, flush=True)
        with h5py.File(DATA / "raw" / f"{name}_behavior+ecephys.nwb", "r") as f:
            identity = "sub-" + f["general/subject/subject_id"].asstr()[()] + "_ses-" + f["general/session_id"].asstr()[()]
            s = f["acquisition/ElectricalSeries"]
            check(identity == name and s["starting_time"][()] == 0 and
                  s["starting_time"].attrs["rate"] == 500 and s["data"].shape == (43200000, total)
                  and f["session_start_time"][()] == f["timestamps_reference_time"][()], "Timebase or ID")
            table = channels(f, s, name, wrist, total, good)
            if not tables:
                reference = table[table.good].head(64)
            mapping = align(table, reference, wrist == "l_wrist")
            ev = events(f, name, wrist, count, s["data"], mapping.signal_col.to_numpy())
            tables.append(table)
            maps.append(mapping)
            reaches.append(ev)
            summary.append(dict(session=name, good=good, total=total, wrist=wrist, events=count,
                                exact_ms=(ev.start_minus_reach_ms == 0).sum(),
                                changed_k=ev.alternate_k_differs.sum(),
                                prior_overlap=ev.prior_reach_overlap.sum(),
                                blocklist=ev.blocklist.ne("").sum(),
                                nonfinite=(ev.nonfinite_values > 0).sum(), flat=(ev.flat_channels > 0).sum(),
                                zeros=(ev.all_zero_samples > 0).sum(),
                                median_mm=mapping.distance_mm.median(), max_mm=mapping.distance_mm.max()))
    out = DATA / "processed" / "step2"
    out.mkdir(parents=True, exist_ok=True)
    for key, frames in [("electrodes", tables), ("channels64", maps), ("events", reaches)]:
        pd.concat(frames, ignore_index=True).to_csv(out / f"{key}.csv", index=False)
    report = pd.DataFrame(summary)
    report.to_csv(out / "summary.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
