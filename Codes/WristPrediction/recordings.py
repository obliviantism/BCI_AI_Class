"""Read released AJILE12 signals, build matched pairs, and audit time boundaries."""

from bisect import bisect_left
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import periodogram

LEADS_MS = (300, 600, 1000, 2000)
BANDS = {"alpha": (8, 13), "beta": (13, 30), "high_gamma": (76, 100)}
BLOCK_SECONDS = 1800
WINDOW_SECONDS = 1
MOTION_LIMIT_PX = 12
MAX_FRAME_STEP_PX = 50
CANDIDATE_SECONDS = 300
BAD_PTP_UV = 2000
BAD_STEP_UV = 500
MIN_CHANNEL_VALID_FRACTION = 0.95


def time_index(time, rate, start):
    """First index whose timestamp is at or after time (tolerate float roundoff)."""
    relative = (time - start) * rate
    nearest = round(relative)
    return int(nearest if abs(nearest - relative) < 1e-7 else np.ceil(relative))


def band_power(window, rate):
    frequencies, spectrum = periodogram(window, fs=rate, window="hann", axis=0)
    step = frequencies[1] - frequencies[0]
    bands = []
    for name, (low, high) in BANDS.items():
        inside = (frequencies >= low) & (
            (frequencies <= high) if name == "high_gamma" else (frequencies < high)
        )
        power = spectrum[inside].sum(axis=0) * step
        bands.append(np.log(np.maximum(power, 1e-12)))
    return np.stack(bands, axis=-1)


def signal_quality(window, rate):
    finite = np.isfinite(window).all(axis=0)
    clean = np.where(np.isfinite(window), window, 0)
    peak_to_peak = np.ptp(clean, axis=0)
    biggest_step = np.max(np.abs(np.diff(clean, axis=0)), axis=0)
    cumulative_zeros = np.cumsum(clean == 0, axis=0)
    cumulative_zeros = np.vstack([np.zeros((1, clean.shape[1]), dtype=int), cumulative_zeros])
    width = int(0.1 * rate)
    zero_run = np.any(cumulative_zeros[width:] - cumulative_zeros[:-width] == width, axis=0)
    valid = finite & ~zero_run & (peak_to_peak > 1e-6)
    valid &= (peak_to_peak <= BAD_PTP_UV) & (biggest_step <= BAD_STEP_UV)
    return valid, peak_to_peak


class Recording:
    def __init__(self, path):
        self.path = Path(path)
        self.file = h5py.File(path, "r")
        electrical = self.file["acquisition/ElectricalSeries"]
        self.data = electrical["data"]
        self.start = float(electrical["starting_time"][()])
        self.rate = int(electrical["starting_time"].attrs["rate"])
        self.uv = float(self.data.attrs["conversion"]) * 1e6
        self.offset_uv = float(self.data.attrs.get("offset", 0)) * 1e6
        if self.rate != 500 or "channel_conversion" in electrical:
            raise ValueError("Expected the verified AJILE12 500 Hz, shared-conversion format.")

        electrodes = self.file["general/extracellular_ephys/electrodes"]
        rows = electrical["electrodes"][:]
        columns = np.flatnonzero(electrodes["group_name"][:][rows] == b"GRID")
        grid_rows = rows[columns]
        order = np.argsort(electrodes["id"][:][grid_rows])
        self.columns = columns[order]
        self.grid_rows = grid_rows[order]
        self.ids = electrodes["id"][:][self.grid_rows]
        self.author_good = electrodes["good"][:][self.grid_rows]
        self.coords = np.column_stack([electrodes[key][:][self.grid_rows] for key in "xyz"])

        behavior = self.file["processing/behavior"]
        events = behavior["ReachEvents"]
        self.side = events.attrs["description"]
        reaches = self.file["intervals/reaches"]
        self.onsets = events["timestamps"][:]
        self.event_ids = reaches["id"][:]
        self.stops = reaches["stop_time"][:]
        differences = np.abs(self.onsets - reaches["start_time"][:])
        if not np.all(differences <= 0.002) or not np.all(np.diff(self.onsets) > 0):
            raise ValueError("ReachEvents and reaches do not have a one-to-one onset mapping.")
        if np.any(self.stops <= self.onsets):
            raise ValueError("A reach ends at or before its onset.")
        self.alignment_ms = float(differences.max() * 1000)
        self.prefix_max_stop = np.maximum.accumulate(self.stops)

        epochs = self.file["intervals/epochs"]
        self.epoch_starts = epochs["start_time"][:]
        self.epoch_stops = epochs["stop_time"][:]
        self.epoch_labels = epochs["labels"].asstr()[:]
        self.wrists = [behavior[f"Position/{side}_Wrist"] for side in ("R", "L")]
        self.pose_start = float(self.wrists[0]["starting_time"][()])
        self.pose_rate = int(self.wrists[0]["starting_time"].attrs["rate"])
        for wrist in self.wrists:
            if (wrist["starting_time"][()] != self.pose_start
                    or wrist["starting_time"].attrs["rate"] != self.pose_rate
                    or wrist["data"].shape != self.wrists[0]["data"].shape):
                raise ValueError("The two wrists do not share a pose time grid.")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()

    def metadata(self):
        return {
            "file": self.path.name,
            "bytes": self.path.stat().st_size,
            "nwb_version": self.file.attrs["nwb_version"],
            "nwb_identifier": self.file["identifier"].asstr()[()],
            "events": len(self.onsets),
            "wrist": self.side,
            "max_onset_disagreement_ms": self.alignment_ms,
            "ecog_rate_hz": self.rate,
            "ecog_start_s": self.start,
            "ecog_shape": list(self.data.shape),
            "grid_ids": self.ids.tolist(),
            "author_good_grid_ids": self.ids[self.author_good].tolist(),
            "pose_rate_hz": self.pose_rate,
            "pose_start_s": self.pose_start,
        }

    def bounds(self, anchor, lead_ms):
        cutoff = anchor - lead_ms / 1000
        end = time_index(cutoff, self.rate, self.start)
        begin = end - WINDOW_SECONDS * self.rate
        if not 0 <= begin < end <= len(self.data):
            raise ValueError("Window falls outside the ECoG recording.")
        if not self.start + (end - 1) / self.rate < cutoff:
            raise ValueError("Last sample is at or past the prediction cutoff.")
        block = int(anchor // BLOCK_SECONDS)
        if (int((self.start + begin / self.rate) // BLOCK_SECONDS) != block
                or int((self.start + (end - 1) / self.rate) // BLOCK_SECONDS) != block):
            raise ValueError("An ECoG window crosses a time block.")
        return begin, end

    def read_grid(self, begin, end):
        columns = np.sort(self.columns)
        raw = self.data[begin:end, columns]
        return raw[:, np.searchsorted(columns, self.columns)] * self.uv + self.offset_uv

    def support_reason(self, anchor):
        """Require all analysis windows and onset QA to fit in the same labeled epoch."""
        block = int(anchor // BLOCK_SECONDS)
        if (int((anchor - 3) // BLOCK_SECONDS) != block
                or anchor + 1 > (block + 1) * BLOCK_SECONDS):
            return "block_boundary", ""
        idx = np.searchsorted(self.epoch_starts, anchor - 3, side="right") - 1
        if idx < 0 or self.epoch_stops[idx] < anchor + 1:
            return "epoch_boundary", ""
        label = self.epoch_labels[idx]
        if not label or label.startswith("Blocklist") or label == "Sleep/rest":
            return "excluded_behavior", label
        return "", label

    def reach_overlaps(self, begin, end):
        idx = np.searchsorted(self.onsets, end, side="left") - 1
        return idx >= 0 and self.prefix_max_stop[idx] > begin

    def pose(self, begin, end):
        left = time_index(begin, self.pose_rate, self.pose_start)
        right = time_index(end, self.pose_rate, self.pose_start)
        if not 0 <= left < right <= len(self.wrists[0]["data"]):
            return np.array([]), np.empty((0, 2, 2))
        time = self.pose_start + np.arange(left, right) / self.pose_rate
        wrists = np.stack([wrist["data"][left:right] for wrist in self.wrists], axis=1)
        return time, wrists


def pose_summary(anchor, time, wrists, rate):
    """Return only label-QC and matching metadata, in right/left wrist order."""
    valid = (time >= anchor - 3) & (time < anchor + 1)
    if valid.sum() < 4 * rate - 1 or not np.isfinite(wrists[valid]).all():
        return None
    raw = wrists[valid]
    if np.any(np.all(raw == 0, axis=2)):
        return None
    if np.max(np.linalg.norm(np.diff(raw, axis=0), axis=-1)) > MAX_FRAME_STEP_PX:
        return None
    time = time[valid]
    smooth = median_filter(raw, size=(3, 1, 1), mode="nearest")
    midpoint = (time[1:] + time[:-1]) / 2
    speed = np.linalg.norm(np.diff(smooth, axis=0), axis=-1) * rate
    summaries = []
    for lead in LEADS_MS:
        cutoff = anchor - lead / 1000
        window = (midpoint >= cutoff - 1) & (midpoint < cutoff)
        summaries.append(np.percentile(speed[window], [50, 90], axis=0))
    near = (time >= anchor - 0.3) & (time < anchor + 0.5)
    excursion = np.max(np.linalg.norm(smooth[near] - np.median(smooth[near][:3], axis=0), axis=-1), axis=0)
    before = (time >= anchor - 0.3) & (time < anchor)
    early = np.max(np.linalg.norm(smooth[before] - smooth[before][0], axis=-1), axis=0)
    return np.array(summaries), excursion, early


def overlaps(supports, start):
    """Search a sorted list of starts of equal-length [start, start+2.7) spans."""
    idx = bisect_left(supports, start)
    duration = 3 - LEADS_MS[0] / 1000
    return ((idx > 0 and supports[idx - 1] + duration > start + 1e-8)
            or (idx < len(supports) and start + duration > supports[idx] + 1e-8))


def make_pairs(recording, limit=None):
    """Select positives first, then match chronologically without reusing ECoG."""
    events = list(range(len(recording.onsets)))[:limit]
    positive_spans = []
    positives = []
    audit = []
    for idx in events:
        anchor = recording.onsets[idx]
        reason, label = recording.support_reason(anchor)
        row = {
            "event_id": int(recording.event_ids[idx]),
            "anchor_s": float(anchor),
            "block": int(anchor // BLOCK_SECONDS),
            "behavior": str(label),
            "status": reason,
        }
        audit.append(row)
        if reason:
            continue
        if overlaps(positive_spans, anchor - 3):
            row["status"] = "positive_window_overlap"
            continue
        time, wrists = recording.pose(anchor - 3.05, anchor + 1.05)
        summary = pose_summary(anchor, time, wrists, recording.pose_rate)
        if summary is None:
            row["status"] = "positive_pose_quality"
            continue
        positive_spans.append(anchor - 3)
        positives.append((row, summary))

    occupied = positive_spans.copy()
    pairs = []
    for row, positive_pose in positives:
        anchor = row["anchor_s"]
        begin = max(anchor - CANDIDATE_SECONDS, row["block"] * BLOCK_SECONDS)
        end = min(anchor + CANDIDATE_SECONDS, (row["block"] + 1) * BLOCK_SECONDS)
        time, wrists = recording.pose(max(begin - 3.05, recording.pose_start), end + 1.05)
        best = None
        for control in np.arange(np.ceil(begin * 2), np.floor(end * 2) + 1) / 2:
            if overlaps(occupied, control - 3) or recording.reach_overlaps(control - 3, control + 1):
                continue
            reason, label = recording.support_reason(control)
            if reason or label != row["behavior"]:
                continue
            first, last = np.searchsorted(time, [control - 3, control + 1])
            negative_pose = pose_summary(control, time[first:last], wrists[first:last], recording.pose_rate)
            if negative_pose is None or negative_pose[1][0] > MOTION_LIMIT_PX:
                continue
            distance = float(np.mean(np.abs(np.log1p(positive_pose[0]) - np.log1p(negative_pose[0]))))
            key = (distance, abs(control - anchor), control)
            if best is None or key < best[0]:
                best = key, negative_pose
        if best is None:
            row["status"] = "no_matched_control"
            continue
        key, negative_pose = best
        control = float(key[-1])
        occupied.insert(bisect_left(occupied, control - 3), control - 3)
        row["status"] = "matched"
        pairs.append({
            **row,
            "control_s": control,
            "control_offset_s": control - anchor,
            "pose_distance": key[0],
            "poses": (negative_pose, positive_pose),
        })
    return pairs, audit


def extract_windows(recording, pairs):
    """Read a source chunk at a time and cache only features and quality flags."""
    shape = (len(pairs), 2, len(LEADS_MS), len(recording.ids))
    features = np.empty((*shape, len(BANDS)))
    valid = np.empty(shape, dtype=bool)
    amplitude = np.empty(shape)
    samples = np.empty((*shape[:3], 2), dtype=np.int64)
    windows = []
    for pair_index, pair in enumerate(pairs):
        for label, anchor in enumerate((pair["control_s"], pair["anchor_s"])):
            for lead_index, lead in enumerate(LEADS_MS):
                key = (pair_index, label, lead_index)
                begin, end = recording.bounds(anchor, lead)
                samples[key] = begin, end
                windows.append((begin, end, key))
    # Alternate leads can overlap within an anchor. Different anchors cannot.
    spans = sorted((row[:, 0].min(), row[:, 1].max()) for row in samples.reshape(-1, len(LEADS_MS), 2))
    if any(previous[1] > following[0] for previous, following in zip(spans, spans[1:])):
        raise ValueError("Different anchors share ECoG samples.")
    chunk_size = recording.data.chunks[0]
    cache = {}
    for begin, end, key in sorted(windows):
        chunks = range(begin // chunk_size, (end - 1) // chunk_size + 1)
        cache = {
            idx: cache[idx] if idx in cache else recording.read_grid(
                idx * chunk_size, min((idx + 1) * chunk_size, len(recording.data))
            )
            for idx in chunks
        }
        window = np.concatenate([
            cache[idx][max(0, begin - idx * chunk_size):end - idx * chunk_size]
            for idx in chunks
        ])
        valid[key], amplitude[key] = signal_quality(window, recording.rate)
        features[key] = band_power(window, recording.rate)
    return {"features": features, "valid": valid, "amplitude": amplitude, "samples": samples}


def check_future_invariance(recording, anchor, lead, model=None, columns=None):
    begin, end = recording.bounds(anchor, lead)
    segment = recording.read_grid(begin, end + recording.rate)
    baseline = band_power(segment[:end - begin], recording.rate)
    segment[end - begin:] = np.random.default_rng(38).normal(0, 1e5, segment[end - begin:].shape)
    changed = band_power(segment[:end - begin], recording.rate)
    np.testing.assert_array_equal(baseline, changed)
    if model is not None:
        before = model.predict_proba(baseline[columns].reshape(1, -1))
        after = model.predict_proba(changed[columns].reshape(1, -1))
        np.testing.assert_array_equal(before, after)
    return {"anchor_s": anchor, "lead_ms": lead, "replaced_future_samples": recording.rate}
