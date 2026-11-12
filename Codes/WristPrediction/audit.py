"""Review evenly distributed development-day events on a shared time axis."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recordings import BLOCK_SECONDS, Recording, check_future_invariance, time_index


def draw_review(recording, anchors, event_ids, path):
    figure, axes = plt.subplots(len(anchors), 3, figsize=(10, 2.0 * len(anchors)), squeeze=False)
    figure.suptitle("AJILE12 alignment review | Time relative to the annotated anchor", weight="bold")
    rows = []
    grid = int(np.flatnonzero(recording.author_good)[0])
    for idx, (anchor, event_id) in enumerate(zip(anchors, event_ids)):
        times, wrists = recording.pose(anchor - 1.5, anchor + 1.5)
        begin = max(0, time_index(anchor - 1.5, recording.rate, recording.start))
        end = min(len(recording.data), time_index(anchor + 1.5, recording.rate, recording.start))
        ecog = recording.data[begin:end, recording.columns[grid]] * recording.uv + recording.offset_uv
        ecog_time = recording.start + np.arange(begin, end) / recording.rate - anchor
        row = {"event_id": event_id, "anchor_s": anchor, "ecog_finite_fraction": np.isfinite(ecog).mean()}
        for wrist, name in enumerate(("Right", "Left")):
            position = wrists[:, wrist]
            reference = position[np.argmin(abs(times - anchor))]
            axes[idx, wrist].plot(times - anchor, position[:, 0] - reference[0], lw=1, label="x")
            axes[idx, wrist].plot(times - anchor, position[:, 1] - reference[1], lw=1, label="y")
            row[f"{name.lower()}_finite_fraction"] = np.isfinite(position).all(axis=1).mean()
        axes[idx, 0].set_ylabel(f"{event_id} | {anchor / 3600:.2f} h\nPosition (px)")
        axes[idx, 2].plot(ecog_time, ecog, lw=0.55, color="#27596b")
        axes[idx, 2].set_ylabel("ECoG (µV)")
        for ax in axes[idx]:
            ax.axvspan(-1.3, -0.3, color="#6cb4b1", alpha=0.24)
            ax.axvline(0, ls="--", lw=1, color="#a04b32")
            ax.set_xlim(-1.5, 1.5)
        rows.append(row)
    axes[0, 0].set_title("Right wrist")
    axes[0, 1].set_title("Left wrist")
    axes[0, 2].set_title(f"GRID electrode {recording.ids[grid]}")
    axes[0, 1].legend(ncol=2, loc="upper left", fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Time relative to anchor (s)")
    figure.tight_layout()
    figure.savefig(path, dpi=165, bbox_inches="tight")
    plt.close(figure)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nwb", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with Recording(args.nwb) as recording:
        blocks = (recording.onsets // BLOCK_SECONDS).astype(int)
        unique = np.unique(blocks)
        selected = unique[np.linspace(0, len(unique) - 1, min(20, len(unique))).round().astype(int)]
        indices = []
        for block in selected:
            eligible = np.flatnonzero(blocks == block)
            indices.append(eligible[len(eligible) // 2])
        rows = []
        for page, group in enumerate(np.array_split(indices, (len(indices) + 4) // 5), 1):
            rows.extend(draw_review(
                recording, recording.onsets[group], recording.event_ids[group],
                args.out / f"development_alignment_{page}.png",
            ))
        pd.DataFrame(rows).to_csv(args.out / "development_alignment.csv", index=False)
        check_future_invariance(recording, float(recording.onsets[indices[0]]), 300)
        print(f"Generated {len(rows)} alignment traces across {len(selected)} blocks.")


if __name__ == "__main__":
    main()
