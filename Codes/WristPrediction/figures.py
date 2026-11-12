"""Reproduce the three report figures and summarize held-out errors."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from audit import draw_review
from recordings import LEADS_MS, Recording

DEVELOPMENT = "#276d79"
CROSS_DAY = "#a34e36"
INK = "#24383e"
DISPLAY = {
    "all_bands": "All three bands",
    "alpha": "Alpha · 8–<13 Hz",
    "beta": "Beta · 13–<30 Hz",
    "high_gamma": "High gamma · 76–100 Hz",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
})


def save(figure, directory, name):
    figure.savefig(directory / f"{name}.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def sample_figure(results, directory):
    figure, (axis, counts) = plt.subplots(1, 2, figsize=(9.6, 3.1), layout="constrained")
    axis.set_title("A   ECoG input by lead time", loc="left", weight="bold")
    for idx, lead in enumerate(LEADS_MS):
        stop = -lead / 1000
        axis.barh(3 - idx, 1, left=stop - 1, height=0.42,
                  color=DEVELOPMENT if idx == 0 else "#a5c6ca")
    axis.set_yticks(range(3, -1, -1), [f"{lead} ms" for lead in LEADS_MS])
    axis.set_xlim(-3.15, 0.25)
    axis.axvline(0, ls="--", color=CROSS_DAY)
    axis.text(0.98, 0.02, "Anchor", ha="right", va="bottom", transform=axis.transAxes, color=CROSS_DAY)
    axis.set_xlabel("Time from event or control anchor (s)")
    axis.xaxis.set_major_locator(MultipleLocator(0.5))

    counts.set_title("B   Events retained through screening", loc="left", weight="bold")
    stages = ("Labeled events", "Matched pairs", "Primary pairs", "All leads valid")
    for delta, session, color, label in (
        (0.17, "development", DEVELOPMENT, "Day 3 · development"),
        (-0.17, "cross_day", CROSS_DAY, "Day 4 · held out"),
    ):
        values = [
            results[f"{session}_recording"]["events"], results[f"{session}_screen"]["matched"],
            results[session]["all_bands"]["pairs"], results[session]["common_300"]["pairs"],
        ]
        y = np.arange(3, -1, -1) + delta
        counts.barh(y, values, height=0.29, label=label, color=color)
        for xpos, ypos in zip(values, y):
            counts.text(xpos + 4, ypos, f"{xpos}", va="center", fontsize=8)
    counts.set_yticks(range(3, -1, -1), stages)
    counts.set_xlim(0, max(results["cross_day_recording"]["events"], results["development_recording"]["events"]) * 1.15)
    counts.set_xlabel("Events or event–control pairs (count)")
    counts.legend(frameon=False, fontsize=8, loc="lower right")
    save(figure, directory, "figure_1_windows_and_screening")


def model_figure(results, directory):
    figure, axis = plt.subplots(figsize=(8.9, 3.0), layout="constrained")
    for delta, session, color, label, marker in (
        (0.14, "development", DEVELOPMENT, "Day 3 · out-of-fold", "o"),
        (-0.14, "cross_day", CROSS_DAY, "Day 4 · held out", "s"),
    ):
        for idx, name in enumerate(DISPLAY):
            value = results[session][name]["auroc"]
            lower, upper = results[session][name]["auroc_ci95"]
            y = len(DISPLAY) - 1 - idx + delta
            axis.hlines(y, lower, upper, color=color, lw=1.5)
            axis.plot(value, y, marker, color=color, ms=5, label=label if idx == 0 else None)
    axis.set_yticks(range(len(DISPLAY) - 1, -1, -1), DISPLAY.values())
    axis.axvline(0.5, ls="--", lw=1, color="#7f8786", label="Constant baseline")
    axis.set_xlabel("AUROC (unitless)")
    axis.set_xlim(0.25, 0.83)
    axis.set_ylim(-0.45, 3.65)
    axis.set_title("Performance at 300 ms by frequency band", loc="left", weight="bold")
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    save(figure, directory, "figure_2_model_comparison")


def lead_figure(results, directory):
    figure, axis = plt.subplots(figsize=(8.9, 3.0), layout="constrained")
    leads = np.asarray(LEADS_MS)
    for delta, session, color, label, marker in (
        (-18, "development", DEVELOPMENT, "Day 3 · out-of-fold", "o"),
        (18, "cross_day", CROSS_DAY, "Day 4 · held out", "s"),
    ):
        rows = [results[session][f"common_{lead}"] for lead in leads]
        if len({row["pairs"] for row in rows}) != 1:
            raise ValueError("Lead times must use the same matched cohort within a day.")
        values = np.array([row["auroc"] for row in rows])
        lower, upper = np.array([row["auroc_ci95"] for row in rows]).T
        axis.vlines(leads + delta, lower, upper, lw=1.5, color=color)
        axis.plot(leads + delta, values, marker=marker, color=color,
                  label=f"{label} ({rows[0]['pairs']} pairs)")
    axis.axhline(0.5, ls="--", lw=1, color="#7f8786")
    axis.set_xticks(leads)
    axis.set_ylim(0.25, 0.90)
    axis.set_xlabel("Time from window end to anchor (ms)")
    axis.set_ylabel("AUROC (unitless)")
    axis.set_title("Full-band performance on a common set of pairs", loc="left", weight="bold")
    axis.legend(frameon=False, fontsize=8, loc="upper right")
    save(figure, directory, "figure_3_lead_time")


def diagnose(results, directory, nwb):
    keys = ("right_wrist_p90_px_s", "left_wrist_p90_px_s", "right_excursion_pre_onset_px",
            "left_excursion_pre_onset_px", "median_grid_ptp_uv")
    summaries = {}
    for day in ("development", "cross_day"):
        rows = pd.read_csv(directory / f"{day}_windows.csv")
        primary = rows[rows["lead_ms"].eq(300) & rows["all_bands_score"].notna()].copy()
        primary["decision"] = primary["all_bands_score"] >= results["models"]["all_bands"]["threshold"]
        summaries[day] = {}
        for name, label in (("control", 0), ("reach", 1)):
            group = primary[primary["label"].eq(label)]
            summaries[day][name] = {
                "n": len(group), "median_score": float(group["all_bands_score"].median()),
                "median_pose_and_signal": {key: float(group[key].median()) for key in keys},
                "behavior": group["behavior"].value_counts().to_dict(),
                "median_abs_control_distance_s": float(group["control_offset_s"].abs().median()),
            }
        if day == "cross_day":
            primary["outcome"] = np.where(
                primary["label"].eq(1), np.where(primary["decision"], "tp", "fn"),
                np.where(primary["decision"], "fp", "tn"),
            )
            for outcome, group in primary.groupby("outcome"):
                summaries[day][outcome] = {
                    "n": len(group),
                    **{key: float(group[key].median()) for key in keys},
                }
            controls = primary[primary["label"].eq(0)].sort_values("all_bands_score", ascending=False)
            top = controls.head(3).assign(review_group="highest-scoring controls")
            typical = controls.iloc[np.linspace(3, len(controls) - 1, 3).round().astype(int)]
            typical = typical.assign(review_group="controls across remaining score range")
            sample = pd.concat([top, typical])
            (directory / "audit").mkdir(exist_ok=True)
            sample.to_csv(directory / "audit/cross_day_control_review.csv", index=False)
            with Recording(nwb) as recording:
                for part, group in enumerate((top, typical), 1):
                    draw_review(recording, group["anchor_s"], group["event_id"],
                                directory / f"audit/cross_day_control_review_{part}.png")
    (directory / "diagnostics.json").write_text(json.dumps(summaries, indent=2) + "\n")


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=here / "results")
    parser.add_argument("--data", type=Path, default=here.parents[1] / "AJILE12-pure-data")
    args = parser.parse_args()
    results = json.loads((args.out / "results.json").read_text())
    sample_figure(results, args.out)
    model_figure(results, args.out)
    lead_figure(results, args.out)
    diagnose(results, args.out, args.data / "sub-01_ses-4_behavior+ecephys.nwb")


if __name__ == "__main__":
    main()
