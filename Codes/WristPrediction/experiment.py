"""Develop and evaluate an ECoG-only AJILE12 wrist-movement classifier."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from recordings import (
    BANDS, LEADS_MS, MIN_CHANNEL_VALID_FRACTION, Recording, check_future_invariance,
    extract_windows, make_pairs,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE_FILES = ("recordings.py", "experiment.py")
C_VALUES = (0.01, 0.1, 1.0, 10.0)
BOOTSTRAPS = 2000
PRIMARY = "all_bands"
DANDI_RELEASE = "10.48324/dandi.000055/0.220127.0436"


@dataclass
class Session:
    pairs: list
    audit: list
    arrays: dict
    metadata: dict

    @property
    def blocks(self):
        return np.array([pair["block"] for pair in self.pairs])

    def channel_mask(self, training):
        primary = self.arrays["valid"][training, :, 0]
        return primary.mean(axis=(0, 1)) >= MIN_CHANNEL_VALID_FRACTION

    def eligible(self, channels, common):
        valid = self.arrays["valid"][:, :, :, channels]
        if not common:
            valid = valid[:, :, :1]
        return valid.all(axis=(1, 2, 3))

    def design(self, rows, channels, lead, bands):
        data = self.arrays["features"][rows, :, lead][:, :, channels][:, :, :, bands]
        return data.reshape(len(rows) * 2, int(channels.sum()) * len(bands))


def get_session(recording, limit=None):
    pairs, audit = make_pairs(recording, limit=limit)
    print(f"{recording.path.name} | {dict(Counter(row['status'] for row in audit))}", flush=True)
    if not pairs:
        raise ValueError("No matching event and control pairs.")
    arrays = extract_windows(recording, pairs)
    return Session(pairs, audit, arrays, recording.metadata())


def groups_for_development(session):
    eligible_blocks = len(np.unique(session.blocks))
    if eligible_blocks < 2:
        raise ValueError("Validation requires at least two matched time blocks.")
    # Eligibility depends on the mask learned within each training fold. If
    # that screen empties a fold, retry with one held-out block per fold.
    for folds in dict.fromkeys((min(5, eligible_blocks), eligible_blocks)):
        split = GroupKFold(n_splits=folds)
        splits = list(split.split(session.blocks, groups=session.blocks))
        if all(session.eligible(session.channel_mask(train), False)[test].any() for train, test in splits):
            return splits
    raise ValueError("Signal-quality screening leaves an empty validation fold.")


def labels(n_pairs):
    return np.tile((0, 1), n_pairs)


def choose_threshold(y, score):
    fpr, tpr, thresholds = roc_curve(y, score, drop_intermediate=False)
    best = np.flatnonzero(np.isclose(tpr - fpr, np.max(tpr - fpr)))
    values = np.clip(thresholds[best], 0, 1)
    return float(values[np.argmin(np.abs(values - 0.5))])


def scenario_specs():
    all_bands = list(range(len(BANDS)))
    yield PRIMARY, 0, all_bands, False
    for band, name in enumerate(BANDS):
        yield name, 0, [band], False
    for lead, lead_ms in enumerate(LEADS_MS):
        yield f"common_{lead_ms}", lead, all_bands, True


def train_scenarios(session):
    splits = groups_for_development(session)
    fold_ids = np.full(len(session.pairs), -1)
    for fold, (_, test) in enumerate(splits):
        fold_ids[test] = fold
    if np.any(fold_ids < 0):
        raise ValueError("A matched pair has no fold assignment.")
    print(f"Development folds: {len(splits)}", flush=True)
    output = {}
    for name, lead, bands, common in scenario_specs():
        scores = np.full((len(C_VALUES), len(session.pairs), 2), np.nan)
        fold_auc = []
        for train, test in splits:
            if set(session.blocks[train]) & set(session.blocks[test]):
                raise ValueError("Training and validation share a time block.")
            channels = session.channel_mask(train)
            if not channels.any():
                raise ValueError("No GRID channel passed training quality screening.")
            eligible = session.eligible(channels, common)
            train = train[eligible[train]]
            test = test[eligible[test]]
            if not len(train) or not len(test):
                continue
            train_x = session.design(train, channels, lead, bands)
            test_x = session.design(test, channels, lead, bands)
            fold_row = []
            for c_idx, c in enumerate(C_VALUES):
                model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
                model.fit(train_x, labels(len(train)))
                predictions = model.predict_proba(test_x)[:, 1]
                scores[c_idx, test] = predictions.reshape(-1, 2)
                fold_row.append(roc_auc_score(labels(len(test)), predictions))
            fold_auc.append(fold_row)

        if len(fold_auc) < 2:
            raise ValueError(f"{name} has fewer than two nonempty validation folds.")
        means = np.mean(fold_auc, axis=0)
        best = int(np.argmax(means))
        oof = scores[best]
        in_oof = np.isfinite(oof).all(axis=1)
        threshold = choose_threshold(labels(in_oof.sum()), oof[in_oof].ravel())
        channels = session.channel_mask(np.arange(len(session.pairs)))
        train = np.flatnonzero(session.eligible(channels, common))
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C_VALUES[best], max_iter=1000))
        model.fit(session.design(train, channels, lead, bands), labels(len(train)))
        output[name] = {
            "model": model,
            "channels": channels,
            "lead": lead,
            "bands": bands,
            "common": common,
            "c": C_VALUES[best],
            "mean_fold_auroc_by_c": means.tolist(),
            "nonempty_folds": len(fold_auc),
            "threshold": threshold,
            "development_fit": train,
            "development_oof": oof,
        }
        print(f"{name} | C={C_VALUES[best]} | train={len(train)} pairs | OOF={in_oof.sum()} pairs", flush=True)
    return output, fold_ids


def metrics(scores, blocks, threshold, seed=73):
    valid = np.isfinite(scores).all(axis=1)
    scores = scores[valid]
    blocks = blocks[valid]
    if not len(scores):
        raise ValueError("No eligible pairs to score.")
    y = labels(len(scores))
    predictions = scores.ravel() >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=(0, 1)).ravel()
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    unique, block_index = np.unique(blocks, return_inverse=True)
    # Each cell is the number of positive/negative score comparisons won
    # by the positive, with ties counted as half, for one ordered block pair.
    comparisons = scores[:, 1, None] - scores[None, :, 0]
    wins = (comparisons > 0) + 0.5 * (comparisons == 0)
    by_block = np.eye(len(unique))[block_index]
    block_wins = by_block.T @ wins @ by_block
    n_by_block = by_block.sum(axis=0)
    correct = by_block.T @ ((scores[:, 0] < threshold) + (scores[:, 1] >= threshold).astype(int))
    auc = float(block_wins.sum() / len(scores)**2)
    np.testing.assert_allclose(auc, roc_auc_score(y, scores.ravel()), atol=1e-12)
    intervals = {}
    if len(unique) > 1:
        weights = np.random.default_rng(seed).multinomial(
            len(unique), np.full(len(unique), 1 / len(unique)), size=BOOTSTRAPS
        )
        sizes = weights @ n_by_block
        aucs = np.einsum("bi,ij,bj->b", weights, block_wins, weights) / sizes**2
        baccs = (weights @ correct) / (2 * sizes)
        intervals = {
            "auroc_ci95": np.percentile(aucs, [2.5, 97.5]).tolist(),
            "balanced_accuracy_ci95": np.percentile(baccs, [2.5, 97.5]).tolist(),
        }
    return {
        "pairs": len(scores),
        "blocks": len(unique),
        "auroc": auc,
        "balanced_accuracy": float((sensitivity + specificity) / 2),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "paired_ranking": float(np.mean(np.diag(wins))),
        **intervals,
    }


def save_sample_audit(session, out, name, fold_ids=None, models=None, frozen_scores=None):
    pd.DataFrame(session.audit).to_csv(out / f"{name}_event_screen.csv", index=False)
    rows = []
    for idx, pair in enumerate(session.pairs):
        for label, anchor in enumerate((pair["control_s"], pair["anchor_s"])):
            pose = pair["poses"][label]
            for lead_index, lead in enumerate(LEADS_MS):
                begin, end = session.arrays["samples"][idx, label, lead_index]
                rows.append({
                    "event_id": pair["event_id"], "block": pair["block"], "behavior": pair["behavior"],
                    "label": label, "anchor_s": anchor, "lead_ms": lead,
                    "cutoff_s": anchor - lead / 1000, "begin_sample": begin, "end_sample_exclusive": end,
                    "control_offset_s": pair["control_offset_s"], "pose_matching_distance": pair["pose_distance"],
                    "right_wrist_median_px_s": pose[0][lead_index, 0, 0],
                    "left_wrist_median_px_s": pose[0][lead_index, 0, 1],
                    "right_wrist_p90_px_s": pose[0][lead_index, 1, 0],
                    "left_wrist_p90_px_s": pose[0][lead_index, 1, 1],
                    "right_excursion_pre_onset_px": pose[2][0],
                    "left_excursion_pre_onset_px": pose[2][1],
                    "valid_grid_channels": int(session.arrays["valid"][idx, label, lead_index].sum()),
                    "median_grid_ptp_uv": float(np.median(session.arrays["amplitude"][idx, label, lead_index])),
                })
                if models is not None:
                    for scenario, config in models.items():
                        if config["lead"] != lead_index:
                            continue
                        if frozen_scores is None:
                            rows[-1]["fold"] = fold_ids[idx]
                            rows[-1][f"{scenario}_used_final_fit"] = idx in config["development_fit"]
                            rows[-1][f"{scenario}_score"] = config["development_oof"][idx, label]
                        else:
                            rows[-1][f"{scenario}_score"] = frozen_scores[scenario][idx, label]
    pd.DataFrame(rows).to_csv(out / f"{name}_windows.csv", index=False)


def source_hashes():
    return {filename: sha256((HERE / filename).read_bytes()).hexdigest() for filename in SOURCE_FILES}


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def screen_counts(session):
    return dict(Counter(row["status"] for row in session.audit))


def model_info(session, models):
    info = {}
    for name, fit in models.items():
        info[name] = {
            "lead_ms": LEADS_MS[fit["lead"]],
            "bands": [list(BANDS)[idx] for idx in fit["bands"]],
            "c": fit["c"],
            "threshold": fit["threshold"],
            "mean_fold_auroc_by_c": dict(zip(map(str, C_VALUES), fit["mean_fold_auroc_by_c"])),
            "nonempty_folds": fit["nonempty_folds"],
            "final_channel_ids": np.asarray(session.metadata["grid_ids"])[fit["channels"]].tolist(),
            "final_fit_pairs": len(fit["development_fit"]),
        }
    return info


def develop(path, out):
    if (out / "results.json").exists():
        raise ValueError("Use a fresh output directory for a new development/evaluation run.")
    with Recording(path) as recording:
        if recording.side != "r_wrist":
            raise ValueError("Expected the sub-01 right-wrist recordings.")
        session = get_session(recording)
        models, fold_ids = train_scenarios(session)
        eligible = np.flatnonzero(session.eligible(models[PRIMARY]["channels"], False))
        checks = [
            check_future_invariance(
                recording, anchor, 300, models[PRIMARY]["model"], models[PRIMARY]["channels"]
            )
            for idx in eligible[:3]
            for anchor in (session.pairs[idx]["anchor_s"], session.pairs[idx]["control_s"])
        ]
        save_sample_audit(session, out, "development", fold_ids, models)
        dummy = np.where(np.isfinite(models[PRIMARY]["development_oof"]), 0.5, np.nan)
        development = {
            name: metrics(fit["development_oof"], session.blocks, fit["threshold"])
            for name, fit in models.items()
        }
        development["constant"] = metrics(dummy, session.blocks, 1.0)
        freeze = {
            "dandi_cited_release": DANDI_RELEASE,
            "local_release_identity": "NWB identifiers and file sizes recorded; no DANDI checksum match verified.",
            "development_recording": session.metadata,
            "development_screen": screen_counts(session),
            "development": development,
            "models": model_info(session, models),
            "future_invariance_development": checks,
            "source_sha256": source_hashes(),
            "software": {"python": platform.python_version(), **{
                name: version(name) for name in ("numpy", "scipy", "h5py", "pandas", "scikit-learn", "matplotlib", "joblib")
            }},
        }
        write_json(out / "development_freeze.json", freeze)
        joblib.dump({
            "models": models, "coords": recording.coords, "source_sha256": freeze["source_sha256"]
        }, out / "frozen_models.joblib")


def evaluate(path, out):
    if (out / "results.json").exists():
        raise ValueError("Evaluation already exists in this directory.")
    freeze = json.loads((out / "development_freeze.json").read_text())
    frozen = joblib.load(out / "frozen_models.joblib")
    if not (freeze["source_sha256"] == frozen["source_sha256"] == source_hashes()):
        raise ValueError("Analysis code differs from the development freeze.")
    models = frozen["models"]
    with Recording(path) as recording:
        if recording.side != "r_wrist" or recording.metadata()["nwb_identifier"] == freeze["development_recording"]["nwb_identifier"]:
            raise ValueError("Expected a different recording of the sub-01 right wrist.")
        np.testing.assert_array_equal(recording.ids, freeze["development_recording"]["grid_ids"])
        np.testing.assert_allclose(recording.coords, frozen["coords"], rtol=0, atol=0)
        session = get_session(recording)
        score_sets = {}
        results = {}
        for name, fit in models.items():
            eligible = np.flatnonzero(session.eligible(fit["channels"], fit["common"]))
            scores = np.full((len(session.pairs), 2), np.nan)
            if len(eligible):
                test_x = session.design(eligible, fit["channels"], fit["lead"], fit["bands"])
                scores[eligible] = fit["model"].predict_proba(test_x)[:, 1].reshape(-1, 2)
            score_sets[name] = scores
            results[name] = metrics(scores, session.blocks, fit["threshold"])
        dummy = np.where(np.isfinite(score_sets[PRIMARY]), 0.5, np.nan)
        results["constant"] = metrics(dummy, session.blocks, 1.0)
        save_sample_audit(session, out, "cross_day", models=models, frozen_scores=score_sets)
        eligible = np.flatnonzero(np.isfinite(score_sets[PRIMARY]).all(axis=1))
        checks = [
            check_future_invariance(recording, anchor, lead, models[PRIMARY]["model"], models[PRIMARY]["channels"])
            for idx in eligible[:3]
            for anchor in (session.pairs[idx]["anchor_s"], session.pairs[idx]["control_s"])
            for lead in LEADS_MS
        ]
        write_json(out / "results.json", {
            **freeze,
            "cross_day_recording": session.metadata,
            "cross_day_screen": screen_counts(session),
            "cross_day": results,
            "future_invariance_cross_day": checks,
        })
        print(f"Cross-day primary: {results[PRIMARY]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "develop", "evaluate"))
    parser.add_argument("--data", type=Path, default=ROOT / "AJILE12-pure-data")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    development = args.data / "sub-01_ses-3_behavior+ecephys.nwb"
    if args.phase == "pilot":
        with Recording(development) as recording:
            session = get_session(recording, limit=12)
            channels = session.channel_mask(np.arange(len(session.pairs)))
            print(f"Pilot extracted {session.arrays['features'].shape}. "
                  f"Primary QC retained {session.eligible(channels, False).sum()} pairs.")
    elif args.phase == "develop":
        develop(development, args.out)
    else:
        evaluate(args.data / "sub-01_ses-4_behavior+ecephys.nwb", args.out)


if __name__ == "__main__":
    main()
