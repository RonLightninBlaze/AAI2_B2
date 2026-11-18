"""Task 3, Step 10: frozen-protocol detection curves and confidence plots.

Positive/score conventions:
- Error detection: positive=incorrect, negative=correct, score=1-MSP.
- Shift detection: positive=shift_test, negative=id_test, score=1-MSP.
- The displayed confidence is RAW MSP (T=1), not 1-MSP.
- Diagnostic subgroup labels use y_true, never y_pred.

All data are validated BEFORE filtering. Models are isolated by (seed,
checkpoint_id). No thresholds, hyperparameters, or temperatures are fitted.
The CLI intentionally displays one model per output to prevent pseudo-replication
across seeds. It writes full ROC/PR points and metric metadata to CSV.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, roc_auc_score, roc_curve,
)

from evaluation.probabilities import with_probabilities
from evaluation.schema import read_and_validate_predictions

Analysis = Literal["error", "shift"]
TEST_SPLITS = ("id_test", "shift_test")
DIAGNOSIS_GROUPS = {"overall": None, "TD": 0, "ASD": 1}


def _validate_selection(analysis: str, split: str, diagnostic_group: str) -> None:
    if analysis not in ("error", "shift"):
        raise ValueError("analysis must be 'error' or 'shift'.")
    if split not in TEST_SPLITS:
        raise ValueError(f"split must be one of {TEST_SPLITS}.")
    if diagnostic_group not in DIAGNOSIS_GROUPS:
        raise ValueError(f"diagnostic_group must be one of {tuple(DIAGNOSIS_GROUPS)}.")
    if analysis == "error" and diagnostic_group != "overall":
        raise ValueError("diagnostic_group is supported only for shift detection.")


def _analysis_rows(run: pd.DataFrame, analysis: str, split: str,
                   diagnostic_group: str) -> pd.DataFrame:
    """Extract one model's detection observations without trusting stored scores."""
    if analysis == "error":
        rows = run.loc[run["split"] == split].copy()
        if rows.empty:
            raise ValueError(f"Missing {split!r} predictions in one model run.")
        rows["target"] = 1 - rows["correct"]
        rows["category"] = np.where(rows["target"] == 1, "incorrect", "correct")
    else:
        id_rows = run.loc[run["split"] == "id_test"]
        shift_rows = run.loc[run["split"] == "shift_test"]
        if id_rows.empty or shift_rows.empty:
            raise ValueError("Shift detection requires both id_test and shift_test per model run.")
        rows = run.loc[run["split"].isin(TEST_SPLITS)].copy()
        diagnostic_value = DIAGNOSIS_GROUPS[diagnostic_group]
        if diagnostic_value is not None:
            rows = rows.loc[rows["y_true"] == diagnostic_value].copy()
        rows["target"] = (rows["split"] == "shift_test").astype(np.int64)
        rows["category"] = rows["split"]
    rows["score"] = 1.0 - rows["msp"]
    return rows


def detection_curve_data(
    predictions: pd.DataFrame, *, analysis: Analysis = "error",
    split: str = "id_test", diagnostic_group: str = "overall",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-model ROC/PR points and a summary with AUROC/AP or NA+reason.

    `curves` columns: seed, checkpoint_id, analysis, cohort, curve, x, y.
      For ROC, x=FPR and y=TPR; for PR, x=recall and y=precision.
    `summary` columns include n_positive, n_negative, auroc,
      average_precision, score, positive_label, and undefined_reason.

    Undefined detection metrics produce no curve points (NOT a fabricated
    chance line) and a summary row with NaN/explicit reason.
    """
    _validate_selection(analysis, split, diagnostic_group)
    df = with_probabilities(predictions)  # validate all input before filtering
    summary_rows: list[dict] = []
    curves: list[pd.DataFrame] = []
    cohort = split if analysis == "error" else diagnostic_group
    pos_label = "incorrect" if analysis == "error" else "shift_test"
    neg_label = "correct" if analysis == "error" else "id_test"

    for (seed, checkpoint), run in df.groupby(["seed", "checkpoint_id"], sort=True):
        rows = _analysis_rows(run, analysis, split, diagnostic_group)
        labels = rows["target"].to_numpy(dtype=np.int64)
        scores = rows["score"].to_numpy(dtype=np.float64)
        positives = int(labels.sum())
        negatives = int(len(labels) - positives)
        reason = ""
        auroc = np.nan
        ap = np.nan
        if not positives or not negatives:
            if len(labels) == 0:
                reason = "ROC/PR undefined: no observations in this diagnosis subgroup"
            else:
                missing = pos_label if not positives else neg_label
                reason = f"ROC/PR undefined: no {missing} observations"
        else:
            auroc = float(roc_auc_score(labels, scores))
            ap = float(average_precision_score(labels, scores))
            fpr, tpr, _ = roc_curve(labels, scores)
            precision, recall, _ = precision_recall_curve(labels, scores)
            shared = {"seed": int(seed), "checkpoint_id": str(checkpoint),
                      "analysis": analysis, "cohort": cohort}
            curves.append(pd.DataFrame({**shared, "curve": "roc", "x": fpr, "y": tpr}))
            curves.append(pd.DataFrame({**shared, "curve": "pr", "x": recall, "y": precision}))
        summary_rows.append({
            "seed": int(seed), "checkpoint_id": str(checkpoint),
            "analysis": analysis, "cohort": cohort,
            "n": len(labels), "n_positive": positives, "n_negative": negatives,
            "positive_label": pos_label, "negative_label": neg_label,
            "score": "one_minus_msp", "auroc": auroc,
            "average_precision": ap, "positive_prevalence": float(positives/len(labels)) if len(labels) else np.nan,
            "undefined_reason": reason,
        })
    curve_columns = ["seed", "checkpoint_id", "analysis", "cohort", "curve", "x", "y"]
    all_curves = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(columns=curve_columns)
    return all_curves, pd.DataFrame.from_records(summary_rows)


def confidence_distribution_data(
    predictions: pd.DataFrame, *, analysis: Analysis = "error",
    split: str = "id_test", diagnostic_group: str = "overall",
) -> pd.DataFrame:
    """Return raw-MSP confidence values with correctly labeled comparison groups."""
    _validate_selection(analysis, split, diagnostic_group)
    df = with_probabilities(predictions)
    portions = []
    for (seed, checkpoint), run in df.groupby(["seed", "checkpoint_id"], sort=True):
        rows = _analysis_rows(run, analysis, split, diagnostic_group)
        part = rows.loc[:, ["seed", "checkpoint_id", "subject_id", "msp", "category"]].copy()
        part.insert(3, "cohort", split if analysis == "error" else diagnostic_group)
        part.insert(2, "analysis", analysis)
        portions.append(part)
    return pd.concat(portions, ignore_index=True)


def _one_model(data: pd.DataFrame) -> tuple[int, str]:
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Cannot plot an empty DataFrame.")
    runs = data[["seed", "checkpoint_id"]].drop_duplicates()
    if len(runs) != 1:
        raise ValueError("Plot one (seed, checkpoint_id) at a time; never pool predictions across model runs.")
    return int(runs.iloc[0]["seed"]), str(runs.iloc[0]["checkpoint_id"])


def plot_detection_curve(
    curves: pd.DataFrame, summary: pd.DataFrame, output_path: str | Path,
    *, kind: Literal["roc", "pr"],
) -> Path:
    """Save one model's ROC or PR plot, with positive label and score in title."""
    if kind not in ("roc", "pr"):
        raise ValueError("kind must be 'roc' or 'pr'.")
    seed, checkpoint = _one_model(summary)
    matched = curves.loc[curves["curve"] == kind]
    if matched.empty or bool(summary.iloc[0]["undefined_reason"]):
        raise ValueError("No defined detection curve to plot: " + str(summary.iloc[0]["undefined_reason"]))
    if len(summary) != 1:
        raise ValueError("Provide exactly one detection summary row.")
    if not (matched["seed"].eq(seed) & matched["checkpoint_id"].eq(checkpoint)).all():
        raise ValueError("Detection curves and summary must identify the same model run.")
    meta = summary.iloc[0]
    analysis = str(meta["analysis"])
    positive = str(meta["positive_label"])
    cohort = str(meta["cohort"])
    title_analysis = "Prediction-error detection" if analysis == "error" else "Shift/OOD detection"
    fig = Figure(figsize=(7.5, 5.4), constrained_layout=True)
    ax = fig.subplots()
    ax.plot(matched["x"], matched["y"], linewidth=2, marker=".", markersize=3)
    if kind == "roc":
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.7, label="Chance reference")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        metric_text = f"AUROC = {meta['auroc']:.3f}"
    else:
        ax.axhline(float(meta["positive_prevalence"]), linestyle="--", color="gray", alpha=0.7,
                   label=f"Prevalence reference ({meta['positive_prevalence']:.3f})")
        ax.set_xlabel("Recall of positive class")
        ax.set_ylabel("Precision of positive class")
        metric_text = f"Average precision (AUPR) = {meta['average_precision']:.3f}"
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.2)
    ax.set_title(f"{title_analysis} | {kind.upper()}\n{cohort} | positive={positive} | score=1-MSP")
    ax.text(0.03, 0.04, f"{metric_text}\nseed={seed}, checkpoint={checkpoint}",
            transform=ax.transAxes, fontsize=8, va="bottom",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
    ax.legend(fontsize=8, loc="best")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    return path


def plot_confidence_distribution(data: pd.DataFrame, output_path: str | Path) -> Path:
    """Save one model's raw MSP histograms (within-group relative frequencies)."""
    seed, checkpoint = _one_model(data)
    if not {"analysis", "cohort", "category", "msp"}.issubset(data.columns):
        raise ValueError("Confidence data is missing required columns.")
    if data["analysis"].nunique() != 1 or data["cohort"].nunique() != 1:
        raise ValueError("Plot only one analysis and cohort per figure.")
    if not np.isfinite(data["msp"]).all() or not data["msp"].between(0.5, 1.0).all():
        raise ValueError("Confidence must be finite raw MSP in [0.5, 1].")
    fig = Figure(figsize=(7.5, 5.1), constrained_layout=True)
    ax = fig.subplots()
    categories = ("correct", "incorrect") if data.iloc[0]["analysis"] == "error" else ("id_test", "shift_test")
    for category in categories:
        values = data.loc[data["category"] == category, "msp"].to_numpy(dtype=float)
        if values.size:
            ax.hist(values, bins=np.linspace(0.5, 1, 11),
                    weights=np.full(values.size, 1.0/values.size),
                    alpha=0.55, label=f"{category} (n={len(values)})", edgecolor="white")
    ax.set_xlim(0.5, 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Raw confidence (MSP, T=1)")
    ax.set_ylabel("Fraction of participants within each group")
    ax.set_title(f"MSP confidence distribution | {data.iloc[0]['analysis']} | {data.iloc[0]['cohort']}\n"
                 f"seed={seed}, checkpoint={checkpoint}")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=9)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    return path


def _select_run(df: pd.DataFrame, seed: int | None, checkpoint: str | None) -> pd.DataFrame:
    """Select a model after validating the whole prediction file."""
    runs = df[["seed", "checkpoint_id"]].drop_duplicates()
    if seed is None:
        if len(runs) != 1:
            raise ValueError("Multiple models present: specify --seed (and --checkpoint if needed).")
        seed = int(runs.iloc[0]["seed"])
    selected = df.loc[df["seed"] == seed]
    if selected.empty:
        raise ValueError(f"No predictions for seed={seed}.")
    checkpoints = selected["checkpoint_id"].unique()
    if checkpoint is None:
        if len(checkpoints) != 1:
            raise ValueError(f"Seed {seed} has multiple checkpoints: specify --checkpoint.")
        checkpoint = str(checkpoints[0])
    selected = selected.loc[selected["checkpoint_id"] == checkpoint].copy()
    if selected.empty:
        raise ValueError(f"No predictions for seed={seed}, checkpoint={checkpoint!r}.")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 10: frozen-protocol ROC/PR and MSP confidence plots")
    parser.add_argument("csv_file", type=Path, help="Canonical participant prediction CSV")
    parser.add_argument("--seed", type=int, help="Model seed (mandatory if CSV includes multiple runs)")
    parser.add_argument("--checkpoint", help="Checkpoint ID, if a seed has multiple")
    parser.add_argument("--analysis", choices=("error", "shift", "both"), default="both")
    parser.add_argument("--split", choices=TEST_SPLITS, default="id_test", help="Error detection split")
    parser.add_argument("--group", choices=tuple(DIAGNOSIS_GROUPS), default="overall", help="Shift diagnosis subgroup")
    parser.add_argument("--out-dir", type=Path, default=Path("results/step10"))
    args = parser.parse_args()
    df = read_and_validate_predictions(args.csv_file)
    try:
        selected = _select_run(df, args.seed, args.checkpoint)
        seed, checkpoint = _one_model(selected)
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", checkpoint).strip("_")[:60] or "checkpoint"
        analyses = ("error", "shift") if args.analysis == "both" else (args.analysis,)
        for analysis in analyses:
            cohort = args.split if analysis == "error" else args.group
            prefix = f"{analysis}_{cohort}_seed{seed}_{safe}"
            curve_data, summary = detection_curve_data(selected, analysis=analysis,
                        split=args.split, diagnostic_group=args.group if analysis == "shift" else "overall")
            confidence = confidence_distribution_data(selected, analysis=analysis,
                        split=args.split, diagnostic_group=args.group if analysis == "shift" else "overall")
            args.out_dir.mkdir(parents=True, exist_ok=True)
            summary.to_csv(args.out_dir / f"{prefix}_summary.csv", index=False, na_rep="NA")
            curve_data.to_csv(args.out_dir / f"{prefix}_curves.csv", index=False)
            confidence.to_csv(args.out_dir / f"{prefix}_confidence.csv", index=False)
            print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
            for kind in ("roc", "pr"):
                if curve_data.empty:
                    print(f"SKIP {analysis} {cohort} {kind}: {summary.iloc[0]['undefined_reason']}")
                else:
                    dest = plot_detection_curve(curve_data, summary,
                                     args.out_dir / f"{prefix}_{kind}.png", kind=kind)
                    print(f"Wrote {dest}")
            if confidence.empty:
                print(f"SKIP {analysis} {cohort} confidence histogram: no observations")
            else:
                dest = plot_confidence_distribution(confidence,
                                      args.out_dir / f"{prefix}_confidence.png")
                print(f"Wrote {dest}")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
