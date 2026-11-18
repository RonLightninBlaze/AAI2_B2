"""Task 3 Steps 4-5: error and distribution-shift detection using 1 - MSP.

Frozen AAI B2 protocol:
  * Diagnostic classes: 0=TD, 1=ASD (argmax of logits predicts class).
  * Detection-positive: incorrect prediction (1); negative: correct (0).
  * Detection score: 1 - maximum softmax probability (MSP).
  * Primary split: id_test; secondary diagnostic: shift_test.
  * One report row per (seed, checkpoint_id, split). Never pool runs.
  * Undefined AUROC/AP (no errors or all errors): NaN plus a reason.

Step 5 additionally compares id_test (negative) vs shift_test (positive),
within each fixed seed/checkpoint. It also reports TD/ASD subgroup detection.
This module never fits a temperature or chooses a detection threshold.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluation.probabilities import softmax_two_logits, with_probabilities
from evaluation.schema import read_and_validate_predictions, validate_predictions

ERROR_DETECTION_SPLITS = ("id_test", "shift_test")
SHIFT_DETECTION_GROUPS = (("overall", None), ("TD", 0), ("ASD", 1))


def error_detection_metrics(y_true: Sequence[int] | np.ndarray,
                            logits: Sequence[Sequence[float]] | np.ndarray) -> dict:
    """Evaluate error detection for ONE trained model on ONE split.

    Returns sample/error counts, error-detection AUROC and average precision
    (AUPR), and correct/incorrect MSP summaries. Uses the canonical
    positive=incorrect and score=1-MSP conventions.

    If all predictions are correct, or all incorrect, BOTH ranking metrics
    are mathematically undefined. They are returned as NaN with an explicit
    `undefined_reason` rather than a fabricated score.
    """
    try:
        y = np.asarray(y_true, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("y_true must contain binary labels 0=TD, 1=ASD.") from exc
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y_true must be a nonempty 1D array.")
    if not np.isfinite(y).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must contain only 0=TD or 1=ASD.")

    try:
        z = np.asarray(logits, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("logits must be numeric with shape (N, 2).") from exc
    if z.shape != (len(y), 2):
        raise ValueError(f"Expected logits with shape ({len(y)}, 2); got {z.shape}.")

    probabilities = softmax_two_logits(z)  # validates finite values
    msp = np.max(probabilities, axis=1)
    y_pred = np.argmax(z, axis=1)  # tied logits -> TD, as in Step 2
    is_error = (y_pred != y).astype(np.int64)
    scores = 1.0 - msp
    n = len(y)
    n_errors = int(is_error.sum())
    n_correct = n - n_errors

    if n_correct and n_errors:
        auroc = float(roc_auc_score(is_error, scores))
        aupr = float(average_precision_score(is_error, scores))
        reason = ""
    else:
        auroc = np.nan
        aupr = np.nan
        reason = ("error AUROC/AUPR undefined: no incorrect predictions"
                  if not n_errors else
                  "error AUROC/AUPR undefined: all predictions are incorrect")

    return {
        "n": int(n),
        "n_correct": n_correct,
        "n_incorrect": n_errors,
        "error_rate": float(n_errors / n),
        "error_auroc": auroc,
        "error_aupr": aupr,
        "correct_msp_mean": float(msp[is_error == 0].mean()) if n_correct else np.nan,
        "correct_msp_median": float(np.median(msp[is_error == 0])) if n_correct else np.nan,
        "incorrect_msp_mean": float(msp[is_error == 1].mean()) if n_errors else np.nan,
        "incorrect_msp_median": float(np.median(msp[is_error == 1])) if n_errors else np.nan,
        "positive_label": "incorrect",
        "detection_score": "one_minus_msp",
        "undefined_reason": reason,
    }


def error_detection_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return independently recomputed per-participant confidence/error columns.

    Input is the canonical prediction DataFrame. Never trust existing
    probability, correctness, or confidence columns in the input.
    These participant rows support Step 4 confidence-distribution plots,
    and later error ROC/PR plots. No test-based threshold is selected.
    """
    df = with_probabilities(predictions)  # revalidates the entire data frame
    df["error_label"] = 1 - df["correct"]
    columns = ["subject_id", "split", "seed", "checkpoint_id", "y_true",
               "y_pred", "correct", "error_label", "p_asd", "msp", "error_score"]
    return df.loc[:, columns].copy()


def error_detection_report(predictions: pd.DataFrame, *,
                           splits: Sequence[str] = ERROR_DETECTION_SPLITS) -> pd.DataFrame:
    """One report row per (seed, checkpoint_id, requested test split).

    Both splits are reported by default; id_test is the primary result,
    shift_test is a *separate* secondary error-detection diagnostic.
    It is never treated as the positive class here (that's Step 5).
    """
    if isinstance(splits, str):
        raise ValueError("splits must be a sequence, e.g. ['id_test'].")
    requested = tuple(splits)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("Provide one or two distinct test split names.")
    unknown = set(requested) - set(ERROR_DETECTION_SPLITS)
    if unknown:
        raise ValueError(f"Error detection supports only {ERROR_DETECTION_SPLITS}; got {sorted(unknown)}.")

    df = validate_predictions(predictions)
    output = []
    for (seed, checkpoint_id), run in df.groupby(["seed", "checkpoint_id"], sort=True):
        for split in requested:
            group = run.loc[run["split"] == split]
            if group.empty:
                raise ValueError(f"Missing {split!r} predictions for seed={seed}, checkpoint_id={checkpoint_id!r}.")
            metrics = error_detection_metrics(
                group["y_true"].to_numpy(),
                group[["logit_td", "logit_asd"]].to_numpy(dtype=np.float64),
            )
            output.append({"seed": int(seed), "checkpoint_id": str(checkpoint_id),
                           "split": split, **metrics})
    return pd.DataFrame.from_records(output)



def _shift_logits(name: str, logits: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Validate two-column [TD, ASD] logits, including a possible empty subgroup."""
    try:
        z = np.asarray(logits, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} logits must be a numeric (N, 2) array.") from exc
    if z.ndim != 2 or z.shape[1] != 2:
        raise ValueError(f"{name} logits must have shape (N, 2); got {z.shape}.")
    if not np.isfinite(z).all():
        raise ValueError(f"{name} logits must be finite.")
    return z


def shift_detection_metrics(
    id_logits: Sequence[Sequence[float]] | np.ndarray,
    shift_logits: Sequence[Sequence[float]] | np.ndarray,
) -> dict:
    """Compare ID vs shifted participants for ONE model and ONE diagnostic subgroup.

    Treat id_test as negative (0), shift_test as positive (1), score=1-MSP.
    Return AUROC and average precision (AUPR/AP), plus sample counts and
    confidence summaries. An absent ID or shifted subgroup gives NaN for both
    ranking metrics and an explicit reason; it is NOT silently ignored.

    Inputs are *raw* two-class logits; any stored probability/MSP values are
    ignored. This function does not select a threshold or fit calibration.
    """
    id_z = _shift_logits("id_test", id_logits)
    shift_z = _shift_logits("shift_test", shift_logits)
    n_id, n_shift = len(id_z), len(shift_z)
    id_msp = softmax_two_logits(id_z).max(axis=1) if n_id else np.empty(0)
    shift_msp = softmax_two_logits(shift_z).max(axis=1) if n_shift else np.empty(0)

    if n_id and n_shift:
        y_shift = np.concatenate((np.zeros(n_id, dtype=int),
                                  np.ones(n_shift, dtype=int)))
        uncertainty = 1.0 - np.concatenate((id_msp, shift_msp))
        auroc = float(roc_auc_score(y_shift, uncertainty))
        aupr = float(average_precision_score(y_shift, uncertainty))
        reason = ""
    else:
        auroc, aupr = np.nan, np.nan
        missing = []
        if n_id == 0:
            missing.append("no id_test participants")
        if n_shift == 0:
            missing.append("no shift_test participants")
        reason = "shift AUROC/AUPR undefined: " + "; ".join(missing)

    return {
        "n_id": int(n_id),
        "n_shift": int(n_shift),
        "n_total": int(n_id + n_shift),
        "shift_prevalence": float(n_shift / (n_id + n_shift)) if n_id + n_shift else np.nan,
        "shift_auroc": auroc,
        "shift_aupr": aupr,
        "id_msp_mean": float(id_msp.mean()) if n_id else np.nan,
        "id_msp_median": float(np.median(id_msp)) if n_id else np.nan,
        "shift_msp_mean": float(shift_msp.mean()) if n_shift else np.nan,
        "shift_msp_median": float(np.median(shift_msp)) if n_shift else np.nan,
        "positive_label": "shift_test",
        "negative_label": "id_test",
        "detection_score": "one_minus_msp",
        "undefined_reason": reason,
    }


def shift_detection_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    """Recompute participant-level MSP and assign shift labels for plotting.

    Includes only id_test and shift_test. The existing subject/seed/split
    contract is checked before filtering, so leakage cannot be concealed.
    """
    df = with_probabilities(predictions)
    df = df.loc[df["split"].isin(ERROR_DETECTION_SPLITS)].copy()
    df["shift_label"] = (df["split"] == "shift_test").astype(np.int64)
    columns = ["subject_id", "split", "seed", "checkpoint_id", "y_true",
               "y_pred", "correct", "p_asd", "msp", "shift_score", "shift_label"]
    return df.loc[:, columns].copy()


def shift_detection_report(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return OOD/shift metrics by run, overall and separately for TD/ASD.

    Each (seed, checkpoint_id) MUST contain id_test and shift_test. Within a
    diagnosis, an absent ID or shifted group yields NaN + reason, without
    fabricating a metric. Never mix seeds/checkpoints or tune on test data.
    """
    df = validate_predictions(predictions)
    results = []
    columns = ["logit_td", "logit_asd"]
    for (seed, checkpoint_id), run in df.groupby(["seed", "checkpoint_id"], sort=True):
        id_rows = run.loc[run["split"] == "id_test"]
        shift_rows = run.loc[run["split"] == "shift_test"]
        if id_rows.empty or shift_rows.empty:
            absent = "id_test" if id_rows.empty else "shift_test"
            raise ValueError(f"Missing {absent!r} predictions for seed={seed}, "
                             f"checkpoint_id={checkpoint_id!r}.")

        for group_name, class_label in SHIFT_DETECTION_GROUPS:
            if class_label is None:
                selected_id, selected_shift = id_rows, shift_rows
            else:
                selected_id = id_rows.loc[id_rows["y_true"] == class_label]
                selected_shift = shift_rows.loc[shift_rows["y_true"] == class_label]
            id_logits = selected_id[columns].to_numpy(dtype=np.float64)
            shift_logits = selected_shift[columns].to_numpy(dtype=np.float64)
            metrics = shift_detection_metrics(id_logits, shift_logits)
            results.append({"seed": int(seed), "checkpoint_id": str(checkpoint_id),
                            "diagnostic_group": group_name, **metrics})
    return pd.DataFrame.from_records(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 3 error/OOD detection: score=1-MSP")
    parser.add_argument("csv_file", type=Path, help="Canonical prediction CSV")
    parser.add_argument("--analysis", choices=("error", "shift"), default="error",
                        help="Choose error detection (default) or shift/OOD detection")
    parser.add_argument("--seed", type=int, help="Show one seed (full input validated first)")
    parser.add_argument("--split", choices=ERROR_DETECTION_SPLITS,
                        help="Error detection only: choose one test split")
    parser.add_argument("--output", type=Path, help="Optional path for per-seed CSV report")
    args = parser.parse_args()
    if args.analysis == "shift" and args.split is not None:
        parser.error("--split is only valid for --analysis error; shift detection requires BOTH test splits.")

    df = read_and_validate_predictions(args.csv_file)
    if args.seed is not None:
        df = df.loc[df.seed == args.seed].copy()
        if df.empty:
            parser.error(f"No rows for seed={args.seed}.")
    if args.analysis == "error":
        report = error_detection_report(df, splits=[args.split] if args.split else ERROR_DETECTION_SPLITS)
        print("Error detection: positive=incorrect; score=1-MSP; id_test primary, shift_test secondary")
        cols = ["seed", "checkpoint_id", "split", "n", "n_incorrect", "error_rate",
                "error_auroc", "error_aupr", "correct_msp_mean",
                "incorrect_msp_mean", "undefined_reason"]
    else:
        report = shift_detection_report(df)
        print("Shift/OOD detection: positive=shift_test; negative=id_test; score=1-MSP")
        print("Subgroups TD and ASD use y_true, not model predictions.")
        cols = ["seed", "checkpoint_id", "diagnostic_group", "n_id", "n_shift",
                "shift_auroc", "shift_aupr", "id_msp_mean", "shift_msp_mean",
                "undefined_reason"]
    print(report[cols].to_string(index=False, na_rep="NA", float_format=lambda x: f"{x:.4f}"))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(args.output, index=False, na_rep="NA")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
