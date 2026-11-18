"""Frozen AAI B2 diagnostic classification metrics (Task 3, Step 3).

Canonical class order is 0=TD, 1=ASD. Diagnostic ROC-AUC is computed
from p_asd, not from argmax labels or MSP. The default classification
threshold is argmax of the two raw logits, with a tie selecting TD.

All reported metrics are computed independently for each (seed,
checkpoint_id) and each requested split. No cross-seed or cross-split
pooling, temperature fitting, or threshold selection occurs here.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from evaluation.probabilities import softmax_two_logits
from evaluation.schema import read_and_validate_predictions, validate_predictions

CLASSIFICATION_SPLITS = ("id_test", "shift_test")


def metrics_from_logits(y_true: Sequence[int] | np.ndarray,
                        logits: Sequence[Sequence[float]] | np.ndarray) -> dict:
    """Compute frozen diagnostic metrics on ONE participant-level evaluation group.

    Args:
        y_true: One binary label per participant (0=TD, 1=ASD).
        logits: Finite array with shape (N, 2) in class order [TD, ASD].

    Returns:
        Dict with counts (tn/fp/fn/tp), metrics, confusion matrix
        [[TN, FP], [FN, TP]], and `undefined_reason` text.

        If either diagnostic class is absent, diagnostic ROC-AUC,
        balanced accuracy and macro F1 are NA (np.nan). Sensitivity or
        specificity also becomes NA if its denominator is zero. These
        NA values are explicit, never replaced with chance-level scores.

    Notes:
        NLL, calibration, error/OOD detection, and temperature fitting
        are intentionally outside this module.
    """
    try:
        truth = np.asarray(y_true, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("y_true must contain binary labels 0=TD, 1=ASD.") from exc
    if truth.ndim != 1 or truth.size == 0:
        raise ValueError("y_true must be a nonempty one-dimensional array.")
    if not np.isfinite(truth).all() or not np.isin(truth, [0, 1]).all():
        raise ValueError("y_true must contain only binary labels 0=TD, 1=ASD.")

    try:
        raw_logits = np.asarray(logits, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("logits must be a numeric array of shape (N, 2).") from exc
    if raw_logits.shape != (len(truth), 2):
        raise ValueError(f"logits must have shape ({len(truth)}, 2); got {raw_logits.shape}.")
    # Step 2 validates finite values and uses subtract-max softmax.
    p_asd = softmax_two_logits(raw_logits)[:, 1]
    # Do not substitute an adjustable or tuned threshold for argmax.
    predicted = np.argmax(raw_logits, axis=1)
    y = truth.astype(np.int64)

    # Confusion matrix rows=true labels, columns=predicted labels.
    cm = confusion_matrix(y, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    n_td = tn + fp
    n_asd = tp + fn
    n = int(len(y))

    sensitivity = tp / n_asd if n_asd else np.nan
    specificity = tn / n_td if n_td else np.nan
    both_classes = n_td > 0 and n_asd > 0
    balanced_accuracy = (sensitivity + specificity) / 2 if both_classes else np.nan
    macro_f1 = float(f1_score(y, predicted, labels=[0, 1], average="macro", zero_division=0)) if both_classes else np.nan
    roc_auc = float(roc_auc_score(y, p_asd)) if both_classes else np.nan

    undefined = []
    if n_asd == 0:
        undefined.append("sensitivity: no ASD-positive reference examples")
    if n_td == 0:
        undefined.append("specificity: no TD-negative reference examples")
    if not both_classes:
        undefined.append("balanced_accuracy, roc_auc, macro_f1: both true classes required")

    return {
        "n": n, "n_td": n_td, "n_asd": n_asd,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "balanced_accuracy": float(balanced_accuracy),
        "roc_auc": roc_auc,
        "macro_f1": macro_f1,
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "undefined_reason": "; ".join(undefined),
    }


def classification_report(predictions: pd.DataFrame, *,
                          splits: Sequence[str] = CLASSIFICATION_SPLITS) -> pd.DataFrame:
    """Report metrics separately for each model run and requested test split.

    Validates the ENTIRE supplied predictions frame before selecting any
    rows. Every model run must contain at least one prediction in every
    requested split, or an error is raised. Test splits are read-only.

    This is a per-run report: never pool participant predictions across
    independent training seeds to obtain a single ROC-AUC.
    """
    if isinstance(splits, str):
        raise ValueError("splits must be a sequence (e.g. ['id_test']), not a string.")
    requested = tuple(splits)
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("Provide one or two distinct test split names.")
    unknown = set(requested) - set(CLASSIFICATION_SPLITS)
    if unknown:
        raise ValueError(f"Classification report supports only {CLASSIFICATION_SPLITS}; got {sorted(unknown)}.")

    df = validate_predictions(predictions)
    rows = []
    # Isolation by BOTH seed and checkpoint; never combine separate models.
    for (seed, checkpoint_id), run in df.groupby(["seed", "checkpoint_id"], sort=True):
        for split in requested:
            group = run.loc[run["split"] == split]
            if group.empty:
                raise ValueError(f"Missing {split!r} predictions for seed={seed}, checkpoint_id={checkpoint_id!r}.")
            metrics = metrics_from_logits(
                group["y_true"].to_numpy(),
                group[["logit_td", "logit_asd"]].to_numpy(dtype=np.float64),
            )
            cm = metrics.pop("confusion_matrix")
            # Flatten the matrix as TN/FP/FN/TP columns; encode fixed order explicitly.
            rows.append({"seed": int(seed), "checkpoint_id": str(checkpoint_id),
                         "split": split, **metrics,
                         "confusion_matrix_td_asd": str(cm)})
    return pd.DataFrame.from_records(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-seed diagnostic classification metrics from raw two-class logits")
    parser.add_argument("csv_file", type=Path, help="Canonical prediction CSV")
    parser.add_argument("--seed", type=int, help="Show only this seed (after validating the full file)")
    parser.add_argument("--split", choices=CLASSIFICATION_SPLITS,
                        help="Report only id_test or shift_test (default: both)")
    parser.add_argument("--output", type=Path, help="Optional path to write the report CSV")
    args = parser.parse_args()

    df = read_and_validate_predictions(args.csv_file)
    if args.seed is not None:
        df = df.loc[df.seed == args.seed].copy()
        if df.empty:
            parser.error(f"No rows for seed={args.seed}.")

    splits = [args.split] if args.split else CLASSIFICATION_SPLITS
    summary = classification_report(df, splits=splits)
    columns = ["seed", "checkpoint_id", "split", "n", "n_td", "n_asd",
               "balanced_accuracy", "roc_auc", "macro_f1", "sensitivity", "specificity",
               "tn", "fp", "fn", "tp", "undefined_reason"]
    print(summary[columns].to_string(index=False, na_rep="NA",
                                     float_format=lambda x: f"{x:.4f}"))
    print("Confusion matrix convention: true [TD, ASD] rows; predicted [TD, ASD] columns.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.output, index=False, na_rep="NA")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
