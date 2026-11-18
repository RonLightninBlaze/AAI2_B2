"""Reconstruct model probabilities and MSP from canonical TD/ASD logits.

Frozen contract: columns logit_td, logit_asd store *raw* logits in [TD, ASD]
order. Labels are 0=TD and 1=ASD. This module never fits a temperature
or chooses a confidence threshold.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.schema import read_and_validate_predictions, validate_predictions


def softmax_two_logits(logits: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """Return numerically stable [p_td, p_asd] for an (N, 2) logit array.

    ``temperature`` is supplied externally; this module NEVER estimates it.
    For Task 3 Stage 2, the standard value is T=1. The separate calibration
    module will later fit T using the calibration split only.
    """
    try:
        z = np.asarray(logits, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Logits must form a numeric array of shape (N, 2).") from exc
    if z.ndim != 2 or z.shape[1] != 2 or z.shape[0] == 0:
        raise ValueError(f"Expected a nonempty array of shape (N, 2); got {z.shape}.")
    if not np.isfinite(z).all():
        raise ValueError("Logits must all be finite.")

    try:
        t = float(temperature)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Temperature must be a finite positive scalar.") from exc
    if not np.isfinite(t) or t <= 0:
        raise ValueError("Temperature must be a finite positive scalar.")

    # Subtract the maximum row-wise before exponentiation: exp(1000) is
    # numerically unsafe, whereas exp(1000 - 1001) is well-behaved.
    with np.errstate(over="ignore", under="ignore"):
        scaled = z / t
        if not np.isfinite(scaled).all():
            raise ValueError("Logits / temperature overflowed; choose a numerically valid T.")
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def with_probabilities(predictions: pd.DataFrame, *, temperature: float = 1.0) -> pd.DataFrame:
    """Validate model rows and derive the authoritative probability columns.

    Returns a fresh DataFrame. Replaces any pre-existing derived columns to
    avoid accidentally trusting obsolete softmax/calibrated probabilities.

    New columns:
        p_td, p_asd: class probabilities
        y_pred: argmax class, tied logits select TD (index 0)
        msp: maximum softmax probability
        error_score, shift_score: 1 - msp (higher means more uncertain)
        correct: 1 for correct class, 0 for incorrect class
    """
    df = validate_predictions(predictions)
    logits = df[["logit_td", "logit_asd"]].to_numpy(dtype=np.float64)
    p = softmax_two_logits(logits, temperature=temperature)
    df["p_td"] = p[:, 0]
    df["p_asd"] = p[:, 1]
    df["y_pred"] = np.argmax(logits, axis=1).astype(np.int64)
    df["msp"] = np.max(p, axis=1)
    df["error_score"] = 1.0 - df["msp"]
    df["shift_score"] = 1.0 - df["msp"]
    df["correct"] = (df["y_pred"] == df["y_true"]).astype(np.int64)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview softmax/MSP computed from raw logits")
    parser.add_argument("csv_file", type=Path, help="Prediction CSV satisfying the frozen schema")
    parser.add_argument("--seed", type=int, default=None, help="Filter preview to one model seed")
    parser.add_argument("--split", type=str, default=None, help="Filter preview to one split")
    parser.add_argument("--limit", type=int, default=8, help="Rows to display")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    df = with_probabilities(read_and_validate_predictions(args.csv_file))
    if args.seed is not None:
        df = df.loc[df.seed == args.seed]
    if args.split is not None:
        df = df.loc[df.split == args.split]
    if df.empty:
        parser.error("No rows match the requested filter")
    cols = ["subject_id", "split", "y_true", "p_td", "p_asd", "y_pred", "msp", "error_score", "correct"]
    print(df.loc[:, cols].head(args.limit).to_string(index=False, float_format=lambda v: f"{v:.5f}"))


if __name__ == "__main__":
    main()
