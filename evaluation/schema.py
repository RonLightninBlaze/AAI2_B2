"""Prediction contract checks for AAI B2 Task 3.

The semantic model-output contract is logits ordered [TD, ASD].  Column
names assert this order, but no CSV-only validator can prove a model did
not accidentally exchange the two logits upstream.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = (
    "subject_id", "split", "y_true", "logit_td", "logit_asd",
    "seed", "checkpoint_id",
)
ALLOWED_SPLITS = frozenset({
    "train", "validation", "calibration", "id_test", "shift_test"
})


class PredictionSchemaError(ValueError):
    """The prediction file violates the frozen project interface."""


def validate_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate predictions; return a cleaned copy with typed fields.

    Each participant has one immutable split and diagnosis across seeds.
    Repeated participants *across different model runs* are expected.
    A model run is identified by the pair (seed, checkpoint_id).
    """
    if not isinstance(frame, pd.DataFrame):
        raise PredictionSchemaError("Expected a pandas DataFrame.")
    if not frame.columns.is_unique:
        raise PredictionSchemaError("Duplicate CSV/DataFrame column names.")
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise PredictionSchemaError(f"Missing required columns: {missing}")
    if frame.empty:
        raise PredictionSchemaError("Prediction file contains no rows.")

    df = frame.copy()
    for column in ("subject_id", "split", "checkpoint_id"):
        if df[column].isna().any():
            raise PredictionSchemaError(f"Missing values in {column}.")
        df[column] = df[column].astype("string").str.strip()
        if df[column].eq("").any():
            raise PredictionSchemaError(f"Empty values in {column}.")

    invalid_splits = sorted(set(df["split"].unique()) - ALLOWED_SPLITS)
    if invalid_splits:
        raise PredictionSchemaError(f"Unknown split(s): {invalid_splits}")

    if df["y_true"].isna().any():
        raise PredictionSchemaError("Missing y_true; expected 0=TD or 1=ASD.")
    try:
        labels = pd.to_numeric(df["y_true"], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PredictionSchemaError("Non-numeric y_true; expected 0 or 1.") from exc
    if not np.isfinite(labels).all() or not np.isin(labels, (0, 1)).all():
        raise PredictionSchemaError("Invalid y_true; allowed values are 0=TD, 1=ASD.")
    df["y_true"] = labels.astype(np.int64)

    for column in ("logit_td", "logit_asd"):
        try:
            values = pd.to_numeric(df[column], errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise PredictionSchemaError(f"Non-numeric values in {column}.") from exc
        if not np.isfinite(values).all():
            raise PredictionSchemaError(f"Non-finite values in {column}.")
        df[column] = values

    try:
        seeds = pd.to_numeric(df["seed"], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PredictionSchemaError("Seed must be an integer per row.") from exc
    if not np.isfinite(seeds).all() or not np.all(seeds == np.floor(seeds)):
        raise PredictionSchemaError("Seed must be a finite integer per row.")
    if np.any(np.abs(seeds) > 2**53):
        raise PredictionSchemaError("Seed integer is outside safely representable range.")
    df["seed"] = seeds.astype(np.int64)

    # Do NOT include 'split' in this duplicate key: that would hide leakage.
    duplicate = df.duplicated(["seed", "checkpoint_id", "subject_id"], keep=False)
    if duplicate.any():
        example = df.loc[duplicate, ["seed", "checkpoint_id", "subject_id"]].iloc[0].to_dict()
        raise PredictionSchemaError(f"Duplicate participant within one model run: {example}")

    splits_per_subject = df.groupby("subject_id")["split"].nunique()
    crossing = splits_per_subject[splits_per_subject > 1]
    if not crossing.empty:
        raise PredictionSchemaError(
            f"Participant assigned to multiple splits: {crossing.index[0]!r}"
        )

    labels_per_subject = df.groupby("subject_id")["y_true"].nunique()
    inconsistent = labels_per_subject[labels_per_subject > 1]
    if not inconsistent.empty:
        raise PredictionSchemaError(
            f"Participant has inconsistent diagnostic labels: {inconsistent.index[0]!r}"
        )
    return df


def read_and_validate_predictions(path: str | Path) -> pd.DataFrame:
    """Read a CSV without losing subject-ID leading zeros; validate it."""
    df = pd.read_csv(
        path,
        dtype={"subject_id": "string", "split": "string", "checkpoint_id": "string"},
    )
    return validate_predictions(df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate AAI B2 prediction CSV schema")
    parser.add_argument("csv_file", type=Path)
    args = parser.parse_args()
    validated = read_and_validate_predictions(args.csv_file)
    run_count = validated[["seed", "checkpoint_id"]].drop_duplicates().shape[0]
    print(f"PASS: {len(validated)} rows, {validated['subject_id'].nunique()} subjects, {run_count} model runs")
    print("Splits:", validated.groupby("split")["subject_id"].nunique().to_dict())


if __name__ == "__main__":
    main()
