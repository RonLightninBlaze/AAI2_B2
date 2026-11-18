"""Step 1 tests: contract validation, rejection, and cross-seed isolation."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.schema import (
    PredictionSchemaError,
    read_and_validate_predictions,
    validate_predictions,
)

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_predictions_v1.csv"


@pytest.fixture
def valid():
    return read_and_validate_predictions(FIXTURE)


def test_fixture_is_valid_and_repeated_subjects_across_seeds_are_allowed(valid):
    assert len(valid) == 72
    assert valid.subject_id.nunique() == 36
    assert valid[["seed", "checkpoint_id"]].drop_duplicates().shape[0] == 2
    assert set(valid.split) == {"calibration", "id_test", "shift_test"}
    assert set(valid.y_true) == {0, 1}


def test_missing_column_fails(valid):
    with pytest.raises(PredictionSchemaError, match="Missing required columns"):
        validate_predictions(valid.drop(columns="logit_td"))


def test_bad_split_fails(valid):
    df = valid.copy()
    df.loc[df.index[0], "split"] = "test"
    with pytest.raises(PredictionSchemaError, match="Unknown split"):
        validate_predictions(df)


def test_bad_label_fails(valid):
    df = valid.copy()
    df.loc[df.index[0], "y_true"] = 2
    with pytest.raises(PredictionSchemaError, match="Invalid y_true"):
        validate_predictions(df)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, "not_a_logit"])
def test_nonfinite_or_non_numeric_logit_fails(valid, value):
    df = valid.copy()
    df["logit_asd"] = df["logit_asd"].astype(object)
    df.loc[df.index[0], "logit_asd"] = value
    with pytest.raises(PredictionSchemaError, match="Non-finite|Non-numeric"):
        validate_predictions(df)


def test_duplicate_subject_in_one_run_fails(valid):
    df = pd.concat([valid, valid.iloc[[0]]], ignore_index=True)
    with pytest.raises(PredictionSchemaError, match="Duplicate participant"):
        validate_predictions(df)


def test_subject_crossing_splits_even_across_seeds_fails(valid):
    df = valid.copy()
    rows = df.index[df.subject_id == "ID_000"]
    df.loc[rows[0], "split"] = "shift_test"
    with pytest.raises(PredictionSchemaError, match="multiple splits"):
        validate_predictions(df)


def test_diagnosis_must_be_consistent_across_seeds(valid):
    df = valid.copy()
    rows = df.index[df.subject_id == "ID_001"]
    df.loc[rows[0], "y_true"] = 1 - df.loc[rows[0], "y_true"]
    with pytest.raises(PredictionSchemaError, match="inconsistent diagnostic labels"):
        validate_predictions(df)


def test_noninteger_seed_fails(valid):
    df = valid.copy()
    df["seed"] = df["seed"].astype(float)
    df.loc[df.index[0], "seed"] = 1.5
    with pytest.raises(PredictionSchemaError, match="integer"):
        validate_predictions(df)


def test_empty_file_fails(valid):
    with pytest.raises(PredictionSchemaError, match="no rows"):
        validate_predictions(valid.iloc[0:0])
