"""Step 4: prediction-error detection tests and anti-leakage checks."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score, average_precision_score

from evaluation.detection import (
    error_detection_metrics,
    error_detection_report,
    error_detection_rows,
)
from evaluation.schema import PredictionSchemaError, read_and_validate_predictions

FIXTURE = "tests/fixtures/synthetic_predictions_v1.csv"


def _logits(classes, margins):
    """Binary logits chosen for exact predicted classes and MSP ordering."""
    return np.asarray([[float(m), 0.0] if c == 0 else [0.0, float(m)]
                       for c, m in zip(classes, margins)], dtype=float)


def test_perfect_error_direction_and_inverse():
    # First two correct/confident, last two wrong/uncertain.
    y = [0, 1, 1, 0]
    z = _logits([0, 1, 0, 1], [5, 4, 0.2, 0.4])
    got = error_detection_metrics(y, z)
    assert got["error_auroc"] == 1.0
    assert got["error_aupr"] == 1.0
    assert got["n_incorrect"] == 2
    assert got["n_correct"] == 2
    assert got["correct_msp_mean"] > got["incorrect_msp_mean"]

    from evaluation.probabilities import softmax_two_logits
    msp = softmax_two_logits(z).max(axis=1)
    error_labels = np.asarray([0, 0, 1, 1])
    assert roc_auc_score(error_labels, msp) == 0.0  # Wrong score direction


def test_high_confidence_wrong_case_is_not_silently_discarded():
    # Wrong predictions can be MORE confident than correct ones.
    y = [0, 1, 0, 1]
    z = _logits([1, 0, 0, 1], [5.0, 4.0, 0.3, 0.2])
    got = error_detection_metrics(y, z)
    assert got["error_auroc"] == 0.0
    assert got["correct_msp_mean"] < got["incorrect_msp_mean"]
    assert got["error_aupr"] < 1.0


def test_all_correct_is_undefined():
    m = error_detection_metrics([0, 1], [[5, 0], [0, 5]])
    assert m["n_incorrect"] == 0
    assert np.isnan(m["error_auroc"])
    assert np.isnan(m["error_aupr"])
    assert "no incorrect" in m["undefined_reason"]


def test_all_wrong_is_undefined():
    m = error_detection_metrics([0, 1], [[0, 5], [5, 0]])
    assert m["n_incorrect"] == 2
    assert np.isnan(m["error_auroc"])
    assert np.isnan(m["error_aupr"])
    assert "all predictions" in m["undefined_reason"]


def test_average_precision_matches_library():
    y = np.array([0, 1, 1, 0, 0, 1])
    z = _logits([0, 1, 0, 1, 0, 0], [5, 1, 0.5, 3, 2, 0.4])
    got = error_detection_metrics(y, z)
    from evaluation.probabilities import softmax_two_logits
    msp = softmax_two_logits(z).max(axis=1)
    error_label = (z.argmax(axis=1) != y).astype(int)
    assert got["error_aupr"] == pytest.approx(average_precision_score(error_label, 1 - msp))
    assert got["error_auroc"] == pytest.approx(roc_auc_score(error_label, 1 - msp))


def test_ties_follow_td_first_class_order():
    got = error_detection_metrics([0, 1], [[0, 0], [0, 0]])
    assert got["n_correct"] == 1
    assert got["n_incorrect"] == 1
    assert got["error_auroc"] == 0.5
    assert got["error_aupr"] == 0.5


@pytest.mark.parametrize("labels,logits", [
    ([], np.empty((0, 2))),
    ([0, 2], [[2, 0], [0, 2]]),
    ([0, 1], [[2, 0]]),
    ([0, 1], [[2, 0], [0, np.nan]]),
    ([0, 1], [[2, 0], [0, np.inf]]),
    ([[0, 1]], [[2, 0]]),
])
def test_invalid_input_rejected(labels, logits):
    with pytest.raises(ValueError):
        error_detection_metrics(labels, logits)


def test_fixture_report_separates_runs_and_splits():
    df = read_and_validate_predictions(FIXTURE)
    report = error_detection_report(df)
    assert len(report) == 4
    assert set(report["seed"]) == {3, 17}
    assert set(report["split"]) == {"id_test", "shift_test"}
    assert (report["n"] == 12).all()
    assert (report["n"] == report["n_correct"] + report["n_incorrect"]).all()
    assert (report["positive_label"] == "incorrect").all()
    assert (report["detection_score"] == "one_minus_msp").all()


def test_grouping_isolation_with_same_seed_distinct_checkpoints():
    df = read_and_validate_predictions(FIXTURE)
    # Two copies of seed=3 predictions attributed to different model checkpoints.
    df = df[df.seed == 3]
    other = df.copy()
    other["checkpoint_id"] = "different_checkpoint"
    other["logit_td"] = other["logit_td"] * -1
    other["logit_asd"] = other["logit_asd"] * -1
    combined = pd.concat([df, other], ignore_index=True)
    report = error_detection_report(combined, splits=["id_test"])
    assert len(report) == 2
    assert report["checkpoint_id"].nunique() == 2
    assert report["n"].tolist() == [12, 12]


def test_stale_probability_columns_are_recomputed():
    df = read_and_validate_predictions(FIXTURE)
    df["msp"] = 0.123
    df["correct"] = 42
    df["error_score"] = 999.0
    derived = error_detection_rows(df)
    assert not np.allclose(derived["msp"].to_numpy(), 0.123)
    assert set(derived["correct"].unique()) <= {0, 1}
    assert np.allclose(derived["error_score"], 1 - derived["msp"])
    assert (derived["error_label"] == 1 - derived["correct"]).all()


def test_invalid_splits_and_missing_split_are_rejected():
    df = read_and_validate_predictions(FIXTURE)
    with pytest.raises(ValueError, match="only"):
        error_detection_report(df, splits=["calibration"])
    with pytest.raises(ValueError, match="sequence"):
        error_detection_report(df, splits="id_test")
    with pytest.raises(ValueError, match="distinct"):
        error_detection_report(df, splits=["id_test", "id_test"])
    with pytest.raises(ValueError, match="Missing"):
        error_detection_report(df[df.split != "shift_test"])


def test_invalid_schema_is_caught_before_metrics():
    df = read_and_validate_predictions(FIXTURE).drop(columns=["logit_td"])
    with pytest.raises(PredictionSchemaError, match="logit_td"):
        error_detection_report(df)


def test_subject_cross_split_leakage_is_caught():
    df = read_and_validate_predictions(FIXTURE)
    first = df.iloc[0:1].copy()
    first["split"] = "id_test"
    # Cross-split inconsistency must raise before calculation.
    with pytest.raises(PredictionSchemaError, match="multiple splits|Duplicate participant"):
        error_detection_report(pd.concat([df, first], ignore_index=True))


def test_single_diagnosis_but_two_error_classes_is_defined():
    # Error detection is based on correctness, not the diagnostic class balance.
    m = error_detection_metrics([0, 0, 0, 0], _logits([0, 0, 1, 1], [4, 3, 0.2, 0.3]))
    assert m["error_auroc"] == 1.0
    assert m["error_aupr"] == 1.0
