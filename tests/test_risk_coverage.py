"""Task 3 Step 6: mathematical and integration tests for selective classification."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluation.classification import classification_report
from evaluation.schema import read_and_validate_predictions
from evaluation.selective import (
    plot_risk_coverage,
    risk_coverage_curve,
    risk_coverage_report,
    risk_coverage_rows,
)

FIXTURE = "tests/fixtures/synthetic_predictions_v1.csv"


def _logits(predicted: list[int], confidences: list[float]) -> np.ndarray:
    """Construct exact binary softmax confidence values without model fitting."""
    assert len(predicted) == len(confidences)
    margin = np.log(np.asarray(confidences) / (1.0 - np.asarray(confidences)))
    return np.asarray([[m, 0] if p == 0 else [0, m]
                       for m, p in zip(margin, predicted)], dtype=float)


def test_hand_calculated_curve_and_discrete_aurc():
    # In decreasing confidence order: correct, correct, wrong, wrong.
    y = [0, 1, 1, 0]
    z = _logits([0, 1, 0, 1], [0.99, 0.9, 0.6, 0.55])
    curve = risk_coverage_curve(y, z, subject_ids=["a", "b", "c", "d"])
    np.testing.assert_allclose(curve["coverage"], [.25, .5, .75, 1.0])
    np.testing.assert_allclose(curve["risk"], [0, 0, 1 / 3, 0.5])
    assert curve["retained_errors"].tolist() == [0, 0, 1, 2]
    assert curve["subject_id"].tolist() == ["a", "b", "c", "d"]
    assert float(curve["risk"].mean()) == pytest.approx((0 + 0 + 1 / 3 + 0.5) / 4)
    assert curve.iloc[-1]["risk"] == pytest.approx(0.5)


def test_adversarial_confidence_ranking_is_worse():
    # Wrong predictions retained first; at full coverage risk is still 2/4.
    y = [1, 0, 0, 1]
    z = _logits([0, 1, 0, 1], [.99, .9, .6, .55])
    curve = risk_coverage_curve(y, z)
    np.testing.assert_allclose(curve["risk"], [1, 1, 2 / 3, .5])
    assert float(curve["risk"].mean()) > 0.5


@pytest.mark.parametrize("truth,predicted,expected_risk", [
    ([0, 1, 0], [0, 1, 0], 0.0),
    ([0, 1, 0], [1, 0, 1], 1.0),
])
def test_all_correct_or_all_wrong_curves_defined(truth, predicted, expected_risk):
    z = _logits(predicted, [.95, .85, .75])
    curve = risk_coverage_curve(truth, z)
    np.testing.assert_allclose(curve["risk"], expected_risk)
    assert len(curve) == 3


def test_one_participant_defined_but_no_zero_coverage_point():
    curve = risk_coverage_curve([1], np.array([[5.0, 2.0]]))
    assert curve["coverage"].tolist() == [1.0]
    assert curve["risk"].tolist() == [1.0]


def test_subject_ids_are_deterministic_tie_break_under_row_permutation():
    y = np.array([1, 0, 1])
    # First two examples have equal MSP; the third is less confident.
    z = _logits([0, 0, 1], [.9, .9, .6])
    ids = ["b", "a", "c"]
    first = risk_coverage_curve(y, z, subject_ids=ids)
    permutation = [2, 1, 0]
    other = risk_coverage_curve(y[permutation], z[permutation],
                                subject_ids=[ids[i] for i in permutation])
    assert first["subject_id"].tolist() == ["a", "b", "c"]
    pd.testing.assert_frame_equal(first, other)
    # Participant a is correct, b is wrong: tie-break choice affects k=1 risk.
    assert first["risk"].tolist() == [0.0, 0.5, 1 / 3]


def test_omitting_ids_uses_stable_input_order_for_ties():
    y = [1, 0]
    z = _logits([0, 0], [.9, .9])
    curve = risk_coverage_curve(y, z)
    assert curve["risk"].tolist() == [1.0, 0.5]
    assert curve["subject_id"].isna().all()


@pytest.mark.parametrize("truth,logits,match", [
    ([], np.empty((0, 2)), "nonempty"),
    ([0, 2], [[0, 1], [1, 0]], "class labels"),
    ([0, np.nan], [[0, 1], [1, 0]], "class labels"),
    ([0, 1], [[0, 1]], "Length mismatch"),
    ([0, 1], [[0, 1], [np.nan, 1]], "finite"),
    ([0, 1], [[0], [1]], "shape"),
])
def test_bad_inputs_rejected(truth, logits, match):
    with pytest.raises(ValueError, match=match):
        risk_coverage_curve(truth, logits)


@pytest.mark.parametrize("ids,match", [
    (["a"], "exactly"),
    (["a", "a"], "unique"),
    (["a", None], "missing"),
    (["a", " "], "blank"),
    ("ab", "not a string"),
])
def test_invalid_subject_ids_rejected(ids, match):
    with pytest.raises(ValueError, match=match):
        risk_coverage_curve([0, 1], [[5, 1], [1, 5]], subject_ids=ids)


def test_risk_curves_per_seed_and_split_and_match_classification_errors():
    frame = read_and_validate_predictions(FIXTURE)
    curves = risk_coverage_rows(frame)
    summary = risk_coverage_report(frame)
    classification = classification_report(frame)
    assert len(summary) == 4  # two independent seeds x two test splits
    assert len(curves) == 48  # 12 subjects x 2 seeds x 2 splits
    assert set(curves["split"]) == {"id_test", "shift_test"}
    assert set(curves["seed"]) == {3, 17}
    assert set(curves["retained_k"]) == set(range(1, 13))

    for _, row in summary.iterrows():
        cm_row = classification.loc[
            (classification["seed"] == row.seed)
            & (classification["checkpoint_id"] == row.checkpoint_id)
            & (classification["split"] == row.split)
        ].iloc[0]
        assert row.n == cm_row.n
        assert row.n_incorrect == cm_row.fp + cm_row.fn
        assert row.full_coverage_risk == pytest.approx((cm_row.fp + cm_row.fn) / row.n)
        assert 0 <= row.aurc_discrete <= 1
        assert row.confidence_score == "msp"
        assert row.aurc_convention == "right_endpoint_mean_over_k_1_to_N"


def test_curve_recomputed_from_logits_not_stored_msp_correct_and_preds():
    frame = read_and_validate_predictions(FIXTURE)
    expected = risk_coverage_rows(frame)
    mutated = frame.copy()
    mutated["msp"] = 0.5
    mutated["correct"] = 0
    mutated["y_pred"] = 1 - mutated["y_true"]
    mutated["p_asd"] = 0.123
    pd.testing.assert_frame_equal(risk_coverage_rows(mutated), expected)


def test_seed_isolation_no_pseudoreplication():
    frame = read_and_validate_predictions(FIXTURE)
    summary = risk_coverage_report(frame)
    assert set(summary["n"]) == {12}  # not 24 after pooling seeds
    assert summary.groupby(["seed", "checkpoint_id"]).size().tolist() == [2, 2]


def test_only_selected_split_and_error_for_missing_split():
    frame = read_and_validate_predictions(FIXTURE)
    only_id = risk_coverage_report(frame, splits=["id_test"])
    assert len(only_id) == 2
    assert set(only_id.split) == {"id_test"}
    frame = frame[frame.split != "shift_test"]
    with pytest.raises(ValueError, match="Missing 'shift_test'"):
        risk_coverage_report(frame)


@pytest.mark.parametrize("splits", [
    "id_test", [], ["id_test", "id_test"], ["validation"], ["calibration"]
])
def test_bad_split_selection_fails(splits):
    frame = read_and_validate_predictions(FIXTURE)
    with pytest.raises(ValueError):
        risk_coverage_rows(frame, splits=splits)


def test_schema_rejected_before_filtering_to_test_sets():
    frame = read_and_validate_predictions(FIXTURE)
    frame.loc[frame.index[0], "split"] = "not_a_split"
    with pytest.raises(ValueError, match="Unknown split"):
        risk_coverage_report(frame)


def test_zero_logit_tie_predicted_td():
    # Canonical argmax tie predicts class 0 (TD).
    curve = risk_coverage_curve([0, 1], [[0, 0], [0, 0]], subject_ids=["a", "b"])
    assert curve["boundary_correct"].tolist() == [1, 0]
    assert curve["boundary_msp"].tolist() == [0.5, 0.5]
    assert curve["risk"].tolist() == [0, 0.5]


def test_plot_creation(tmp_path):
    frame = read_and_validate_predictions(FIXTURE)
    curves = risk_coverage_rows(frame, splits=["id_test"])
    png = tmp_path / "test_risk_coverage.png"
    result = plot_risk_coverage(curves, png)
    assert result == png
    assert png.is_file() and png.stat().st_size > 500


def test_plot_input_validation():
    with pytest.raises(ValueError, match="Expected nonempty"):
        plot_risk_coverage(pd.DataFrame(), "unused.png")
