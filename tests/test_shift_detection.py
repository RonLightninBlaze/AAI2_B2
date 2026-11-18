"""Task 3 Step 5: shifted-input detection, correct score direction, subgroup checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluation.detection import (
    shift_detection_metrics, shift_detection_report, shift_detection_rows,
    error_detection_report,
)
from evaluation.probabilities import softmax_two_logits
from evaluation.schema import PredictionSchemaError, read_and_validate_predictions

FIXTURE = "tests/fixtures/synthetic_predictions_v1.csv"


def _logits(margins, predicted_class=0):
    """Confidence depends on abs(margin) while the sign chooses the class."""
    return np.array([[float(m), 0.0] if predicted_class == 0 else [0.0, float(m)]
                     for m in margins], dtype=float)


def test_perfect_direction_and_reversed_score():
    id_z = _logits([5, 4, 3])
    shift_z = _logits([0.4, 0.3, 0.2])
    metrics = shift_detection_metrics(id_z, shift_z)
    assert metrics["shift_auroc"] == 1.0
    assert metrics["shift_aupr"] == 1.0
    assert metrics["n_id"] == 3 and metrics["n_shift"] == 3
    assert metrics["id_msp_mean"] > metrics["shift_msp_mean"]
    y = [0] * 3 + [1] * 3
    msp = np.concatenate([softmax_two_logits(id_z).max(axis=1),
                          softmax_two_logits(shift_z).max(axis=1)])
    assert roc_auc_score(y, msp) == 0.0  # WRONG convention: shift positive, MSP score
    assert roc_auc_score(y, 1 - msp) == 1.0


def test_inverse_ranking_produces_zero_auroc():
    got = shift_detection_metrics(_logits([0.1, 0.2]), _logits([4.0, 5.0]))
    assert got["shift_auroc"] == 0.0
    assert got["shift_aupr"] < 1


def test_aupr_matches_library_and_uses_shift_prevalence():
    id_z = _logits([3, 1, 2])
    shift_z = _logits([0.5, 4])
    result = shift_detection_metrics(id_z, shift_z)
    labels = np.array([0, 0, 0, 1, 1])
    uncertainties = np.concatenate([
        1 - softmax_two_logits(id_z).max(axis=1),
        1 - softmax_two_logits(shift_z).max(axis=1),
    ])
    assert result["shift_auroc"] == pytest.approx(roc_auc_score(labels, uncertainties))
    assert result["shift_aupr"] == pytest.approx(average_precision_score(labels, uncertainties))
    assert result["shift_prevalence"] == pytest.approx(0.4)


def test_all_tied_confidence_has_chance_auroc_and_prevalence_ap():
    result = shift_detection_metrics(_logits([1, 1, 1]), _logits([1]))
    assert result["shift_auroc"] == 0.5
    assert result["shift_aupr"] == pytest.approx(0.25)


@pytest.mark.parametrize("id_z,shift_z", [
    ([[1, 0]], [[1]]),  # bad shape
    ([[np.nan, 0]], [[1, 0]]),
    ([[np.inf, 0]], [[1, 0]]),
    ([[1, 0]], [[np.inf, 0]]),
    ([[1, 0]], [["invalid", 0]]),
    ([1, 0], [[0, 1]]),  # one-dimensional
])
def test_invalid_logits_raise(id_z, shift_z):
    with pytest.raises(ValueError):
        shift_detection_metrics(id_z, shift_z)


def test_missing_diagnostic_subgroup_returns_na_with_reason():
    empty = np.empty((0, 2))
    metrics = shift_detection_metrics(_logits([2, 3]), empty)
    assert np.isnan(metrics["shift_auroc"])
    assert np.isnan(metrics["shift_aupr"])
    assert "no shift_test participants" in metrics["undefined_reason"]
    other = shift_detection_metrics(empty, _logits([0.3]))
    assert "no id_test participants" in other["undefined_reason"]
    both = shift_detection_metrics(empty, empty)
    assert "no id_test" in both["undefined_reason"]
    assert "no shift_test" in both["undefined_reason"]


def test_fixture_three_rows_per_run_and_correct_groups():
    df = read_and_validate_predictions(FIXTURE)
    result = shift_detection_report(df)
    assert len(result) == 6
    assert set(result["seed"]) == {3, 17}
    assert set(result["diagnostic_group"]) == {"overall", "TD", "ASD"}
    assert (result["n_total"] == result["n_id"] + result["n_shift"]).all()
    assert result.groupby(["seed", "checkpoint_id"]).size().eq(3).all()
    assert (result["detection_score"] == "one_minus_msp").all()
    assert (result["positive_label"] == "shift_test").all()
    assert (result["negative_label"] == "id_test").all()
    assert result["undefined_reason"].eq("").all()
    overall = result[result.diagnostic_group == "overall"]
    assert (overall["n_id"] == 12).all()
    assert (overall["n_shift"] == 12).all()
    assert (overall["shift_auroc"] > 0.5).all()
    assert (overall["id_msp_mean"] > overall["shift_msp_mean"]).all()


def test_missing_split_for_run_is_an_error():
    df = read_and_validate_predictions(FIXTURE)
    no_shift_for_seed3 = df.loc[~((df.seed == 3) & (df.split == "shift_test"))]
    with pytest.raises(ValueError, match="Missing 'shift_test'"):
        shift_detection_report(no_shift_for_seed3)
    no_id_for_seed17 = df.loc[~((df.seed == 17) & (df.split == "id_test"))]
    with pytest.raises(ValueError, match="Missing 'id_test'"):
        shift_detection_report(no_id_for_seed17)


def test_missing_asd_from_shift_reports_na_but_does_not_drop_td():
    df = read_and_validate_predictions(FIXTURE)
    df = df.loc[~((df.split == "shift_test") & (df.y_true == 1))]
    report = shift_detection_report(df)
    td = report.loc[report.diagnostic_group == "TD"]
    asd = report.loc[report.diagnostic_group == "ASD"]
    assert td["shift_auroc"].notna().all()
    assert asd["shift_auroc"].isna().all()
    assert asd["undefined_reason"].str.contains("no shift_test participants").all()


def test_class_composition_can_fake_overall_ood_signal():
    # 90% TD in ID, 90% ASD in shift. Confidence depends solely on diagnosis,
    # not shift: high confidence for TD, low for ASD in BOTH populations.
    # Overall shift AUROC looks strong only due to diagnostic class composition.
    rows = []
    idx = 0
    for split, counts in [("id_test", {0: 9, 1: 1}),
                          ("shift_test", {0: 1, 1: 9})]:
        for diagnostic_class, count in counts.items():
            for _ in range(count):
                margin = 5.0 if diagnostic_class == 0 else 0.2
                rows.append({"subject_id": f"S{idx:03}", "split": split,
                             "y_true": diagnostic_class,
                             "logit_td": margin if diagnostic_class == 0 else 0.0,
                             "logit_asd": margin if diagnostic_class == 1 else 0.0,
                             "seed": 3, "checkpoint_id": "composition_demo"})
                idx += 1
    report = shift_detection_report(pd.DataFrame(rows)).set_index("diagnostic_group")
    assert report.loc["overall", "shift_auroc"] > 0.75
    assert report.loc["TD", "shift_auroc"] == pytest.approx(0.5)
    assert report.loc["ASD", "shift_auroc"] == pytest.approx(0.5)


def test_independent_seeds_and_checkpoints_never_pooled():
    df = read_and_validate_predictions(FIXTURE)
    seed3 = df[df.seed == 3].copy()
    other = seed3.copy()
    other["checkpoint_id"] = "same_seed_second_checkpoint"
    # Change second model's confidence but keep the same population/split.
    other.loc[other.split == "shift_test", ["logit_td", "logit_asd"]] *= 10
    report = shift_detection_report(pd.concat([seed3, other], ignore_index=True))
    assert len(report) == 6
    assert report["checkpoint_id"].nunique() == 2
    assert report.groupby("checkpoint_id")["n_total"].sum().eq(48).all()
    overall = report[report.diagnostic_group == "overall"]
    assert overall["shift_auroc"].nunique() == 2


def test_recompute_stale_probability_columns_and_only_test_splits():
    df = read_and_validate_predictions(FIXTURE)
    df["msp"] = -100.0
    df["shift_score"] = 999.0
    df["shift_label"] = 99
    rows = shift_detection_rows(df)
    assert len(rows) == 48
    assert set(rows.split.unique()) == {"id_test", "shift_test"}
    assert rows["msp"].between(0.5, 1).all()
    assert np.allclose(rows["shift_score"], 1 - rows["msp"])
    assert (rows["shift_label"] == (rows["split"] == "shift_test").astype(int)).all()


def test_duplicate_participant_cross_split_still_rejected():
    df = read_and_validate_predictions(FIXTURE)
    copy = df.iloc[[0]].copy()
    copy["split"] = "shift_test"
    with pytest.raises(PredictionSchemaError, match="multiple splits|Duplicate participant"):
        shift_detection_report(pd.concat([df, copy], ignore_index=True))


def test_missing_column_rejected_before_scoring():
    df = read_and_validate_predictions(FIXTURE)
    with pytest.raises(PredictionSchemaError, match="logit_asd"):
        shift_detection_report(df.drop(columns="logit_asd"))


def test_step4_error_report_unchanged():
    df = read_and_validate_predictions(FIXTURE)
    assert len(error_detection_report(df)) == 4
