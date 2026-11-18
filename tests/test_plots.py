"""Step 10: figures must preserve the scientific score direction and run isolation."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluation.plots import (
    confidence_distribution_data, detection_curve_data,
    plot_confidence_distribution, plot_detection_curve,
)
from evaluation.schema import read_and_validate_predictions
from evaluation.detection import error_detection_report, shift_detection_report

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_predictions_v1.csv"


@pytest.fixture
def predictions():
    return read_and_validate_predictions(FIXTURE)


def test_error_curves_match_step4_metrics(predictions):
    curves, summary = detection_curve_data(predictions, analysis="error", split="id_test")
    existing = error_detection_report(predictions, splits=("id_test",))
    for _, row in summary.iterrows():
        old = existing.loc[(existing.seed == row.seed) &
                           (existing.checkpoint_id == row.checkpoint_id)].iloc[0]
        assert row.positive_label == "incorrect"
        assert row.score == "one_minus_msp"
        assert row.auroc == pytest.approx(old.error_auroc)
        assert row.average_precision == pytest.approx(old.error_aupr)
        r = curves.loc[(curves.seed == row.seed) & (curves.curve == "roc")]
        assert len(r) >= 2
        assert r.x.iloc[0] == 0.0 and r.y.iloc[0] == 0.0
        assert r.x.iloc[-1] == 1.0 and r.y.iloc[-1] == 1.0


def test_shift_curves_match_step5_in_all_subgroups(predictions):
    old = shift_detection_report(predictions)
    for diagnosis in ("overall", "TD", "ASD"):
        curves, summary = detection_curve_data(predictions, analysis="shift", diagnostic_group=diagnosis)
        for _, row in summary.iterrows():
            ref = old.loc[(old.seed == row.seed) & (old.diagnostic_group == diagnosis)].iloc[0]
            assert row.positive_label == "shift_test"
            assert row.negative_label == "id_test"
            assert row.n_positive == ref.n_shift
            assert row.n_negative == ref.n_id
            assert row.auroc == pytest.approx(ref.shift_auroc)
            assert row.average_precision == pytest.approx(ref.shift_aupr)
            assert len(curves.loc[(curves.seed == row.seed) & (curves.curve == "pr")]) > 1


def test_confidence_data_has_raw_msp_and_correct_labels(predictions):
    original = predictions.assign(msp=999, correct=-1, shift_score=100)
    errors = confidence_distribution_data(original, analysis="error", split="id_test")
    assert set(errors.category) == {"correct", "incorrect"}
    assert errors.msp.between(.5, 1).all()
    assert len(errors) == 24
    shifted = confidence_distribution_data(original, analysis="shift", diagnostic_group="TD")
    assert len(shifted) == 24
    assert set(shifted.category) == {"id_test", "shift_test"}
    assert set(shifted.cohort) == {"TD"}


def test_invalid_selections_fail_loudly(predictions):
    with pytest.raises(ValueError, match="analysis"):
        detection_curve_data(predictions, analysis="diagnosis")
    with pytest.raises(ValueError, match="split"):
        detection_curve_data(predictions, split="calibration")
    with pytest.raises(ValueError, match="supported only"):
        detection_curve_data(predictions, analysis="error", diagnostic_group="TD")
    with pytest.raises(ValueError, match="diagnostic_group"):
        detection_curve_data(predictions, analysis="shift", diagnostic_group="some_site")


def test_undefined_errors_have_na_and_no_fabricated_roc(predictions):
    df = predictions.copy()
    df.loc[df.split == "id_test", "y_true"] = np.where(
        df.loc[df.split == "id_test", "logit_asd"].to_numpy() >
        df.loc[df.split == "id_test", "logit_td"].to_numpy(), 1, 0
    )
    curves, summary = detection_curve_data(df, analysis="error")
    assert curves.empty
    assert summary.auroc.isna().all()
    assert summary.average_precision.isna().all()
    assert summary.undefined_reason.str.contains("no incorrect").all()


def test_invalid_schema_rejected_before_any_split_filter(predictions):
    invalid = predictions.copy()
    invalid.loc[invalid.split == "calibration", "split"] = "bad"
    with pytest.raises(ValueError, match="Unknown split"):
        detection_curve_data(invalid, analysis="error", split="id_test")


def test_plot_creation_single_run_only(tmp_path, predictions):
    curves, summary = detection_curve_data(predictions, analysis="shift")
    with pytest.raises(ValueError, match="one .* at a time"):
        plot_detection_curve(curves, summary, tmp_path / "invalid.png", kind="roc")
    first = predictions[predictions.seed == 3].copy()
    curves, summary = detection_curve_data(first, analysis="shift")
    for kind in ("roc", "pr"):
        target = plot_detection_curve(curves, summary, tmp_path / f"ood_{kind}.png", kind=kind)
        assert target.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert target.stat().st_size > 10_000
    confidence = confidence_distribution_data(first, analysis="error", split="id_test")
    target = plot_confidence_distribution(confidence, tmp_path / "confidence.png")
    assert target.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert target.stat().st_size > 10_000
    with pytest.raises(ValueError, match="one .* at a time"):
        plot_confidence_distribution(confidence_distribution_data(predictions),
                                     tmp_path / "invalid2.png")


def test_direction_sensitive_perfect_shift(predictions):
    one = predictions[predictions.seed == 3].copy()
    one.loc[one.split == "id_test", ["logit_td", "logit_asd"]] = np.tile([0, -8],
                                      (sum(one.split == "id_test"), 1))
    one.loc[one.split == "shift_test", ["logit_td", "logit_asd"]] = np.tile([0, -.02],
                                      (sum(one.split == "shift_test"), 1))
    _, summary = detection_curve_data(one, analysis="shift")
    assert summary.iloc[0].auroc == pytest.approx(1)
    assert summary.iloc[0].average_precision == pytest.approx(1)
    # If the score sign were reversed, the intended AUROC would flip to zero.
    labels = np.r_[np.zeros(12), np.ones(12)]
    wrong_scores = np.r_[np.ones(12), np.zeros(12)]
    assert roc_auc_score(labels, wrong_scores) == 0


def test_missing_subgroup_both_sides_is_explicit_na(predictions):
    df = predictions.copy()
    df["y_true"] = 0
    curves, summary = detection_curve_data(df, analysis="shift", diagnostic_group="ASD")
    assert curves.empty
    assert summary.auroc.isna().all()
    assert summary.undefined_reason.str.contains("no observations").all()
