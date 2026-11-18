"""Step 10: independent toy cases plus full Task 3 pipeline smoke checks."""
from pathlib import Path
import numpy as np
import pytest

from evaluation.calibration import calibration_metrics
from evaluation.classification import classification_report, metrics_from_logits
from evaluation.detection import error_detection_metrics, shift_detection_report
from evaluation.plots import detection_curve_data
from evaluation.probabilities import softmax_two_logits
from evaluation.schema import read_and_validate_predictions
from evaluation.selective import risk_coverage_curve, risk_coverage_report
from evaluation.temperature import fit_temperatures, temperature_invariance_report
from evaluation.bootstrap import bootstrap_report, seed_summary

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_predictions_v1.csv"


def _logits_from_margin(labels, margin=3):
    labels = np.asarray(labels)
    return np.column_stack([np.zeros(len(labels)), (2*labels-1)*margin])


def test_perfect_diagnostic_case():
    y = np.array([0, 1, 0, 1, 1, 0])
    z = _logits_from_margin(y)
    result = metrics_from_logits(y, z)
    assert result["balanced_accuracy"] == result["roc_auc"] == result["macro_f1"] == 1
    assert result["sensitivity"] == result["specificity"] == 1
    assert result["confusion_matrix"] == [[3, 0], [0, 3]]
    errors = error_detection_metrics(y, z)
    assert errors["n_incorrect"] == 0
    assert np.isnan(errors["error_auroc"])
    assert errors["undefined_reason"]


def test_noninformative_tied_scores_random_baseline():
    y = np.array([0, 1] * 4)
    z = np.zeros((8, 2))  # all tied; TD chosen by argmax
    result = metrics_from_logits(y, z)
    assert result["balanced_accuracy"] == pytest.approx(.5)
    assert result["roc_auc"] == pytest.approx(.5)
    errors = error_detection_metrics(y, z)
    assert errors["error_auroc"] == pytest.approx(.5)
    assert errors["error_aupr"] == pytest.approx(.5)
    assert errors["error_rate"] == pytest.approx(.5)


def test_inverted_classification_case():
    y = np.array([0, 1] * 4)
    inverted = _logits_from_margin(1-y)
    result = metrics_from_logits(y, inverted)
    assert result["balanced_accuracy"] == 0
    assert result["roc_auc"] == 0
    assert result["macro_f1"] == 0
    assert error_detection_metrics(y, inverted)["n_incorrect"] == 8


def test_high_confidence_wrong_predictions_are_not_assumed_uncertain():
    y = [0, 1, 0, 1]
    z = np.array([[0, -.1], [0, .15], [0, 8], [8, 0]])
    results = error_detection_metrics(y, z)
    assert results["n_incorrect"] == 2
    assert results["error_auroc"] == pytest.approx(0)
    assert results["correct_msp_mean"] < results["incorrect_msp_mean"]


def test_miscalibrated_probabilities_have_large_nll_and_brier():
    y = np.array([0, 1] * 10)
    z = _logits_from_margin(1-y, 9)  # confident and wrong
    result = calibration_metrics(y, z)
    assert result["nll"] > 8
    assert result["brier_binary"] > .99
    assert result["ece"] > .99


def test_mild_correct_probabilities_beat_overconfident_wrong_probabilities():
    y = np.array([0, 1] * 10)
    good = calibration_metrics(y, _logits_from_margin(y, 1.4))
    bad = calibration_metrics(y, _logits_from_margin(1-y, 9))
    assert good["nll"] < bad["nll"]
    assert good["brier_binary"] < bad["brier_binary"]
    assert good["ece"] < bad["ece"]


def test_risk_coverage_and_classification_consistency():
    y = [0, 1, 0, 1, 0, 1]
    z = np.array([[3,0],[0,2],[1,0],[2,0],[0,1],[0,3]], dtype=float)
    curve = risk_coverage_curve(y, z)
    reference = metrics_from_logits(y,z)
    n_wrong = reference["fp"] + reference["fn"]
    assert curve.iloc[-1]["risk"] == pytest.approx(n_wrong/len(y))
    assert curve.iloc[0]["coverage"] == pytest.approx(1/len(y))


def test_complete_fixture_pipeline_and_seed_isolation():
    df = read_and_validate_predictions(FIXTURE)
    assert df.subject_id.nunique() == 36 and set(df.seed) == {3,17}
    classification = classification_report(df)
    shift = shift_detection_report(df)
    selective = risk_coverage_report(df)
    temps = fit_temperatures(df)
    invariant = temperature_invariance_report(df)
    assert len(classification) == 4
    assert len(shift) == 6
    assert len(selective) == 4
    assert len(temps) == 2
    assert (temps["temperature"] > 0).all()
    # T preserves binary error/shift rank-based detection per model.
    defined = invariant.loc[invariant["undefined_reason"] == ""]
    assert len(defined) > 0
    assert np.allclose(defined["auroc_before"], defined["auroc_after"], rtol=0, atol=1e-12)
    assert np.allclose(defined["aupr_before"], defined["aupr_after"], rtol=0, atol=1e-12)
    for _, row in selective.iterrows():
        c = classification.loc[(classification.seed == row.seed) &
                (classification.split == row.split)].iloc[0]
        assert row.full_coverage_risk == pytest.approx((c.fp+c.fn)/c.n)
    for _, row in shift.iterrows():
        curves, summary = detection_curve_data(df[df.seed == row.seed],
                            analysis="shift", diagnostic_group=row.diagnostic_group)
        assert summary.iloc[0].auroc == pytest.approx(row.shift_auroc)


def test_bootstrap_preserves_per_seed_point_estimates():
    df = read_and_validate_predictions(FIXTURE)
    bootstrap = bootstrap_report(df, analysis="classification",
                metric="balanced_accuracy", split="id_test", n_resamples=40,
                bootstrap_seed=3102026)
    summary = seed_summary(bootstrap)
    assert len(bootstrap) == 2
    assert len(summary) == 1
    assert (bootstrap["n_valid_resamples"] == 40).all()
    assert np.allclose(bootstrap["estimate"].to_numpy(), 5/6)
    assert summary.iloc[0]["seed_std"] == pytest.approx(0)


def test_perfectly_calibrated_constant_confidence_toy():
    # Ten predictions of TD at confidence 0.8, eight actually TD.
    # One confidence bin is well calibrated even though there are errors.
    import math
    z = np.tile([math.log(0.8), math.log(0.2)], (10, 1))
    calibrated_labels = np.array([0]*8 + [1]*2)
    miscalibrated_labels = np.array([0]*5 + [1]*5)
    good = calibration_metrics(calibrated_labels, z)
    bad = calibration_metrics(miscalibrated_labels, z)
    assert good["ece"] == pytest.approx(0, abs=1e-12)
    assert bad["ece"] == pytest.approx(.3, abs=1e-12)
    assert good["nll"] < bad["nll"]
    assert good["brier_binary"] < bad["brier_binary"]
