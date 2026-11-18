"""Task 3 Step 8: calibration-only fitting and binary MSP invariance."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score, average_precision_score

from evaluation.calibration import calibration_metrics
from evaluation.probabilities import softmax_two_logits
from evaluation.schema import PredictionSchemaError, read_and_validate_predictions
from evaluation.temperature import (
    fit_temperature, fit_temperatures, temperature_calibration_report,
    temperature_reliability_report, temperature_invariance_report,
    plot_temperature_reliability,
)

FIXTURE = "tests/fixtures/synthetic_predictions_v1.csv"


def _data():
    return read_and_validate_predictions(FIXTURE)


def test_calibration_optimizes_log_t_and_improves_overconfident_example():
    # Confidently incorrect cases prevent T->0; overall logits are overconfident.
    z = np.array([[0, 6], [6, 0], [0, 6], [6, 0], [6, 0], [0, 6]], float)
    y = np.array([1, 0, 1, 0, 1, 0])
    fit = fit_temperature(z, y)
    assert fit["temperature"] > 1
    assert fit["optimizer_success"]
    assert fit["fit_split"] == "calibration"
    assert fit["n_calibration"] == 6
    assert fit["calibration_nll_after"] < fit["calibration_nll_before"]
    assert fit["calibration_nll_after"] == pytest.approx(
        calibration_metrics(y, z, temperature=fit["temperature"])["nll"]
    )


def test_fit_never_increases_nll_on_synthetic_fixture():
    fits = fit_temperatures(_data())
    assert len(fits) == 2
    assert (fits.temperature > 0).all()
    assert (fits.calibration_nll_after <= fits.calibration_nll_before + 1e-8).all()
    assert fits.n_calibration.tolist() == [12, 12]
    assert set(fits.fit_split) == {"calibration"}


def test_temperature_fits_separately_for_two_seeds():
    fits = fit_temperatures(_data())
    assert fits.seed.tolist() == [3, 17]
    assert fits.checkpoint_id.nunique() == 2
    assert fits.temperature.nunique() == 2


def test_fit_ignores_test_logits_and_test_labels_entirely():
    original = _data()
    baseline = fit_temperatures(original)
    modified = original.copy()
    test = modified.split.isin(["id_test", "shift_test", "validation"])
    # Change the labels consistently for each subject across both seeds,
    # and alter test logits. Neither can enter a calibration fit.
    modified.loc[test, "y_true"] = 1 - modified.loc[test, "y_true"]
    modified.loc[test, "logit_td"] *= -7.0
    modified.loc[test, "logit_asd"] += 25.0
    pd.testing.assert_frame_equal(fit_temperatures(modified), baseline)


def test_missing_calibration_rejected():
    df = _data()
    with pytest.raises(ValueError, match="Missing 'calibration'"):
        fit_temperatures(df.loc[df.split != "calibration"])


def test_missing_calibration_for_just_one_seed_rejected():
    df = _data()
    df = df.loc[~((df.seed == 17) & (df.split == "calibration"))]
    with pytest.raises(ValueError, match="seed=17"):
        fit_temperatures(df)


def test_same_seed_different_checkpoints_never_pooled():
    df = _data()
    df = df.loc[df.seed == 3].copy()
    modified = df.copy()
    modified["checkpoint_id"] = "alternate"
    modified["logit_td"] = -modified["logit_td"]
    modified["logit_asd"] = -modified["logit_asd"]
    fits = fit_temperatures(pd.concat([df, modified], ignore_index=True))
    assert len(fits) == 2
    assert fits.checkpoint_id.nunique() == 2
    assert fits.temperature.nunique() == 2


def test_report_only_test_splits_and_correct_prepost_values():
    df = _data()
    report = temperature_calibration_report(df)
    assert len(report) == 4
    assert set(report.split) == {"id_test", "shift_test"}
    assert report.groupby(["seed", "checkpoint_id"]).temperature.nunique().eq(1).all()
    assert (report.ece_bins_actual_before <= 5).all()
    assert (report.ece_bins_actual_after <= 5).all()
    assert (report.n == 12).all()
    row = report.loc[(report.seed == 3) & (report.split == "id_test")].iloc[0]
    data = df.loc[(df.seed == 3) & (df.split == "id_test")]
    z = data[["logit_td", "logit_asd"]].to_numpy()
    y = data.y_true.to_numpy()
    assert row.nll_before == pytest.approx(calibration_metrics(y, z)["nll"])
    assert row.nll_after == pytest.approx(calibration_metrics(y, z, temperature=row.temperature)["nll"])
    assert row.fit_split == "calibration"


def test_report_ignores_fake_derived_probabilities():
    df = _data()
    baseline = temperature_calibration_report(df)
    modified = df.copy()
    modified["p_asd"] = 0.0
    modified["msp"] = 1.0
    modified["temperature"] = 999.0
    pd.testing.assert_frame_equal(temperature_calibration_report(modified), baseline)


def test_report_rejects_missing_test_split():
    df = _data()
    with pytest.raises(ValueError, match="Missing 'shift_test'"):
        temperature_calibration_report(df.loc[df.split != "shift_test"])


@pytest.mark.parametrize("splits", [[], "id_test", ["calibration"], ["id_test", "id_test"], ["validation"]])
def test_report_rejects_invalid_split_selection(splits):
    with pytest.raises(ValueError, match="split"):
        temperature_calibration_report(_data(), splits=splits)


@pytest.mark.parametrize("bounds", [(0, 6), (-6, 0), (-3, -2), (2, 3), (-np.inf, 5), (-6, np.inf), (-100, 100)])
def test_invalid_log_t_bounds_rejected(bounds):
    with pytest.raises(ValueError, match="log_t_bounds"):
        fit_temperature([[0, 3], [2, 0]], [1, 0], log_t_bounds=bounds)


def test_input_validation_errors_from_step7_remain_active():
    with pytest.raises(ValueError, match="labels"):
        fit_temperature([[1, 0]], [2])
    with pytest.raises(ValueError, match="finite"):
        fit_temperature([[1, float("nan")]], [0])
    with pytest.raises(ValueError, match="shape"):
        fit_temperature([[1]], [0])


def test_invalid_prediction_schema_rejected_before_fitting():
    df = _data()
    df.iloc[0, df.columns.get_loc("split")] = "unknown"
    with pytest.raises(PredictionSchemaError, match="Unknown split"):
        fit_temperatures(df)


def test_boundary_optimization_flags_warning():
    # All correctly predicted with positive margins -> unconstrained NLL
    # optimum as T approaches zero; bounded fit needs boundary warning.
    fit = fit_temperature([[10, 0], [0, 10]], [0, 1])
    assert fit["temperature"] > 0
    assert "bound" in fit["fit_warning"].lower()
    assert fit["calibration_nll_after"] <= fit["calibration_nll_before"]


def test_reliability_report_bins_reconcile_with_metric_ece():
    report = temperature_calibration_report(_data())
    bins = temperature_reliability_report(_data())
    assert set(bins.stage) == {"before", "after"}
    for (seed, checkpoint, split, stage), group in bins.groupby(["seed", "checkpoint_id", "split", "stage"]):
        row = report.loc[(report.seed == seed) & (report.checkpoint_id == checkpoint) & (report.split == split)].iloc[0]
        assert group.n.sum() == row.n
        assert (group.fraction * group.absolute_gap).sum() == pytest.approx(row[f"ece_{stage}"])


def test_reliability_plot_rejects_seed_pooling_and_saves_single_run(tmp_path):
    bins = temperature_reliability_report(_data(), splits=["id_test"])
    with pytest.raises(ValueError, match="one seed"):
        plot_temperature_reliability(bins, tmp_path / "bad.png")
    only = bins.loc[bins.seed == 3]
    target = tmp_path / "comparison.png"
    assert plot_temperature_reliability(only, target) == target
    assert target.exists() and target.stat().st_size > 1000


def test_positive_temperature_preserves_argmax_and_probability_ranking():
    # Keep margins in a moderate range so floating-point saturation creates no ties.
    margins = np.array([0.2, -0.8, 1.3, -1.9, 2.4, -3.7, 4.3])
    z = np.column_stack([np.zeros(len(margins)), margins])
    baseline_order = np.argsort(softmax_two_logits(z).max(axis=1))
    for t in [0.25, 0.6, 1, 1.6, 3, 8]:
        assert np.array_equal(np.argmax(z / t, axis=1), np.argmax(z, axis=1))
        assert np.array_equal(np.argsort(softmax_two_logits(z, temperature=t).max(axis=1)), baseline_order)


def test_msp_rank_based_auroc_and_ap_invariant_for_error_and_shift():
    report = temperature_invariance_report(_data())
    assert len(report) == 10  # 2 seeds × (2 error splits + 3 shift groups)
    assert set(report.analysis) == {"error_id_test", "error_shift_test", "shift_overall", "shift_TD", "shift_ASD"}
    assert (report.loc[report.invariant.notna(), "invariant"] == True).all()
    for metric in ("auroc", "aupr"):
        assert np.allclose(report[f"{metric}_before"], report[f"{metric}_after"], equal_nan=True, atol=1e-12)


def test_invariance_direct_auc_and_ap_preserves_error_rankings():
    z = np.array([[0, 4], [3, 0], [0, 1.8], [0, 2.1]], float)
    y = np.array([1, 1, 0, 1])
    error = (np.argmax(z, axis=1) != y).astype(int)
    assert error.tolist() == [0, 1, 1, 0]
    scores = [1 - softmax_two_logits(z, temperature=t).max(axis=1) for t in (1, 2.5)]
    assert roc_auc_score(error, scores[0]) == roc_auc_score(error, scores[1])
    assert average_precision_score(error, scores[0]) == average_precision_score(error, scores[1])


def test_invariance_reports_undefined_error_detection_without_crashing():
    df = _data()
    mask = (df.seed == 3) & (df.split == "id_test")
    # Make every id_test prediction for seed 3 correct, leaving shift data unchanged.
    df.loc[mask, "y_true"] = (df.loc[mask, "logit_asd"] > df.loc[mask, "logit_td"]).astype(int)
    # Keep subject-level labels consistent across seeds by removing seed 17.
    df = df.loc[df.seed == 3]
    report = temperature_invariance_report(df)
    row = report.loc[report.analysis == "error_id_test"].iloc[0]
    assert "no errors" in row.undefined_reason
    assert pd.isna(row.auroc_before)


def test_fit_t_is_fixed_from_calibration_even_if_test_set_performance_worsens():
    report = temperature_calibration_report(_data())
    fits = fit_temperatures(_data()).set_index(["seed", "checkpoint_id"])
    for row in report.itertuples():
        assert row.temperature == pytest.approx(fits.loc[(row.seed, row.checkpoint_id), "temperature"])
        # We DO NOT impose test-NLL improvement. Optimizing calibration NLL
        # can legitimately worsen held-out NLL/Brier/ECE.
