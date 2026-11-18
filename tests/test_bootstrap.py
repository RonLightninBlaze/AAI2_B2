"""Step 9 checks: participant sampling, seed separation, CI semantics."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.bootstrap import (
    bootstrap_metric, bootstrap_report, seed_summary,
)
from evaluation.classification import classification_report
from evaluation.detection import error_detection_report, shift_detection_report
from evaluation.calibration import calibration_report
from evaluation.selective import risk_coverage_report
from evaluation.temperature import fit_temperatures
from evaluation.schema import read_and_validate_predictions

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_predictions_v1.csv"


def predictions():
    return read_and_validate_predictions(FIXTURE)


def tiny():
    return pd.DataFrame({"subject_id": ["a", "b", "c", "d"],
                         "y_true": [0, 0, 1, 1], "value": [0., 1., 2., 3.]})


def mean_value(df):
    return float(df["value"].mean())


def test_default_seed_and_default_resamples_config():
    from evaluation.bootstrap import DEFAULT_BOOTSTRAP_SEED, DEFAULT_BOOTSTRAP_RESAMPLES
    assert DEFAULT_BOOTSTRAP_RESAMPLES == 2000
    assert DEFAULT_BOOTSTRAP_SEED == 3102026


def test_bootstrap_deterministic_and_permutation_invariant():
    a = bootstrap_metric(tiny(), mean_value, n_resamples=120, bootstrap_seed=123)
    b = bootstrap_metric(tiny().sample(frac=1, random_state=42),
                         mean_value, n_resamples=120, bootstrap_seed=123)
    assert a == b
    assert a["estimate"] == 1.5
    assert a["ci_lower"] <= a["estimate"] <= a["ci_upper"]
    assert a["n_valid_resamples"] == 120
    assert a["bootstrap_unit"] == "participant"


def test_bootstrap_draws_with_replacement_and_fixed_length():
    original = tiny()
    repeated_seen = []
    def statistic(sample):
        assert len(sample) == len(original)
        if "_bootstrap_draw" in sample:
            repeated_seen.append(sample["subject_id"].duplicated().any())
        return 0.0
    bootstrap_metric(original, statistic, n_resamples=90)
    assert any(repeated_seen)


def test_stratified_bootstrap_preserves_stratum_counts():
    def positive_prevalence(sample):
        return float(sample["y_true"].mean())
    result = bootstrap_metric(tiny(), positive_prevalence,
                              strata_columns=("y_true",), n_resamples=150)
    assert result["estimate"] == 0.5
    assert result["ci_lower"] == 0.5
    assert result["ci_upper"] == 0.5
    assert result["stratification"] == "y_true"


def test_unstratified_bootstrap_changes_prevalence():
    result = bootstrap_metric(tiny(), lambda r: float(r["y_true"].mean()),
                              n_resamples=500)
    assert result["ci_lower"] < 0.5
    assert result["ci_upper"] > 0.5


@pytest.mark.parametrize("n,seed,confidence", [(0,1,0.95),(-1,1,0.95),(True,1,0.95),
                                              (10,-1,0.95),(10,True,0.95),
                                              (10,1,0),(10,1,1),(10,1,float('nan'))])
def test_invalid_bootstrap_params(n,seed,confidence):
    with pytest.raises(ValueError):
        bootstrap_metric(tiny(), mean_value, n_resamples=n,
                         bootstrap_seed=seed, confidence_level=confidence)


def test_duplicate_original_participant_ids_rejected():
    df = tiny()
    df.loc[1, "subject_id"] = "a"
    with pytest.raises(ValueError, match="unique"):
        bootstrap_metric(df, mean_value, n_resamples=10)


def test_multiple_seeds_rejected_for_single_bootstrap():
    df = tiny()
    df["seed"] = [3,3,17,17]
    with pytest.raises(ValueError, match="mix seed"):
        bootstrap_metric(df, mean_value, n_resamples=10)


def test_invalid_stratification_column():
    with pytest.raises(ValueError, match="columns missing"):
        bootstrap_metric(tiny(), mean_value, strata_columns=("not_here",), n_resamples=10)


def test_undefined_original_metric_has_no_ci():
    def undefined_statistic(_):
        return float("nan")
    result = bootstrap_metric(tiny(), undefined_statistic, n_resamples=50)
    assert np.isnan(result["estimate"])
    assert np.isnan(result["ci_lower"])
    assert result["n_valid_resamples"] == 0
    assert "undefined" in result["undefined_reason"]


def test_undefined_resamples_are_counted_not_hidden():
    result = bootstrap_metric(tiny(), lambda r: (float(r["value"].mean())
                              if "a" in set(r["subject_id"]) else float("nan")),
                              n_resamples=250)
    assert result["n_invalid_resamples"] > 0
    assert np.isnan(result["ci_lower"])
    assert "Fewer than 95%" in result["undefined_reason"]


def test_perfect_classification_has_single_point_ci():
    df = predictions()
    # Make both labels perfectly predicted with a fixed logit magnitude.
    is_test = df["split"] == "id_test"
    df.loc[is_test, "logit_td"] = np.where(df.loc[is_test, "y_true"] == 0, 2., -2.)
    df.loc[is_test, "logit_asd"] = -df.loc[is_test, "logit_td"]
    report = bootstrap_report(df, n_resamples=30)
    assert (report[["estimate","ci_lower","ci_upper"]] == 1.0).all().all()


def test_classification_point_estimates_match_step3():
    df = predictions()
    b = bootstrap_report(df, n_resamples=60)
    previous = classification_report(df).query("split == 'id_test'")
    for row in b.itertuples():
        expected = previous.loc[previous.seed == row.seed, "balanced_accuracy"].iloc[0]
        assert row.estimate == pytest.approx(expected)
        assert row.n_valid_resamples == 60
        assert row.stratification == "y_true"


@pytest.mark.parametrize("metric", ["error_auroc", "error_aupr", "error_rate"])
def test_error_metric_matches_step4(metric):
    df = predictions()
    report = bootstrap_report(df, analysis="error", metric=metric, n_resamples=45)
    baseline = error_detection_report(df).query("split == 'id_test'")
    for row in report.itertuples():
        expected = baseline.loc[baseline.seed == row.seed, metric].iloc[0]
        assert row.estimate == pytest.approx(expected)
    assert all(report.stratification == ("unstratified" if metric == "error_rate" else "is_error"))


@pytest.mark.parametrize("group", ["overall", "TD", "ASD"])
def test_shift_metrics_match_step5(group):
    df = predictions()
    b = bootstrap_report(df, analysis="shift", metric="shift_auroc", diagnostic_group=group,
                         n_resamples=40)
    previous = shift_detection_report(df)
    for row in b.itertuples():
        expected = previous.loc[(previous.seed == row.seed) &
                                (previous.diagnostic_group == group), "shift_auroc"].iloc[0]
        assert row.estimate == pytest.approx(expected)
        assert row.stratification == "split,y_true"
        assert 0 <= row.ci_lower <= row.ci_upper <= 1


def test_absent_shift_class_reports_na():
    df = predictions()
    df = df.loc[~((df["split"] == "shift_test") & (df["y_true"] == 0))].copy()
    b = bootstrap_report(df, analysis="shift", metric="shift_auroc",
                         diagnostic_group="TD", n_resamples=20)
    assert b["estimate"].isna().all()
    assert b["ci_lower"].isna().all()
    assert b["undefined_reason"].str.contains("undefined").all()


@pytest.mark.parametrize("metric", ["nll", "brier_binary", "ece"])
def test_calibration_point_estimates_match_step7(metric):
    df = predictions()
    b = bootstrap_report(df, analysis="calibration", metric=metric, n_resamples=30)
    previous = calibration_report(df).query("split == 'id_test'")
    for row in b.itertuples():
        assert row.estimate == pytest.approx(previous.loc[previous.seed == row.seed,metric].iloc[0])


def test_calibration_temperature_fitted_only_on_calibration_and_fixed():
    df = predictions()
    original = bootstrap_report(df, analysis="calibration", metric="calibrated_nll", n_resamples=30)
    fit = fit_temperatures(df)
    assert original.temperature_fit_split.eq("calibration").all()
    for row in original.itertuples():
        assert row.temperature == pytest.approx(fit.loc[fit.seed == row.seed,"temperature"].iloc[0])
    perturbed = df.copy()
    # Changes to ID or shifted logits must not affect fitted T.
    test = perturbed["split"].isin(["id_test", "shift_test"])
    perturbed.loc[test, "logit_asd"] *= 0.7
    changed = bootstrap_report(perturbed, analysis="calibration", metric="calibrated_nll",
                               n_resamples=30)
    assert changed.temperature.tolist() == pytest.approx(original.temperature.tolist())


def test_selective_metrics_match_step6_with_resampled_duplicates():
    df = predictions()
    previous = risk_coverage_report(df).query("split == 'id_test'")
    for metric in ("full_coverage_risk", "aurc_discrete"):
        rows = bootstrap_report(df, analysis="selective", metric=metric, n_resamples=40)
        for row in rows.itertuples():
            expected = previous.loc[previous.seed == row.seed, metric].iloc[0]
            assert row.estimate == pytest.approx(expected)
            assert row.n_valid_resamples == 40


def test_cross_seed_aggregation_matches_sample_std():
    rows = pd.DataFrame([
        {"seed":3,"checkpoint_id":"a","analysis":"classification","metric":"balanced_accuracy",
         "split":"id_test","diagnostic_group":"overall","estimate":0.6},
        {"seed":17,"checkpoint_id":"b","analysis":"classification","metric":"balanced_accuracy",
         "split":"id_test","diagnostic_group":"overall","estimate":0.8},
    ])
    r = seed_summary(rows).iloc[0]
    assert r.seed_mean == pytest.approx(0.7)
    assert r.seed_std == pytest.approx(np.sqrt(0.02))
    assert r.n_seeds == 2


def test_single_seed_has_no_sample_std():
    b = bootstrap_report(predictions().query("seed == 3"), n_resamples=10)
    s = seed_summary(b)
    assert len(s) == 1
    assert s.seed_std.isna().all()
    assert s.undefined_reason.str.contains("Only one seed").all()


def test_seed_summary_rejects_duplicate_seed_checkpoint():
    b = bootstrap_report(predictions(), n_resamples=10)
    repeated = pd.concat([b,b.iloc[[0]]], ignore_index=True)
    repeated.loc[2,"checkpoint_id"] = "unexpected_checkpoint"
    with pytest.raises(ValueError, match="once"):
        seed_summary(repeated)


def test_bootstrap_report_rejects_multiple_checkpoints_per_seed():
    df = predictions()
    df.loc[(df.seed == 3) & (df.split == "id_test"), "checkpoint_id"] = "second_ckpt"
    with pytest.raises(ValueError, match="Multiple checkpoints"):
        bootstrap_report(df, n_resamples=10)


def test_seed_cohorts_must_match():
    df = predictions()
    df = df.loc[~((df.seed == 17) & (df.subject_id == "ID_004"))].copy()
    with pytest.raises(ValueError, match="Participant sets differ"):
        bootstrap_report(df, n_resamples=10)


@pytest.mark.parametrize("analysis,metric", [("nonsense", "x"),("error", "shift_auroc"),
                                            ("shift", "macro_f1")])
def test_invalid_analysis_metric_rejected(analysis,metric):
    with pytest.raises(ValueError, match="Unsupported"):
        bootstrap_report(predictions(), analysis=analysis, metric=metric, n_resamples=10)


def test_calibration_split_not_allowed_for_bootstrap_evaluation():
    with pytest.raises(ValueError, match="split must"):
        bootstrap_report(predictions(), split="calibration", n_resamples=10)


def test_seed_changes_not_pooled_in_other_seed_ci():
    df = predictions()
    a = bootstrap_report(df, n_resamples=20)
    changed = df.copy()
    mask = (changed.seed == 17) & (changed.split == "id_test")
    changed.loc[mask, "logit_asd"] = -changed.loc[mask, "logit_asd"]
    b = bootstrap_report(changed, n_resamples=20)
    assert a.loc[a.seed == 3, "estimate"].iloc[0] == b.loc[b.seed == 3, "estimate"].iloc[0]
    assert a.loc[a.seed == 3, "ci_lower"].iloc[0] == b.loc[b.seed == 3, "ci_lower"].iloc[0]
    assert a.loc[a.seed == 17, "estimate"].iloc[0] != b.loc[b.seed == 17, "estimate"].iloc[0]


def test_shift_rejects_split_selection():
    with pytest.raises(ValueError, match="compares both"):
        bootstrap_report(predictions(), analysis="shift", metric="shift_auroc",
                         split="shift_test", n_resamples=10)


def test_non_shift_rejects_diagnostic_subgroup():
    with pytest.raises(ValueError, match="only to shift"):
        bootstrap_report(predictions(), analysis="classification", metric="roc_auc",
                         diagnostic_group="TD", n_resamples=10)
