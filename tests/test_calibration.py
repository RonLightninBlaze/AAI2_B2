"""Task 3 Step 7 tests: binary Brier, NLL, quantile ECE and reliability plots."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluation.calibration import (
    calibration_metrics, calibration_report, reliability_bins,
    reliability_report, plot_reliability_diagram,
)
from evaluation.schema import PredictionSchemaError, read_and_validate_predictions

FIXTURE = "tests/fixtures/synthetic_predictions_v1.csv"


def _asd_logits(probs):
    """Return logits whose ASD softmax probabilities are `probs`."""
    p = np.asarray(probs, dtype=float)
    margin = np.log(p / (1 - p))
    return np.column_stack((np.zeros(len(p)), margin))


def test_hand_computed_binary_brier_and_nll():
    # p_asd = [0.25, 0.75], true labels [0, 1]; Brier = (0.25**2+(-0.25)**2)/2
    result = calibration_metrics([0, 1], _asd_logits([.25, .75]))
    assert result["n"] == 2
    assert result["brier_binary"] == pytest.approx(.0625)
    assert result["nll"] == pytest.approx(-np.log(.75))
    assert result["ece"] == pytest.approx(.25)
    assert result["ece_bins_actual"] == 1  # tie in confidence 0.75
    assert result["ece_strategy"] == "quantile_confidence"


def test_brier_is_not_multiclass_summed_variant():
    score = calibration_metrics([0, 1], _asd_logits([.1, .6]))
    expected = (.1 ** 2 + (.6 - 1) ** 2) / 2
    assert score["brier_binary"] == pytest.approx(expected)
    assert score["brier_binary"] != pytest.approx(2 * expected)


def test_stable_nll_under_confidently_wrong_extreme_logits():
    # A wrong true class with logit margin=1000 incurs NLL ~1000, NOT ~36
    result = calibration_metrics([0], [[0, 1000]])
    assert result["nll"] == pytest.approx(1000.0)
    assert result["brier_binary"] == pytest.approx(1.0)
    assert result["ece"] == pytest.approx(1.0)


def test_confidence_calibration_not_asd_class_calibration():
    # All predictions TD with confidence .8; one TD is correct, other ASD incorrect.
    bins = reliability_bins([0, 1], [[np.log(4), 0], [np.log(4), 0]])
    assert len(bins) == 1
    assert bins.iloc[0]["mean_confidence"] == pytest.approx(.8)
    assert bins.iloc[0]["accuracy"] == pytest.approx(.5)
    assert calibration_metrics([0, 1], [[np.log(4), 0], [np.log(4), 0]])["ece"] == pytest.approx(.3)


def test_five_equal_frequency_bins_with_distinct_confidences():
    probs = [.51, .55, .59, .63, .67, .71, .75, .79, .83, .87]
    bins = reliability_bins([1] * 10, _asd_logits(probs), n_bins=5)
    assert len(bins) == 5
    assert bins["n"].tolist() == [2] * 5
    assert bins["mean_confidence"].tolist() == pytest.approx([.53, .61, .69, .77, .85])
    assert (bins["accuracy"] == 1).all()
    score = calibration_metrics([1] * 10, _asd_logits(probs))
    assert score["ece"] == pytest.approx(1 - np.mean(probs))
    assert score["ece_bins_requested"] == 5
    assert score["ece_bins_actual"] == 5


def test_duplicate_confidences_collapse_bins_and_never_split_ties():
    probs = [.6] * 4 + [.8] * 4
    bins = reliability_bins([0, 0, 1, 1, 1, 1, 0, 0], _asd_logits(probs))
    assert bins["n"].tolist() == [4, 4]
    assert bins["bin_lower"].tolist() == pytest.approx([.6, .8])
    assert bins["mean_confidence"].tolist() == pytest.approx([.6, .8])
    assert bins["fraction"].sum() == pytest.approx(1.0)
    assert calibration_metrics([0, 0, 1, 1, 1, 1, 0, 0], _asd_logits(probs))["ece_bins_actual"] == 2


def test_all_equal_confidences_one_bin_even_if_n_bins_5():
    bins = reliability_bins([0, 1, 0, 1], [[0, 0]] * 4)
    assert len(bins) == 1
    assert bins.iloc[0]["n"] == 4
    assert bins.iloc[0]["mean_confidence"] == .5
    assert bins.iloc[0]["accuracy"] == .5
    assert calibration_metrics([0, 1, 0, 1], [[0, 0]] * 4)["ece"] == 0


def test_no_empty_bins_even_uneven_tied_quantile_edges():
    p = [.6] * 5 + [.7] * 2 + [.9] * 4
    bins = reliability_bins([1] * len(p), _asd_logits(p), n_bins=5)
    assert bins["n"].sum() == len(p)
    assert (bins["n"] > 0).all()
    assert len(bins) <= len(set(p))


def test_single_sample_metrics_still_defined():
    row = calibration_metrics([1], [[0, 0]])
    assert row["nll"] == pytest.approx(np.log(2))
    assert row["brier_binary"] == pytest.approx(.25)
    assert row["ece"] == pytest.approx(.5)  # argmax tie => TD, incorrect
    assert row["ece_bins_actual"] == 1


def test_calibration_metrics_are_not_necessarily_improved_by_moving_T():
    y = [0, 1, 0, 1]
    logits = [[5, 0], [0, 5], [3, 0], [0, 3]]
    before = calibration_metrics(y, logits)
    after = calibration_metrics(y, logits, temperature=2)
    assert after["nll"] > before["nll"]  # over-softening calibrated predictions
    assert before["temperature"] == 1
    assert after["temperature"] == 2


@pytest.mark.parametrize("truth,logits,match", [
    ([], np.empty((0, 2)), "nonempty"),
    ([0, 2], [[1, 0], [0, 1]], "labels"),
    ([1, 0], [[1, 0]], "Length mismatch"),
    ([0, 1], [[1, 0], [0, np.nan]], "finite"),
    ([0, 1], [[1], [0]], "shape"),
])
def test_invalid_arrays_rejected(truth, logits, match):
    with pytest.raises(ValueError, match=match):
        calibration_metrics(truth, logits)


@pytest.mark.parametrize("n_bins", [0, -1, 1.5, True, "5"])
def test_invalid_quantile_bin_count_rejected(n_bins):
    with pytest.raises(ValueError, match="positive integer"):
        reliability_bins([1, 0], [[0, 1], [1, 0]], n_bins=n_bins)


@pytest.mark.parametrize("temperature", [0, -1, float("nan"), float("inf")])
def test_invalid_temperature_rejected(temperature):
    with pytest.raises(ValueError, match="Temperature"):
        calibration_metrics([1], [[0, 1]], temperature=temperature)


def test_default_reports_two_splits_per_seed_without_pooling():
    df = read_and_validate_predictions(FIXTURE)
    summary = calibration_report(df)
    bins = reliability_report(df)
    assert len(summary) == 4
    assert set(summary["seed"]) == {3, 17}
    assert set(summary["split"]) == {"id_test", "shift_test"}
    assert set(summary["n"]) == {12}
    assert (summary["ece_bins_actual"] <= 5).all()
    for key, group in bins.groupby(["seed", "checkpoint_id", "split"]):
        metrics_row = summary.loc[
            (summary.seed == key[0]) & (summary.checkpoint_id == key[1])
            & (summary.split == key[2])
        ].iloc[0]
        assert group["n"].sum() == 12
        assert (group["fraction"] * group["absolute_gap"]).sum() == pytest.approx(metrics_row.ece)
        assert len(group) == metrics_row.ece_bins_actual


def test_calibration_split_is_available_for_future_temperature_fit():
    df = read_and_validate_predictions(FIXTURE)
    summary = calibration_report(df, splits=["calibration"])
    assert len(summary) == 2
    assert set(summary.split) == {"calibration"}
    assert set(summary.n) == {12}


def test_multiple_checkpoints_of_same_seed_are_not_pooled():
    df = read_and_validate_predictions(FIXTURE)
    one = df[df.seed == 3]
    other = one.copy()
    other["checkpoint_id"] = "other_checkpoint"
    other["logit_td"] *= -1
    other["logit_asd"] *= -1
    summary = calibration_report(pd.concat([one, other]), splits=["id_test"])
    assert len(summary) == 2
    assert set(summary.n) == {12}
    assert summary.checkpoint_id.nunique() == 2
    assert summary.nll.nunique() == 2


def test_stale_probabilities_do_not_change_calibration():
    df = read_and_validate_predictions(FIXTURE)
    original = calibration_report(df)
    modified = df.copy()
    modified["p_asd"] = 1.0
    modified["msp"] = 0.0
    modified["correct"] = 0
    pd.testing.assert_frame_equal(calibration_report(modified), original)


def test_missing_requested_split_is_error():
    df = read_and_validate_predictions(FIXTURE)
    df = df[df.split != "shift_test"]
    with pytest.raises(ValueError, match="Missing 'shift_test'"):
        calibration_report(df)


@pytest.mark.parametrize("splits", ["id_test", [], ["id_test", "id_test"], ["train"], ["validation"]])
def test_invalid_split_requests_rejected(splits):
    with pytest.raises(ValueError):
        calibration_report(read_and_validate_predictions(FIXTURE), splits=splits)


def test_invalid_prediction_schema_rejected_before_selecting_rows():
    df = read_and_validate_predictions(FIXTURE)
    df.loc[df.index[0], "split"] = "bad_split"
    with pytest.raises(PredictionSchemaError, match="Unknown split"):
        calibration_report(df)


def test_reliability_plot_saves_and_rejects_pooled_runs(tmp_path):
    df = read_and_validate_predictions(FIXTURE)
    bins = reliability_report(df, splits=["id_test"])
    with pytest.raises(ValueError, match="one seed"):
        plot_reliability_diagram(bins, tmp_path / "bad.png")
    only_seed3 = bins.loc[bins.seed == 3]
    target = tmp_path / "reliability.png"
    assert plot_reliability_diagram(only_seed3, target) == target
    assert target.exists() and target.stat().st_size > 500


def test_plot_invalid_input_rejected():
    with pytest.raises(ValueError, match="Expected nonempty"):
        plot_reliability_diagram(pd.DataFrame(), "unused.png")
