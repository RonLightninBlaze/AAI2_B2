"""Step 3 tests: frozen classification semantics and safe per-run isolation."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.classification import classification_report, metrics_from_logits
from evaluation.schema import read_and_validate_predictions

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_predictions_v1.csv"


def logits_from_asd_probabilities(p):
    """Hand-constructed 2-class logits whose p_ASD equals the input probabilities."""
    p = np.asarray(p, dtype=float)
    return np.column_stack([np.zeros_like(p), np.log(p / (1 - p))])


def test_perfect_classifier_all_frozen_metrics_equal_one():
    y = [0, 1, 0, 1]
    z = logits_from_asd_probabilities([0.01, 0.99, 0.2, 0.8])
    m = metrics_from_logits(y, z)
    for k in ("balanced_accuracy", "roc_auc", "macro_f1", "sensitivity", "specificity"):
        assert m[k] == pytest.approx(1.0)
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]
    assert m["undefined_reason"] == ""


def test_inverted_classifier_all_frozen_metrics_equal_zero():
    y = [0, 0, 1, 1]
    z = logits_from_asd_probabilities([0.9, 0.8, 0.2, 0.1])
    m = metrics_from_logits(y, z)
    for k in ("balanced_accuracy", "roc_auc", "macro_f1", "sensitivity", "specificity"):
        assert m[k] == pytest.approx(0.0)
    assert m["confusion_matrix"] == [[0, 2], [2, 0]]


def test_manual_counts_sensitivity_specificity_f1_and_perfect_ranking_but_imperfect_threshold():
    # TN=3, FP=0, FN=1, TP=2. Classes balanced but errors still occur.
    # All ASD scores outrank all TD scores, so ROC-AUC=1 even though
    # the default argmax threshold misses one ASD participant.
    y = [0, 0, 0, 1, 1, 1]
    z = logits_from_asd_probabilities([0.1, 0.2, 0.3, 0.9, 0.8, 0.4])
    m = metrics_from_logits(y, z)
    assert m["confusion_matrix"] == [[3, 0], [1, 2]]
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (3, 0, 1, 2)
    assert m["sensitivity"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(1)
    assert m["balanced_accuracy"] == pytest.approx(5 / 6)
    assert m["macro_f1"] == pytest.approx(((6 / 7) + (4 / 5)) / 2)
    assert m["roc_auc"] == pytest.approx(1)


def test_tied_logits_choose_td_and_auc_is_half():
    y = [0, 0, 1, 1]
    z = np.zeros((4, 2))
    m = metrics_from_logits(y, z)
    assert m["confusion_matrix"] == [[2, 0], [2, 0]]
    assert m["balanced_accuracy"] == pytest.approx(0.5)
    assert m["roc_auc"] == pytest.approx(0.5)
    assert m["macro_f1"] == pytest.approx(1 / 3)


def test_class_imbalance_does_not_turn_accuracy_into_balanced_accuracy():
    # Eight TD correctly predicted, both ASD missed: accuracy = 80%,
    # but sensitivity=0, specificity=1, balanced accuracy=50%.
    y = [0] * 8 + [1] * 2
    z = np.tile(np.array([[2.0, 0.0]]), (10, 1))
    m = metrics_from_logits(y, z)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (8, 0, 2, 0)
    assert m["balanced_accuracy"] == pytest.approx(0.5)
    assert m["sensitivity"] == pytest.approx(0.0)
    assert m["specificity"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(0.5)


@pytest.mark.parametrize("y,z,missing", [
    ([0, 0, 0], [[2, 0], [3, 0], [0, 2]], "sensitivity"),
    ([1, 1, 1], [[2, 0], [0, 3], [0, 2]], "specificity"),
])
def test_single_class_reports_na_with_explanation(y, z, missing):
    m = metrics_from_logits(y, z)
    assert np.isnan(m["balanced_accuracy"])
    assert np.isnan(m["roc_auc"])
    assert np.isnan(m["macro_f1"])
    assert np.isnan(m[missing])
    assert "both true classes required" in m["undefined_reason"]


@pytest.mark.parametrize("y,z,phrase", [
    ([], [], "nonempty"),
    ([0, 2], [[0, 1], [1, 0]], "binary"),
    ([0, 1], [[0, 1]], "shape"),
    ([0, 1], [[0, 1], [np.inf, 0]], "finite"),
    ([0, 1], [[0, 1], [np.nan, 0]], "finite"),
])
def test_malformed_input_fails_loudly(y, z, phrase):
    with pytest.raises(ValueError, match=phrase):
        metrics_from_logits(y, z)


def test_report_is_per_seed_and_per_split_and_never_pools_runs():
    df = read_and_validate_predictions(FIXTURE)
    out = classification_report(df)
    assert len(out) == 4
    assert set(out.split) == {"id_test", "shift_test"}
    assert set(out.seed) == {3, 17}
    assert all(out.n == 12)
    assert all(out.n_td == 6)
    assert all(out.n_asd == 6)
    assert all(out.undefined_reason.eq(""))
    # One row per model run (seed/checkpoint_id) and split.
    assert not out.duplicated(["seed", "checkpoint_id", "split"]).any()


def test_report_ignores_stale_probability_and_predicted_columns():
    df = read_and_validate_predictions(FIXTURE)
    expected = classification_report(df)
    df["p_asd"] = 0.999
    df["y_pred"] = 1
    df["correct"] = 1
    actual = classification_report(df)
    pd.testing.assert_frame_equal(actual, expected)


def test_report_rejects_unexpected_or_duplicate_split_names():
    df = read_and_validate_predictions(FIXTURE)
    with pytest.raises(ValueError, match="only"):
        classification_report(df, splits=["calibration"])
    with pytest.raises(ValueError, match="distinct"):
        classification_report(df, splits=["id_test", "id_test"])
    with pytest.raises(ValueError, match="sequence"):
        classification_report(df, splits="id_test")


def test_report_fails_if_requested_split_missing_for_a_run():
    df = read_and_validate_predictions(FIXTURE)
    df = df.loc[~((df.seed == 17) & (df.split == "shift_test"))]
    with pytest.raises(ValueError, match="Missing 'shift_test'"):
        classification_report(df)


def test_report_catches_cross_split_subject_even_before_subset_selection():
    df = read_and_validate_predictions(FIXTURE)
    row = df.iloc[[0]].copy()
    row["split"] = "id_test"
    # same (seed, checkpoint, subject) also duplicates across splits
    with pytest.raises(ValueError, match="Duplicate participant"):
        classification_report(pd.concat([df, row], ignore_index=True), splits=["id_test"])


def test_report_returns_missing_metric_as_na_not_chance():
    raw = pd.DataFrame({
        "subject_id": ["s1", "s2"], "split": ["id_test", "id_test"],
        "y_true": [0, 0], "logit_td": [2.0, 0.0],
        "logit_asd": [0.0, 2.0], "seed": [3, 3],
        "checkpoint_id": ["c3", "c3"],
    })
    out = classification_report(raw, splits=["id_test"])
    assert np.isnan(out.roc_auc.iloc[0])
    assert "both true classes required" in out.undefined_reason.iloc[0]
