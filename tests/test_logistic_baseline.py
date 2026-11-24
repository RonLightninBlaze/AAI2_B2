"""Checks that the local comparison cannot silently leak or change cohorts."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from experiments.compare_logistic_baseline import (
    SPLITS, cnn_probability, fit_baseline, load_release, metrics,
    validate_cnn_comparator,
)
from evaluation.classification import metrics_from_logits


def manifest_fixture():
    return pd.DataFrame({
        "subject_id": [f"s{i:03}" for i in range(20)],
        "diagnosis": ["TD", "ASD"] * 10,
        "split": np.repeat(SPLITS, 4),
    })


def test_heldout_values_do_not_change_fit_or_selection():
    manifest = manifest_fixture()
    features = np.random.default_rng(7).normal(size=(20, 8))
    labels = np.tile([0, 1], 10)
    model, tuning = fit_baseline(features, labels, manifest)
    mutated_features, mutated_labels = features.copy(), labels.copy()
    heldout = ~manifest.split.isin(["train", "validation"]).to_numpy()
    mutated_features[heldout] = 10_000
    mutated_labels[heldout] = 1 - mutated_labels[heldout]
    changed_model, changed_tuning = fit_baseline(mutated_features, mutated_labels, manifest)
    pd.testing.assert_frame_equal(tuning, changed_tuning)
    assert model["logistic"].C == changed_model["logistic"].C
    for step, attribute in [("scale", "mean_"), ("scale", "scale_"),
                            ("logistic", "coef_"), ("logistic", "intercept_")]:
        np.testing.assert_array_equal(getattr(model[step], attribute), getattr(changed_model[step], attribute))


def test_archive_alignment_and_duplicate_manifest_rejection(tmp_path):
    manifest = manifest_fixture()
    matrices = np.zeros((20, 1, 116, 116), dtype=np.float32)
    matrices[:, 0, 0, 1] = matrices[:, 0, 1, 0] = np.arange(20)
    labels = np.tile([0, 1], 10)
    np.savez(tmp_path / "connectivity.npz", X=matrices[::-1], y=labels[::-1],
             subject_id=manifest.subject_id.to_numpy(dtype=str)[::-1])
    path = tmp_path / "split_manifest_v1.csv"
    manifest.to_csv(path, index=False)
    loaded_x, loaded_y, _ = load_release(tmp_path)
    np.testing.assert_array_equal(loaded_x, matrices)
    np.testing.assert_array_equal(loaded_y, labels)
    pd.concat([manifest, manifest.iloc[[0]]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        load_release(tmp_path)


@pytest.mark.parametrize("mutation", ["missing_test", "unknown_id", "label", "split", "checkpoint", "incomplete"])
def test_incompatible_cnn_comparison_rejected(mutation):
    manifest = manifest_fixture()
    predictions = manifest.assign(y_true=np.tile([0, 1], 10), seed=42, checkpoint_id="best")
    info = dict(seed=42, best_checkpoint_id="best", stop_reason="early_stopping",
                train_count=4, validation_count=4)
    validate_cnn_comparator(predictions.sample(frac=1, random_state=7), manifest, info)
    predictions, info = predictions.copy(), deepcopy(info)
    if mutation == "missing_test":
        predictions = predictions.loc[predictions.subject_id.ne("s012")]
    elif mutation == "unknown_id":
        predictions.loc[12, "subject_id"] = "unknown"
    elif mutation == "label":
        predictions.loc[12, "y_true"] = 1
    elif mutation == "split":
        predictions.loc[12, "split"] = "train"
    elif mutation == "checkpoint":
        info["best_checkpoint_id"] = "last"
    else:
        info["stop_reason"] = "interrupted_after_epoch"
    with pytest.raises(ValueError):
        validate_cnn_comparator(predictions, manifest, info)


def test_metrics_match_project_evaluator_including_exact_ties():
    labels = np.array([0, 1, 0, 1])
    logits = np.array([[0., 0.], [0., 2.], [0., -1.], [0., 0.]])
    frame = pd.DataFrame(logits, columns=["logit_td", "logit_asd"])
    actual = metrics(labels, cnn_probability(frame))
    reference = metrics_from_logits(labels, logits)
    for key in ("tn", "fp", "fn", "tp", "balanced_accuracy", "roc_auc", "macro_f1"):
        assert actual[key] == pytest.approx(reference[key])
