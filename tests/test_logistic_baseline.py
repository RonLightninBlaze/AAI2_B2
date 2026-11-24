"""Checks that the local comparison cannot silently leak or change cohorts."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from experiments.compare_logistic_baseline import (
    SPLITS, cnn_probability, fit_baseline, load_release, metrics,
    validate_cnn_comparator, neural_model_metadata, run,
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
                train_count=4, validation_count=4,
                model_config_version="cnn_v1", parameter_count=16_434)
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


@pytest.mark.parametrize("name,version,count", [
    ("ConnectivityCNN_v1", "cnn_v1", 16_434),
    ("BrainNetCNN_small_v1", "brainnetcnn_small_v1", 24_202),
])
def test_versioned_neural_identity_and_capacity(name, version, count):
    metadata = neural_model_metadata(dict(model_name=name, model_config_version=version,
                                         parameter_count=count))
    assert metadata["model_name"] == name
    assert metadata["parameter_count"] == count
    assert metadata["architecture"]
    with pytest.raises(ValueError, match="parameter count"):
        neural_model_metadata(dict(model_name=name, parameter_count=count + 1))
    with pytest.raises(ValueError, match="version disagree"):
        neural_model_metadata(dict(model_name=name, model_config_version="unversioned",
                                   parameter_count=count))


def test_legacy_model_identity_is_supported_but_not_guessed():
    assert neural_model_metadata(dict(model_config_version="cnn_v1", parameter_count=16_434))["model_name"] == "ConnectivityCNN_v1"
    for bad in ({}, dict(model_name="UnknownCNN", parameter_count=16_434),
                dict(model_config_version="brainnetcnn_small_v1", parameter_count=24_202)):
        with pytest.raises(ValueError, match="identity"):
            neural_model_metadata(bad)


def test_brainnetcnn_comparator_preserves_model_identity_in_outputs(tmp_path, monkeypatch):
    """A fabricated export verifies reporting without running any Task 5 metrics."""
    import json
    import experiments.compare_logistic_baseline as comparison
    release = tmp_path / "release"
    release.mkdir()
    manifest = manifest_fixture()
    manifest.to_csv(release / "split_manifest_v1.csv", index=False)
    matrices = np.zeros((20, 1, 116, 116), dtype=np.float32)
    labels = np.tile([0, 1], 10)
    np.savez(release / "connectivity.npz", X=matrices, y=labels,
             subject_id=manifest.subject_id.to_numpy(dtype=str))
    checkpoint = "BrainNetCNN_small_v1_fixture"
    predictions = manifest.assign(y_true=labels, logit_td=0., logit_asd=0.,
                                  seed=42, checkpoint_id=checkpoint)
    predictions_path = tmp_path / "predictions.csv"
    predictions.to_csv(predictions_path, index=False)
    run_info = dict(model_name="BrainNetCNN_small_v1", model_config_version="brainnetcnn_small_v1",
                    parameter_count=24_202, seed=42, best_checkpoint_id=checkpoint,
                    stop_reason="max_epochs", train_count=4, validation_count=4,
                    last_epoch=1, best_epoch=1, data_fingerprint="fabricated-fixture")
    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps(run_info))
    monkeypatch.setattr(comparison, "C_GRID", np.array([1e-6]))
    output = tmp_path / "comparison"
    summary = run(release, [predictions_path], output, [run_path], scope="Fabricated unit fixture")
    assert summary["cnn_runs"][0]["model_name"] == "BrainNetCNN_small_v1"
    assert summary["cnn_runs"][0]["parameter_count"] == 24_202
    rows = pd.read_csv(output / "comparison_metrics.csv")
    assert set(rows.model) == {"L2 logistic", "BrainNetCNN_small_v1"}
    assert rows.loc[rows.model.eq("BrainNetCNN_small_v1"), "parameter_count"].eq(24_202).all()
