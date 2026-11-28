"""Compare selected neural-network runs with an L2-logistic connectivity baseline.

This script is intentionally split-safe: feature scaling and model fitting use
only ``train`` rows, the regularization strength is selected on ``validation``
cross-entropy, and test rows are used only for the final report.

The default inputs are the invented Block 1 interface fixture. Consequently,
the resulting numbers test the comparison workflow, not ASD classification.

Run from the repository root with ``python -m experiments.compare_logistic_baseline``.
The default neural inputs are the completed validation-selected CNN runs, not the
earlier two-epoch interface checks. Each output directory is created once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluation.schema import read_and_validate_predictions


DEFAULT_RELEASE = Path(
    "results/block1_review_v1/interface_outputs_verified/synthetic_release"
)
DEFAULT_PREDICTIONS = (
    Path("results/logistic_baseline_comparison_v1/predictions_seed42.csv"),
    Path("results/logistic_baseline_comparison_v1/predictions_seed43.csv"),
)
DEFAULT_MANIFESTS = tuple(
    Path(f"results/logistic_baseline_comparison_v1/checkpoints/logistic_comparison_cnn_v1/seed{seed}/run_manifest.json")
    for seed in (42, 43)
)
DEFAULT_OUTPUT = Path("results/logistic_baseline_comparison_v1/completed")
C_GRID = np.logspace(-6, 3, 10)
SPLITS = ("train", "validation", "calibration", "id_test", "shift_test")
# Descriptive contract metadata; keep this comparison usable without importing
# PyTorch merely to inspect already-exported neural predictions.
NEURAL_MODELS = {
    "ConnectivityCNN_v1": {
        "model_config_version": "cnn_v1",
        "parameter_count": 16_434,
        "architecture": "four 3x3 convolutions (16/16/32/32), max pooling, global average pooling, linear 32->2",
    },
    "BrainNetCNN_small_v1": {
        "model_config_version": "brainnetcnn_small_v1",
        "parameter_count": 24_202,
        "architecture": "E2E 1->8 row/column broadcast sum, E2N 8->8, N2G 8->16, linear 16->2",
    },
}
DEFAULT_SCOPE = (
    "Invented Block 1 interface fixture with diagnosis-independent Gaussian ROI signals; "
    "workflow comparison only, not scientific ASD evidence"
)


def metrics(y_true: np.ndarray, probability_asd: np.ndarray) -> dict[str, object]:
    # Match argmax([logit_td, logit_asd]): exact ties select class 0 (TD).
    prediction = (probability_asd > 0.5).astype(np.int64)
    matrix = confusion_matrix(y_true, prediction, labels=[0, 1])
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "roc_auc": float(roc_auc_score(y_true, probability_asd)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro")),
        "cross_entropy": float(
            log_loss(y_true, np.column_stack((1 - probability_asd, probability_asd)), labels=[0, 1])
        ),
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
    }


def load_release(release: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    manifest = pd.read_csv(release / "split_manifest_v1.csv", dtype={"subject_id": str})
    required = {"subject_id", "split", "diagnosis"}
    if not required.issubset(manifest.columns) or manifest[list(required)].isna().any().any():
        raise ValueError("Manifest must have nonmissing subject_id, split and diagnosis")
    if manifest.subject_id.duplicated().any() or manifest.subject_id.str.strip().eq("").any():
        raise ValueError("Duplicate or empty subject IDs in manifest")
    if set(manifest.split) != set(SPLITS):
        raise ValueError("Comparison requires exactly the five project splits")
    with np.load(release / "connectivity.npz", allow_pickle=False) as archive:
        archive_ids = archive["subject_id"].astype(str)
        archive_matrices = archive["X"]
        archive_labels = archive["y"]
    if archive_ids.ndim != 1 or archive_labels.shape != archive_ids.shape:
        raise ValueError("Archive IDs and labels must be one-dimensional and aligned")
    if len(set(archive_ids)) != len(archive_ids):
        raise ValueError("Duplicate subject IDs in connectivity archive")
    positions = {subject_id: index for index, subject_id in enumerate(archive_ids)}
    if set(manifest.subject_id) != set(positions):
        raise ValueError("Manifest and connectivity archive subject IDs disagree")
    order = np.asarray([positions[subject_id] for subject_id in manifest.subject_id])
    if archive_matrices.shape != (len(archive_ids), 1, 116, 116):
        raise ValueError(f"Expected [N,1,116,116], received {archive_matrices.shape}")
    matrices = archive_matrices[order]
    labels = archive_labels[order]
    if matrices.dtype != np.float32 or not np.isfinite(matrices).all():
        raise ValueError("Connectivity matrices must contain finite float32 values")
    if not np.allclose(matrices, matrices.swapaxes(-1, -2), atol=1e-5, rtol=0):
        raise ValueError("Connectivity matrices must be symmetric")
    if not np.allclose(np.diagonal(matrices, axis1=-2, axis2=-1), 0, atol=1e-6, rtol=0):
        raise ValueError("Connectivity matrix diagonals must be zero")
    expected = manifest.diagnosis.map({"TD": 0, "ASD": 1}).to_numpy()
    if not np.isin(labels, [0, 1]).all() or not np.array_equal(labels, expected):
        raise ValueError("Archive labels disagree with canonical manifest diagnoses")
    for split in SPLITS:
        if set(labels[manifest.split.eq(split)]) != {0, 1}:
            raise ValueError(f"Both classes are required in {split} for this comparison")
    return matrices, labels, manifest


def make_model(c_value: float) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "logistic",
                LogisticRegression(
                    C=c_value,
                    penalty="l2",
                    solver="liblinear",
                    max_iter=5_000,
                    random_state=42,
                ),
            ),
        ]
    )


def cnn_probability(frame: pd.DataFrame) -> np.ndarray:
    logits = frame[["logit_td", "logit_asd"]].to_numpy(dtype=np.float64).copy()
    logits -= logits.max(axis=1, keepdims=True)
    exponentials = np.exp(logits)
    return exponentials[:, 1] / exponentials.sum(axis=1)


def fit_baseline(features: np.ndarray, labels: np.ndarray, manifest: pd.DataFrame):
    """Only train/validation values can influence scaling, fitting or selection."""
    train = manifest.split.eq("train").to_numpy()
    validation = manifest.split.eq("validation").to_numpy()
    tuning_rows = []
    candidates = []
    for c_value in C_GRID:
        candidate = make_model(float(c_value))
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            candidate.fit(features[train], labels[train])
        probability = candidate.predict_proba(features[validation])[:, 1]
        row = metrics(labels[validation], probability)
        row.update(C=float(c_value), split="validation", n_iterations=int(candidate["logistic"].n_iter_.max()))
        tuning_rows.append(row)
        candidates.append(candidate)
    tuning = pd.DataFrame(tuning_rows)
    selected_index = int(tuning.sort_values(["cross_entropy", "C"]).index[0])
    return candidates[selected_index], tuning


def neural_model_metadata(run_info: dict) -> dict:
    """Identify versioned architectures, including original Task 2 manifests.

    Legacy manifests predate ``model_name`` and identify the original network
    with ``model_config_version=cnn_v1``. Unknown or contradictory metadata must
    never silently acquire the original CNN label.
    """
    name = run_info.get("model_name")
    version = run_info.get("model_config_version")
    if name is None and version == "cnn_v1":
        name = "ConnectivityCNN_v1"
    if name not in NEURAL_MODELS:
        raise ValueError("Unknown neural model identity in run manifest")
    expected = NEURAL_MODELS[name]
    if version is not None and version != expected["model_config_version"]:
        raise ValueError("Neural model name and architecture version disagree")
    if run_info.get("parameter_count") != expected["parameter_count"]:
        raise ValueError("Neural model parameter count disagrees with its architecture")
    return {"model_name": name, **expected}


def validate_cnn_comparator(frame: pd.DataFrame, manifest: pd.DataFrame, run_info: dict) -> None:
    """Reject a comparison against different participants, labels or checkpoints."""
    neural_model_metadata(run_info)
    if frame.subject_id.duplicated().any():
        raise ValueError("Duplicate neural prediction participant")
    if frame[["seed", "checkpoint_id"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Each prediction file must contain exactly one neural run")
    if frame.seed.iloc[0] != run_info["seed"] or frame.checkpoint_id.iloc[0] != run_info["best_checkpoint_id"]:
        raise ValueError("Neural predictions must identify the validation-selected checkpoint")
    if run_info["stop_reason"] not in {"early_stopping", "max_epochs"}:
        raise ValueError("Neural training must have completed its declared stopping policy")
    if run_info["train_count"] != int(manifest.split.eq("train").sum()) or run_info["validation_count"] != int(manifest.split.eq("validation").sum()):
        raise ValueError("Neural training/validation counts disagree with this release")
    truth = manifest.set_index("subject_id")
    if not set(frame.subject_id).issubset(truth.index):
        raise ValueError("Neural predictions contain unknown participants")
    aligned = truth.loc[frame.subject_id]
    if not np.array_equal(frame.split.to_numpy(), aligned.split.to_numpy()):
        raise ValueError("Neural prediction split disagrees with the release")
    if not np.array_equal(frame.y_true.to_numpy(), aligned.diagnosis.map({"TD": 0, "ASD": 1}).to_numpy()):
        raise ValueError("Neural prediction labels disagree with the release")
    for split in ("id_test", "shift_test"):
        if set(frame.loc[frame.split.eq(split), "subject_id"]) != set(manifest.loc[manifest.split.eq(split), "subject_id"]):
            raise ValueError(f"Neural predictions must cover every {split} participant")


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(release: Path, predictions: list[Path], output: Path,
        cnn_manifests: list[Path], scope: str = DEFAULT_SCOPE) -> dict:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if not predictions or len(predictions) != len(cnn_manifests):
        raise ValueError("Supply one run manifest for each neural prediction file")
    matrices, labels, manifest = load_release(release)
    triangle = np.triu_indices(116, k=1)
    features = matrices[:, 0, triangle[0], triangle[1]]
    cnn_runs = []
    seen = set()
    for path, manifest_path in zip(predictions, cnn_manifests):
        frame = read_and_validate_predictions(path)
        run_info = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_cnn_comparator(frame, manifest, run_info)
        key = (neural_model_metadata(run_info)["model_name"], run_info["seed"], run_info["best_checkpoint_id"])
        if key in seen:
            raise ValueError("Duplicate neural comparator run")
        seen.add(key)
        cnn_runs.append((frame, run_info))
    if len({info["data_fingerprint"] for _, info in cnn_runs}) != 1:
        raise ValueError("Neural runs were trained on different data releases")

    model, tuning = fit_baseline(features, labels, manifest)
    selected_c = float(model["logistic"].C)
    comparison_rows = []
    for split in SPLITS:
        selected = manifest.split.eq(split).to_numpy()
        row = metrics(labels[selected], model.predict_proba(features[selected])[:, 1])
        row.update(model="L2 logistic", parameter_count=int(features.shape[1] + 1),
                   seed=42, training_budget="converged", split=split)
        comparison_rows.append(row)

    for frame, run_info in cnn_runs:
        architecture = neural_model_metadata(run_info)
        for split in SPLITS:
            selected = frame.loc[frame.split.eq(split)].copy()
            if selected.empty:
                continue
            row = metrics(selected.y_true.to_numpy(dtype=np.int64), cnn_probability(selected))
            row.update(
                model=architecture["model_name"],
                parameter_count=architecture["parameter_count"],
                seed=int(selected.seed.iloc[0]),
                training_budget=f"{run_info['last_epoch']} epochs; best {run_info['best_epoch']}",
                split=split,
            )
            comparison_rows.append(row)

    comparison = pd.DataFrame(comparison_rows)
    output.mkdir(parents=True, exist_ok=False)
    tuning.to_csv(output / "logistic_tuning.csv", index=False)
    comparison.to_csv(output / "comparison_metrics.csv", index=False)
    # Binary decision_function is the ASD-vs-TD log-odds. [0, margin] has
    # exactly the same softmax probabilities as predict_proba, in [TD, ASD] order.
    margins = model.decision_function(features)
    logistic_predictions = manifest.copy()
    logistic_predictions["y_true"] = labels
    logistic_predictions["logit_td"] = 0.0
    logistic_predictions["logit_asd"] = margins
    logistic_predictions["seed"] = 42
    logistic_predictions["checkpoint_id"] = f"L2_logistic_C{selected_c:g}"
    logistic_predictions.to_csv(output / "logistic_predictions.csv", index=False)
    np.savez_compressed(
        output / "logistic_parameters.npz", coefficients=model["logistic"].coef_,
        intercept=model["logistic"].intercept_, scale=model["scale"].scale_,
        mean=model["scale"].mean_, edge_i=triangle[0], edge_j=triangle[1],
        classes=model["logistic"].classes_,
    )
    summary = {
        "scope": scope,
        "release": str(release),
        "n_participants": int(len(manifest)),
        "split_counts": {key: int(value) for key, value in manifest.split.value_counts().items()},
        "n_upper_triangle_features": int(features.shape[1]),
        "preprocessing": "StandardScaler fit on train only",
        "model": "L2 logistic regression with liblinear",
        "selection": "minimum validation cross-entropy; smaller C breaks exact ties",
        "c_grid": C_GRID.tolist(),
        "selected_c": selected_c,
        "selection_at_grid_boundary": selected_c in (float(C_GRID[0]), float(C_GRID[-1])),
        "parameter_count": int(model["logistic"].coef_.size + model["logistic"].intercept_.size),
        "probabilities": "Uncalibrated for all models; calibration split not used for selection",
        "classification_rule": "P(ASD) > 0.5; exact ties select TD",
        "cnn_runs": [
            {**neural_model_metadata(info),
             **{key: info[key] for key in ("seed", "best_epoch", "last_epoch", "stop_reason", "best_checkpoint_id", "data_fingerprint")},
             **{key: info[key] for key in ("session_seconds", "peak_process_rss_bytes", "peak_cuda_allocated_bytes") if key in info}}
            for _, info in cnn_runs
        ],
        "input_sha256": {
            str(path): file_digest(path) for path in (
                release / "connectivity.npz", release / "split_manifest_v1.csv", *predictions, *cnn_manifests
            )
        },
        "script_sha256": file_digest(Path(__file__)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print()
    print(
        comparison.loc[
            comparison.split.isin(["id_test", "shift_test"]),
            ["model", "seed", "training_budget", "split", "n", "balanced_accuracy", "roc_auc", "cross_entropy"],
        ].to_string(index=False)
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument("--predictions", type=Path, nargs="*", default=list(DEFAULT_PREDICTIONS))
    parser.add_argument("--cnn-manifests", "--neural-manifests", dest="cnn_manifests",
                        type=Path, nargs="*", default=list(DEFAULT_MANIFESTS),
                        help="One run manifest per neural prediction file (both model versions supported)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scope", default=DEFAULT_SCOPE, help="Describe provenance; required when using a different release")
    args = parser.parse_args()
    if args.release.resolve() != DEFAULT_RELEASE.resolve() and args.scope == DEFAULT_SCOPE:
        parser.error("A different --release requires an explicit --scope description")
    run(args.release, args.predictions, args.output, args.cnn_manifests, args.scope)


if __name__ == "__main__":
    main()
