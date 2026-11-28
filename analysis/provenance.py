"""Final-analysis input loading, validation, and provenance reconciliation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from analysis.common import relative_path, sha256_file
from analysis.contracts import (
    DIAGNOSIS_TO_LABEL,
    EVALUATION_SPLITS,
    FROZEN_CONFIG_CHECKS,
    ROOT,
)
from evaluation.schema import (
    ALLOWED_SPLITS,
    PredictionSchemaError,
    read_and_validate_predictions,
    validate_predictions,
)


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Evaluation config must be a YAML mapping.")
    for keys, expected in FROZEN_CONFIG_CHECKS.items():
        current: Any = config
        for key in keys:
            if not isinstance(current, dict) or key not in current:
                raise ValueError(f"Missing frozen config field: {'.'.join(keys)}")
            current = current[key]
        if current != expected:
            raise ValueError(
                f"Frozen config differs at {'.'.join(keys)}: {current!r} != {expected!r}"
            )
    return config


def read_split_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        dtype={
            "subject_id": "string",
            "site_id": "string",
            "diagnosis": "string",
            "split": "string",
        },
    )
    required = {"subject_id", "site_id", "age", "diagnosis", "split"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Manifest contains no participants.")
    for column in ("subject_id", "site_id", "diagnosis", "split"):
        if df[column].isna().any() or df[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Manifest has missing or empty values in {column}.")
    if df["subject_id"].duplicated().any():
        bad = df.loc[df["subject_id"].duplicated(), "subject_id"].iloc[0]
        raise ValueError(f"Manifest has duplicate subject_id: {bad!r}")
    unknown_splits = sorted(set(df["split"]) - ALLOWED_SPLITS)
    if unknown_splits:
        raise ValueError(f"Manifest has invalid split values: {unknown_splits}")
    unknown_diagnoses = sorted(set(df["diagnosis"]) - set(DIAGNOSIS_TO_LABEL))
    if unknown_diagnoses:
        raise ValueError(f"Manifest has invalid diagnosis values: {unknown_diagnoses}")
    ages = pd.to_numeric(df["age"], errors="coerce")
    if ages.isna().any() or not np.isfinite(ages.to_numpy(dtype=float)).all() or (ages < 0).any():
        raise ValueError("Manifest age must be finite and nonnegative for every participant.")
    result = df.copy()
    result["age"] = ages.to_numpy(dtype=float)
    result["y_true"] = result["diagnosis"].map(DIAGNOSIS_TO_LABEL).astype(int)
    return result


def read_task4_release_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Task 4 release manifest must be a JSON object.")
    if isinstance(payload.get("schema_version"), bool) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported Task 4 release-manifest schema version.")
    if payload.get("class_order") != ["TD", "ASD"]:
        raise ValueError("Task 4 release manifest must use class_order [TD, ASD].")
    for name in ("release_id", "kind", "status"):
        if not isinstance(payload.get(name), str) or not payload[name].strip():
            raise ValueError(f"Task 4 release manifest needs a nonempty {name}.")
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Task 4 release manifest needs an artifacts mapping.")
    split_hash = artifacts.get("split_manifest_v1.csv")
    if not isinstance(split_hash, str) or len(split_hash) != 64:
        raise ValueError("Task 4 release manifest must hash split_manifest_v1.csv.")
    if not isinstance(payload.get("qc"), dict):
        raise ValueError("Task 4 release manifest needs QC evidence.")
    return payload


def _resolve_input(
    path_value: str, run_manifest_path: Path, base_dir: Path | None = None
) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        if not path.is_file():
            raise FileNotFoundError(f"Prediction file does not exist: {path}")
        return path.resolve()
    candidates = []
    if base_dir is not None:
        candidates.append(Path(base_dir) / path)
    candidates.extend((run_manifest_path.parent / path, ROOT / path, Path.cwd() / path))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Prediction file does not exist: {path_value}")


def read_task5_run_manifest(
    path: Path, *, base_dir: Path | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Prediction manifest must be a JSON object.")
    seeds = payload.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("Prediction manifest must contain a nonempty 'seeds' list.")
    entries: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()
    seen_checkpoints: set[str] = set()
    for index, item in enumerate(seeds):
        if not isinstance(item, dict):
            raise ValueError(f"Prediction manifest seed entry {index} must be an object.")
        raw_seed = item.get("seed")
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ValueError(f"Prediction manifest seed entry {index} has a non-integer seed.")
        checkpoint_id = item.get("checkpoint_id")
        prediction_file = item.get("prediction_file")
        if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
            raise ValueError(f"Prediction manifest seed {raw_seed} needs a nonempty checkpoint_id.")
        if not isinstance(prediction_file, str) or not prediction_file.strip():
            raise ValueError(f"Prediction manifest seed {raw_seed} needs a prediction_file.")
        checkpoint_id = checkpoint_id.strip()
        if raw_seed in seen_seeds:
            raise ValueError(f"Prediction manifest repeats seed {raw_seed}.")
        if checkpoint_id in seen_checkpoints:
            raise ValueError(f"Prediction manifest repeats checkpoint_id {checkpoint_id!r}.")
        seen_seeds.add(raw_seed)
        seen_checkpoints.add(checkpoint_id)
        entry = dict(item)
        entry["seed"] = raw_seed
        entry["checkpoint_id"] = checkpoint_id
        entry["prediction_path"] = _resolve_input(
            prediction_file, Path(path).resolve(), base_dir=base_dir
        )
        entries.append(entry)
    return payload, entries


def read_predictions(
    entries: list[dict[str, Any]], explicit: list[Path] | None
) -> pd.DataFrame:
    if explicit is not None:
        if len(explicit) != len(entries):
            raise ValueError(
                "--predictions must provide exactly one path per seed, in run-manifest order."
            )
        for entry, raw_path in zip(entries, explicit):
            path = Path(raw_path).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Prediction file does not exist: {path}")
            expected = entry.get("prediction_sha256")
            if not isinstance(expected, str) or len(expected) != 64:
                raise ValueError(
                    f"Prediction SHA-256 is required to override seed {entry['seed']} input."
                )
            if sha256_file(path) != expected:
                raise ValueError(
                    f"Prediction SHA-256 mismatch for override of seed {entry['seed']} "
                    f"checkpoint {entry['checkpoint_id']!r}."
                )
            entry["prediction_path"] = path
    raw_paths = [entry["prediction_path"] for entry in entries]
    paths: list[Path] = []
    seen_paths: set[Path] = set()
    for raw_path in raw_paths:
        resolved = Path(raw_path).resolve()
        if resolved not in seen_paths:
            seen_paths.add(resolved)
            paths.append(resolved)
    if not paths:
        raise ValueError("No prediction files were supplied.")
    frames = []
    for path in paths:
        try:
            frames.append(read_and_validate_predictions(path))
        except PredictionSchemaError as exc:
            raise PredictionSchemaError(f"Invalid predictions in {relative_path(path)}: {exc}") from exc
    combined = pd.concat(frames, ignore_index=True)
    try:
        return validate_predictions(combined)
    except PredictionSchemaError as exc:
        raise PredictionSchemaError(f"Combined prediction export failed validation: {exc}") from exc


def json_counts(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_counts(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_counts(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def reconcile_inputs(
    predictions: pd.DataFrame,
    manifest: pd.DataFrame,
    run_manifest: dict[str, Any],
    entries: list[dict[str, Any]],
    *,
    manifest_path: Path,
    manifest_hash: str,
    release_manifest_path: Path,
    release_manifest_hash: str,
    release_manifest: dict[str, Any],
    min_seeds: int,
) -> dict[str, Any]:
    declared_runs = {(int(e["seed"]), str(e["checkpoint_id"])) for e in entries}
    observed_runs = {
        (int(seed), str(checkpoint))
        for seed, checkpoint in predictions[["seed", "checkpoint_id"]]
        .drop_duplicates().itertuples(index=False, name=None)
    }
    if observed_runs != declared_runs:
        raise ValueError(
            "Prediction runs do not match the Task 5 run manifest: "
            f"observed={sorted(observed_runs)}, declared={sorted(declared_runs)}"
        )
    if len(declared_runs) < min_seeds:
        raise ValueError(f"Only {len(declared_runs)} seeds supplied; at least {min_seeds} required.")

    scope = run_manifest.get("scope")
    allowed_scopes = {
        "production",
        "synthetic_fixture_only_not_real_ABIDE_results",
    }
    if not isinstance(scope, str) or scope not in allowed_scopes:
        raise ValueError(
            "Task 5 run manifest must declare scope as 'production' or the canonical "
            "synthetic-fixture scope."
        )

    expected_release_hash = run_manifest.get("data_release_sha256")
    if not isinstance(expected_release_hash, str) or expected_release_hash != release_manifest_hash:
        raise ValueError(
            "Task 5 data-release SHA-256 does not match the supplied Task 4 release manifest."
        )
    expected_release_id = run_manifest.get("data_release", run_manifest.get("data_release_id"))
    if expected_release_id != release_manifest["release_id"]:
        raise ValueError("Task 5 data-release identifier does not match the Task 4 release manifest.")

    expected_hash = run_manifest.get("split_manifest_sha256")
    if not isinstance(expected_hash, str) or expected_hash != manifest_hash:
        raise ValueError("Split manifest SHA-256 does not match the Task 5 run manifest.")
    if release_manifest["artifacts"]["split_manifest_v1.csv"] != manifest_hash:
        raise ValueError("Split manifest SHA-256 does not match the Task 4 release manifest.")

    status = release_manifest["status"].upper()
    if scope == "production":
        acceptance = release_manifest.get("acceptance")
        if (status != "ACCEPTED" or release_manifest["kind"] != "abide"
                or not isinstance(acceptance, dict)
                or not all(isinstance(acceptance.get(key), str) and acceptance[key].strip()
                           for key in ("record", "date", "pair_a", "pair_b", "pair_c"))):
            raise ValueError(
                "Production analysis requires an ACCEPTED ABIDE Task 4 release with dated Pair A/B/C sign-off."
            )
        if "post_qc_gate_failures" not in release_manifest["qc"]:
            raise ValueError("Task 4 release manifest is missing post-QC gate results.")
        if release_manifest["qc"]["post_qc_gate_failures"]:
            raise ValueError("Accepted Task 4 release records failed post-QC gates.")
    elif release_manifest["kind"] != "synthetic" or status not in {"NONFINAL", "SYNTHETIC"}:
        raise ValueError("Synthetic analysis requires a NONFINAL synthetic Task 4 release manifest.")

    for entry in entries:
        expected = entry.get("prediction_sha256")
        if expected is not None:
            actual = sha256_file(Path(entry["prediction_path"]))
            if str(expected) != actual:
                raise ValueError(
                    f"Prediction SHA-256 mismatch for seed {entry['seed']} "
                    f"checkpoint {entry['checkpoint_id']!r}."
                )

    manifest_ids = set(manifest["subject_id"].astype(str))
    missing_from_manifest = sorted(set(predictions["subject_id"].astype(str)) - manifest_ids)
    if missing_from_manifest:
        raise ValueError(
            f"Prediction subject_id values missing from manifest: {missing_from_manifest[:5]}"
        )
    joined = predictions.merge(
        manifest,
        on="subject_id",
        how="left",
        suffixes=("_pred", "_manifest"),
        validate="many_to_one",
        indicator=True,
    )
    if (joined["_merge"] != "both").any():
        raise ValueError("Manifest join failed for one or more prediction rows.")
    split_mismatch = joined["split_pred"].astype(str) != joined["split_manifest"].astype(str)
    label_mismatch = joined["y_true_pred"].to_numpy() != joined["y_true_manifest"].to_numpy()
    if split_mismatch.any():
        bad = joined.loc[split_mismatch, "subject_id"].iloc[0]
        raise ValueError(f"Prediction split disagrees with manifest for {bad!r}.")
    if label_mismatch.any():
        bad = joined.loc[label_mismatch, "subject_id"].iloc[0]
        raise ValueError(f"Prediction y_true disagrees with manifest for {bad!r}.")

    manifest_eval = manifest.loc[manifest["split"].isin(EVALUATION_SPLITS)]
    manifest_validation_ids = set(
        manifest.loc[manifest["split"].eq("validation"), "subject_id"].astype(str)
    )
    expected_ids = set(manifest_eval["subject_id"].astype(str))
    for seed, checkpoint in sorted(declared_runs):
        rows = predictions.loc[
            predictions["seed"].eq(seed) & predictions["checkpoint_id"].eq(checkpoint)
        ]
        evaluation_rows = rows.loc[rows["split"].isin(EVALUATION_SPLITS)]
        actual_ids = set(evaluation_rows["subject_id"].astype(str))
        if actual_ids != expected_ids:
            missing = sorted(expected_ids - actual_ids)
            extra = sorted(actual_ids - expected_ids)
            raise ValueError(
                f"Participant coverage mismatch for seed={seed}, checkpoint={checkpoint!r}: "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        for split in EVALUATION_SPLITS:
            expected_split_ids = set(
                manifest.loc[manifest["split"].eq(split), "subject_id"].astype(str)
            )
            actual_split_ids = set(
                rows.loc[rows["split"].eq(split), "subject_id"].astype(str)
            )
            if actual_split_ids != expected_split_ids:
                raise ValueError(
                    f"Participant coverage mismatch for split={split!r}, seed={seed}, "
                    f"checkpoint={checkpoint!r}."
                )
        actual_validation_ids = set(
            rows.loc[rows["split"].eq("validation"), "subject_id"].astype(str)
        )
        if actual_validation_ids and actual_validation_ids != manifest_validation_ids:
            raise ValueError(
                f"Optional validation predictions must cover the complete validation split "
                f"for seed={seed}, checkpoint={checkpoint!r}."
            )

    protocol_flags: list[str] = []
    selection_splits = run_manifest.get("selection_splits")
    if selection_splits is None:
        protocol_flags.append(
            "Task 5 checkpoint-selection splits are not recorded; test-set selection cannot be excluded."
        )
    else:
        forbidden = set(selection_splits) & {"calibration", "id_test", "shift_test"}
        if forbidden:
            protocol_flags.append(
                "Run manifest records checkpoint selection using non-training splits: "
                + ", ".join(sorted(forbidden))
            )
    if run_manifest.get("model_config_id") is None and run_manifest.get("model_config") is None:
        protocol_flags.append("Task 5 model-config identifier is not recorded in the run manifest.")
    if any(e.get("checkpoint_sha256") is None for e in entries):
        protocol_flags.append("One or more Task 5 checkpoint hashes are not recorded.")
    if any(e.get("prediction_sha256") is None for e in entries):
        protocol_flags.append("One or more Task 5 prediction-file hashes are not recorded.")

    counts = {
        "manifest_total": int(len(manifest)),
        "manifest_evaluation": int(len(manifest_eval)),
        "prediction_rows": int(len(predictions)),
        "runs": int(len(declared_runs)),
        "expected_evaluation_ids_per_run": int(len(expected_ids)),
        "by_split_diagnosis": json_counts(
            manifest_eval.groupby(["split", "diagnosis"]).size().to_dict()
        ),
    }
    return {
        "counts": counts,
        "scope": scope,
        "protocol_flags": protocol_flags,
        "declared_runs": sorted(declared_runs),
        "manifest_path": relative_path(manifest_path),
        "manifest_sha256": manifest_hash,
        "release_manifest_path": relative_path(release_manifest_path),
        "release_manifest_sha256": release_manifest_hash,
    }
