"""Final-analysis input loading, validation, and provenance reconciliation."""
from __future__ import annotations

import json
import re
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
    if Path(path).suffix.lower() == ".csv":
        return _read_task5_csv_run_manifest(Path(path), base_dir=base_dir)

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


def _read_task5_csv_run_manifest(
    path: Path, *, base_dir: Path | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Adapt Task 5's v1 full-run CSV manifest to the Task 6 input contract.

    Task 5 records one run per row and stores predictions under
    ``predictions/predictions_seed{seed}.csv`` beside this manifest.  The
    optional ``prediction_file`` column can be used when exports are elsewhere.
    """
    required = {
        "seed", "run_id", "status", "scope", "model_name", "data_release",
        "release_sha256", "manifest_sha256", "config_sha256", "checkpoint_id",
        "checkpoint_sha256", "predictions_sha256",
    }
    frame = pd.read_csv(path, dtype="string", keep_default_na=False)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Task 5 CSV run manifest is missing columns: {missing}")
    if frame.empty:
        raise ValueError("Task 5 CSV run manifest contains no runs.")

    rows = frame.to_dict(orient="records")
    entries: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()
    seen_checkpoints: set[str] = set()
    shared_fields = (
        "scope", "model_name", "data_release", "release_sha256",
        "manifest_sha256", "data_fingerprint",
    )
    for index, row in enumerate(rows):
        values = {key: str(row.get(key, "")).strip() for key in frame.columns}
        try:
            seed = int(values["seed"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Task 5 CSV run manifest row {index} has an invalid seed.") from exc
        if str(seed) != values["seed"]:
            raise ValueError(f"Task 5 CSV run manifest row {index} has a non-integer seed.")
        if seed in seen_seeds:
            raise ValueError(f"Task 5 CSV run manifest repeats seed {seed}.")
        seen_seeds.add(seed)

        if values["status"].lower() != "complete":
            raise ValueError(
                f"Task 5 CSV run manifest seed {seed} is not complete: {values['status']!r}."
            )
        for field in ("run_id", "scope", "model_name", "data_release", "checkpoint_id"):
            if not values[field]:
                raise ValueError(f"Task 5 CSV run manifest seed {seed} needs {field}.")
        checkpoint_id = values["checkpoint_id"]
        if checkpoint_id in seen_checkpoints:
            raise ValueError(f"Task 5 CSV run manifest repeats checkpoint_id {checkpoint_id!r}.")
        seen_checkpoints.add(checkpoint_id)

        hashes: dict[str, str] = {}
        for field in (
            "release_sha256", "manifest_sha256", "config_sha256",
            "checkpoint_sha256", "predictions_sha256",
        ):
            digest = values[field]
            if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                raise ValueError(
                    f"Task 5 CSV run manifest seed {seed} needs a valid {field}."
                )
            hashes[field] = digest.lower()

        prediction_file = values.get("prediction_file", "")
        if not prediction_file:
            prediction_file = f"predictions/predictions_seed{seed}.csv"
        entry = {
            "seed": seed,
            "run_id": values["run_id"],
            "checkpoint_id": checkpoint_id,
            "checkpoint_sha256": hashes["checkpoint_sha256"],
            "prediction_sha256": hashes["predictions_sha256"],
            "model_config_sha256": hashes["config_sha256"],
            "prediction_path": _resolve_input(
                prediction_file, path.resolve(), base_dir=base_dir
            ),
        }
        entries.append(entry)

    for field in shared_fields:
        if field in frame.columns:
            distinct = {str(row.get(field, "")).strip() for row in rows}
            if len(distinct) != 1 or not next(iter(distinct)):
                raise ValueError(
                    f"Task 5 CSV run manifest must use one nonempty {field} across all seeds."
                )

    first = rows[0]
    payload: dict[str, Any] = {
        "scope": str(first["scope"]).strip(),
        "data_release": str(first["data_release"]).strip(),
        # In Task 5 v1 this is the SHA-256 of Task 4's release_manifest_v1.json.
        "data_release_sha256": str(first["release_sha256"]).strip().lower(),
        "split_manifest_sha256": str(first["manifest_sha256"]).strip().lower(),
        "model_config_id": str(first["model_name"]).strip(),
        "seeds": [
            {
                "seed": entry["seed"],
                "checkpoint_id": entry["checkpoint_id"],
                "prediction_file": str(entry["prediction_path"]),
                "prediction_sha256": entry["prediction_sha256"],
                "checkpoint_sha256": entry["checkpoint_sha256"],
                "model_config_sha256": entry["model_config_sha256"],
            }
            for entry in entries
        ],
    }
    selection_splits = _task5_csv_selection_splits(path, rows, entries, payload["scope"])
    if selection_splits is not None:
        payload["selection_splits"] = selection_splits
    return payload, entries


def _task5_csv_selection_splits(
    path: Path,
    rows: list[dict[str, Any]],
    entries: list[dict[str, Any]],
    scope: str,
) -> list[str] | None:
    """Use Task 5's frozen selection sidecars when they accompany the CSV."""
    frozen_path = path.parent / "frozen_selection.json"
    completion_paths = [path.parent / f"seed{entry['seed']:02d}_complete.json" for entry in entries]
    present = frozen_path.is_file() or any(item.is_file() for item in completion_paths)
    if not present:
        return None
    if not frozen_path.is_file() or not all(item.is_file() for item in completion_paths):
        raise ValueError("Task 5 CSV manifest has incomplete frozen-selection sidecars.")

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if not isinstance(frozen, dict):
        raise ValueError("Task 5 frozen_selection.json must be a JSON object.")
    frozen_seeds = frozen.get("seeds")
    expected_seeds = [entry["seed"] for entry in entries]
    if (frozen.get("mode") != scope or not isinstance(frozen_seeds, list)
            or sorted(frozen_seeds) != sorted(expected_seeds)):
        raise ValueError("Task 5 frozen selection does not match the CSV manifest scope/seeds.")
    frozen_hash = sha256_file(frozen_path)

    fields = (
        "seed", "run_id", "status", "scope", "model_name", "data_release",
        "release_sha256", "manifest_sha256", "config_sha256", "checkpoint_id",
        "checkpoint_sha256", "predictions_sha256",
    )
    for row, completion_path in zip(rows, completion_paths):
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        if not isinstance(completion, dict) or completion.get("frozen_selection_sha256") != frozen_hash:
            raise ValueError(
                f"Task 5 frozen-selection hash mismatch in {completion_path.name}."
            )
        summary = completion.get("summary")
        if not isinstance(summary, dict):
            raise ValueError(f"Task 5 completion record {completion_path.name} has no summary.")
        for field in fields:
            expected = str(row.get(field, "")).strip()
            actual = str(summary.get(field, "")).strip()
            if actual != expected:
                raise ValueError(
                    f"Task 5 completion record {completion_path.name} disagrees on {field}."
                )

    rule = frozen.get("selection_rule")
    if not isinstance(rule, str):
        return None
    rule = rule.casefold()
    selected = [
        split for split in ("train", "validation", "calibration", "id_test", "shift_test")
        if re.search(rf"\b{re.escape(split)}\b", rule)
    ]
    return selected or None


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
        "exploratory",
        "synthetic_fixture_only_not_real_ABIDE_results",
    }
    if not isinstance(scope, str) or scope not in allowed_scopes:
        raise ValueError(
            "Task 5 run manifest must declare scope as 'production', 'exploratory' or the "
            "canonical synthetic-fixture scope."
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
    elif scope == "exploratory":
        protocol = release_manifest.get("protocol", {})
        site_shift = protocol.get("site_shift") if isinstance(protocol, dict) else None
        gate = protocol.get("gate") if isinstance(protocol, dict) else None
        if (status != "NONFINAL" or release_manifest["kind"] != "abide"
                or not isinstance(site_shift, dict)
                or not isinstance(site_shift.get("site_id"), str)
                or not site_shift["site_id"].strip()
                or not isinstance(gate, dict)):
            raise ValueError(
                "Exploratory analysis requires a NONFINAL ABIDE release with a frozen site-shift rule."
            )
        if "post_qc_gate_failures" not in release_manifest["qc"]:
            raise ValueError("Exploratory Task 4 release is missing post-QC gate results.")
        if release_manifest["qc"]["post_qc_gate_failures"]:
            raise ValueError("Exploratory Task 4 release records failed post-QC gates.")
        gate_fields = ("shift_min_per_class", "id_min_per_class")
        if any(type(gate.get(key)) is not int or gate[key] <= 0 for key in gate_fields):
            raise ValueError("Exploratory site release needs positive shift and ID sample-size gates.")
        held_out_site = manifest["site_id"].astype(str).eq(site_shift["site_id"]).to_numpy()
        shift_rows = manifest["split"].astype(str).eq("shift_test").to_numpy()
        if not np.array_equal(held_out_site, shift_rows):
            raise ValueError("Exploratory split manifest does not match its held-out site rule.")
        for diagnosis in DIAGNOSIS_TO_LABEL:
            diagnosis_rows = manifest["diagnosis"].astype(str).eq(diagnosis).to_numpy()
            shift_count = int((shift_rows & diagnosis_rows).sum())
            id_count = int((~shift_rows & diagnosis_rows).sum())
            if shift_count < gate["shift_min_per_class"] or id_count < gate["id_min_per_class"]:
                raise ValueError("Exploratory split manifest fails its declared site sample-size gates.")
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
    if scope == "exploratory":
        protocol_flags.append(
            "Exploratory analysis uses a NONFINAL ABIDE Task 4 site release without formal Pair A/B/C acceptance."
        )
    release_provenance = release_manifest.get("provenance", {})
    if isinstance(release_provenance, dict):
        if release_provenance.get("post_hoc_site_selection") is True:
            protocol_flags.append(
                "The site holdout is post-hoc because the held-out site appeared in the earlier age-split experiment; interpret results as exploratory."
            )
        source_age_design = release_provenance.get("source_age_design")
        if isinstance(source_age_design, str) and source_age_design:
            protocol_flags.append(
                "The site analysis inherits the source connectivity release's age restriction "
                f"({source_age_design}); it does not cover participants omitted from that release."
            )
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
