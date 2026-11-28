"""Repartition the trusted A1 connectivity release for a NYU site holdout.

This path needs the existing Task 4 connectivity matrices, not the original ROI
time series. It necessarily inherits the source release's A1 age restriction.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import pandas as pd
import yaml

from scripts.brainnetcnn_colab import REFERENCE_SHA256, staged_release, verify_submission
from src.preprocessing import MANIFEST_FIELDS, assign_splits, write_variant
from src.release_validation import sha256_file, write_release_manifest

ROOT = Path(__file__).resolve().parents[1]
DIAGNOSIS_TO_LABEL = {"TD": 0, "ASD": 1}


def _read_variant(directory: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    frame = pd.read_csv(
        directory / "split_manifest_v1.csv",
        dtype={"subject_id": "string", "site_id": "string"},
        keep_default_na=False,
    )
    if not set(MANIFEST_FIELDS).issubset(frame.columns):
        raise ValueError(f"Source split manifest must include {MANIFEST_FIELDS}")
    if frame["subject_id"].duplicated().any():
        raise ValueError("Source manifest contains duplicate subject IDs")
    if not frame["diagnosis"].isin(DIAGNOSIS_TO_LABEL).all():
        raise ValueError("Source diagnosis must be TD or ASD")
    with np.load(directory / "connectivity.npz", allow_pickle=False) as bundle:
        X, y, ids = bundle["X"], bundle["y"], bundle["subject_id"]
    if ids.ndim != 1 or ids.dtype.kind not in "US":
        raise ValueError("Source NPZ subject_id must be a string vector")
    ids = [item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in ids]
    if len(set(ids)) != len(ids) or set(ids) != set(frame["subject_id"].astype(str)):
        raise ValueError("Source NPZ and split manifest participant IDs differ")
    if X.dtype != np.float32 or X.shape != (len(ids), 1, 116, 116):
        raise ValueError("Source X must be float32 [N,1,116,116]")
    if y.shape != (len(ids),) or y.dtype.kind not in "iu" or not np.isin(y, [0, 1]).all():
        raise ValueError("Source y must be an integer vector with labels 0=TD, 1=ASD")
    lookup = {sid: index for index, sid in enumerate(ids)}
    y_by_id = {sid: int(y[index]) for sid, index in lookup.items()}
    expected = {row.subject_id: DIAGNOSIS_TO_LABEL[row.diagnosis]
                for row in frame.itertuples(index=False)}
    if y_by_id != expected:
        raise ValueError("Source NPZ labels disagree with diagnoses after joining by subject_id")
    if not np.isfinite(X).all() or np.max(np.abs(X - X.swapaxes(-1, -2))) > 1e-6:
        raise ValueError("Source connectivity must be finite and symmetric")
    if np.any(np.diagonal(X, axis1=-2, axis2=-1) != 0):
        raise ValueError("Source connectivity diagonal must be zero")
    arrays = {sid: X[index] for sid, index in lookup.items()}
    return frame, arrays


def _load_acceptance(path: Path | None) -> dict | None:
    if path is None:
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) != {"keep", "exclude"}:
        raise ValueError("Acceptance JSON requires separate keep and exclude sign-off records")
    if any(not isinstance(record, dict) or not record for record in value.values()):
        raise ValueError("Both site-release variants require nonempty external acceptance records")
    return value


def build_site_releases(source_root: Path, output_root: Path, split_spec_path: Path,
                        shift_rules_path: Path, acceptance_record: Path | None = None) -> dict:
    """Create paired site-split releases from the checked, precomputed A1 matrices."""
    source_root = Path(source_root).resolve()
    output_root = Path(output_root).resolve()
    split_spec_path, shift_rules_path = Path(split_spec_path), Path(shift_rules_path)
    acceptance = _load_acceptance(acceptance_record)
    if output_root.exists():
        raise FileExistsError(f"Release directory already exists: {output_root}")
    if output_root == source_root or output_root.is_relative_to(source_root) or source_root.is_relative_to(output_root):
        raise ValueError("Source and derived release paths must not contain each other")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", output_root.name):
        raise ValueError("Release directory name must be filename-safe")
    output_root.parent.mkdir(parents=True, exist_ok=True)

    source_reference = verify_submission(source_root)
    split_spec = yaml.safe_load(split_spec_path.read_text(encoding="utf-8"))
    shift_rules = yaml.safe_load(shift_rules_path.read_text(encoding="utf-8"))
    if split_spec["shift"].get("type") != "site" or split_spec["shift"].get("site_id") != "NYU":
        raise ValueError("The split specification must explicitly hold out NYU")
    if not isinstance(shift_rules.get("site_shift_gate"), dict):
        raise ValueError("Site shift rules need a post-QC site_shift_gate")

    with tempfile.TemporaryDirectory(prefix="site-release-source-") as temporary:
        source_cache = Path(temporary) / "verified_source"
        # This rechecks the full trusted inventory and seals each variant locally,
        # allowing the standard release validator to verify all source arrays.
        verified_keep, _ = staged_release(source_root, source_cache, "keep")
        verified_exclude, _ = staged_release(source_root, source_cache, "exclude")
        keep_frame, keep_arrays = _read_variant(verified_keep)
        exclude_frame, exclude_arrays = _read_variant(verified_exclude)

        common_ids = set(exclude_frame["subject_id"].astype(str))
        keep_ids = set(keep_frame["subject_id"].astype(str))
        if not common_ids <= keep_ids:
            raise ValueError("Source exclude participants must be a subset of source keep participants")
        for sid in common_ids:
            if not np.array_equal(keep_arrays[sid], exclude_arrays[sid]):
                raise ValueError(f"Paired source matrices differ for retained subject {sid}")

        cohort = keep_frame.copy()
        cohort["diagnosis"] = cohort["diagnosis"].map(DIAGNOSIS_TO_LABEL).astype(int)
        cohort["eligible_base"] = True
        site_id = split_spec["shift"]["site_id"]
        cohort["cohort_role"] = np.where(cohort["site_id"].eq(site_id), "shift_test", "id_pool")
        cohort["roi_path"] = "PRECOMPUTED_CONNECTIVITY"
        cohort = assign_splits(cohort, split_spec, shift_rules)
        matrices = np.stack([keep_arrays[sid] for sid in cohort["subject_id"].astype(str)])
        assigned = cohort.set_index("subject_id")["split"]
        source_exclusions = {
            "keep": pd.read_csv(verified_keep / "exclusions_v1.csv", keep_default_na=False),
            "exclude": pd.read_csv(verified_exclude / "exclusions_v1.csv", keep_default_na=False),
        }
        included_ids = {
            "keep": keep_ids,
            "exclude": common_ids,
        }

        if set(assigned.index.astype(str)) != keep_ids:
            raise ValueError("Site assignment did not preserve the entire source keep cohort")
        source_qc = pd.read_csv(source_root / "roi_qc_v1.csv", keep_default_na=False)
        original_info = json.loads((source_root / "release_info_v1.json").read_text(encoding="utf-8"))
        ages = pd.to_numeric(keep_frame["age"], errors="raise")
        source_manifest_path = ROOT / "configs" / "pair_a_pr1_release_manifest.json"
        qc_counts = {}
        with tempfile.TemporaryDirectory(prefix=f".{output_root.name}-", dir=output_root.parent) as stage:
            staged = Path(stage) / "release"
            staged.mkdir()
            count_records = {}
            for variant in ("keep", "exclude"):
                mask = cohort["subject_id"].astype(str).isin(included_ids[variant]).to_numpy()
                count_records[variant] = write_variant(
                    staged, output_root, variant, cohort, matrices, mask, source_exclusions[variant],
                )
            qc = source_qc[source_qc["subject_id"].astype(str).isin(keep_ids)].copy()
            qc.to_csv(staged / "roi_qc_v1.csv", index=False)
            site_counts = cohort.groupby(["split", "diagnosis", "site_id"]).size().rename("count").reset_index()
            site_counts.to_csv(staged / "site_diagnosis_split_counts_v1.csv", index=False)
            source_info_path = staged / "source_release_info_v1.json"
            source_info_path.write_text(json.dumps(original_info, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
            shutil.copyfile(source_manifest_path, staged / "source_task4_reference_manifest_v1.json")
            qc_counts = {split: int((cohort["split"] == split).sum()) for split in (
                "train", "validation", "calibration", "id_test", "shift_test")}
            release_info = {
                "version": 1,
                "release_id": output_root.name,
                "status": "ACCEPTED" if acceptance is not None else "NONFINAL",
                "source_release_id": source_reference["release_id"],
                "source_task4_reference_manifest_sha256": REFERENCE_SHA256,
                "source_age_design": "A1; source release contains ages below 12 and ages 12 through 25 only",
                "source_keep_participants": len(keep_frame),
                "source_exclude_participants": len(exclude_frame),
                "source_age_min": float(ages.min()),
                "source_age_max": float(ages.max()),
                "shift": split_spec["shift"],
                "id_split": split_spec["id_split"],
                "connectivity_recomputed": False,
                "split_assignment_shared_across_variants": True,
                "split_class_counts": count_records,
                "status_note": "NYU holdout is post-hoc and restricted to participants in the A1 source release.",
            }
            (staged / "release_info_v1.json").write_text(
                json.dumps(release_info, indent=2, sort_keys=True) + "\n", encoding="utf-8",
            )
            protocol = {
                "site_shift": {"site_id": site_id},
                "gate": shift_rules["site_shift_gate"],
            }
            input_hashes = {
                "split_spec_sha256": sha256_file(split_spec_path),
                "shift_rules_sha256": sha256_file(shift_rules_path),
                "source_reference_sha256": REFERENCE_SHA256,
            }
            for variant in ("keep", "exclude"):
                directory = staged / variant
                source_variant = verified_keep if variant == "keep" else verified_exclude
                for name in ("site_diagnosis_split_counts_v1.csv", "release_info_v1.json",
                             "source_release_info_v1.json", "source_task4_reference_manifest_v1.json"):
                    shutil.copyfile(staged / name, directory / name)
                shutil.copyfile(split_spec_path, directory / "split_spec_v1.yaml")
                shutil.copyfile(shift_rules_path, directory / "shift_rules_v1.yaml")
                variant_ids = set(pd.read_csv(
                    directory / "split_manifest_v1.csv", dtype={"subject_id": str},
                )["subject_id"].astype(str))
                qc[qc["subject_id"].astype(str).isin(variant_ids)].to_csv(
                    directory / "roi_qc_v1.csv", index=False,
                )
                write_release_manifest(
                    directory, f"{output_root.name}_{variant}", kind="abide",
                    provenance={
                        "source_release_id": source_reference["release_id"],
                        "source_task4_reference_manifest_sha256": REFERENCE_SHA256,
                        "source_variant": variant,
                        "source_connectivity_sha256": sha256_file(source_variant / "connectivity.npz"),
                        "source_split_manifest_sha256": sha256_file(source_variant / "split_manifest_v1.csv"),
                        "source_age_design": "A1; ages below 12 and 12 through 25 only",
                        "post_hoc_site_selection": True,
                        "input_sha256": input_hashes,
                    },
                    protocol=protocol,
                    acceptance=acceptance[variant] if acceptance is not None else None,
                )
            if output_root.exists():
                raise FileExistsError(f"Release directory already exists: {output_root}")
            staged.rename(output_root)

    result = {
        "output_dir": str(output_root),
        "status": release_info["status"],
        "source_release_id": source_reference["release_id"],
        "source_participants": len(keep_frame),
        "site_split_counts": qc_counts,
        "age_range": [release_info["source_age_min"], release_info["source_age_max"]],
    }
    for variant in ("keep", "exclude"):
        manifest_path = output_root / variant / "release_manifest_v1.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        result[variant] = {
            "release_sha256": sha256_file(manifest_path),
            "manifest_sha256": manifest["artifacts"]["split_manifest_v1.csv"],
            "post_qc_gate_failures": manifest["qc"]["post_qc_gate_failures"],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-release", type=Path, required=True,
                        help="Verified connectivity_release_v1 folder containing keep/ and exclude/")
    parser.add_argument("--split-spec", type=Path, default=ROOT / "configs/split_spec_site_nyu_v1.yaml")
    parser.add_argument("--shift-rules", type=Path, default=ROOT / "configs/shift_rules_site_nyu_v1.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--acceptance-record", type=Path,
                        help="External JSON with separate keep/exclude site-release sign-offs")
    args = parser.parse_args()
    try:
        result = build_site_releases(
            args.source_release, args.output_dir, args.split_spec, args.shift_rules, args.acceptance_record,
        )
        print(json.dumps(result, indent=2))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
