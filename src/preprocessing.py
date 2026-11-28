"""Build paired age-shift connectivity releases from the Task 1 audit."""

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from src.audit_abide import assign_roles
from src.release_validation import sha256_file, write_release_manifest

ROOT = Path(__file__).resolve().parents[1]
ID_SPLITS = ("train", "validation", "calibration", "id_test")
SPLITS = (*ID_SPLITS, "shift_test")
LABELS = {0: "TD", 1: "ASD"}
MANIFEST_FIELDS = ["subject_id", "site_id", "age", "diagnosis", "split"]
N_ROIS = 116
CLIP_EPSILON = 1e-7


def connectivity(timeseries):
    """Return a Fisher-z matrix and the zero-based indices of its flat ROIs."""
    if timeseries.ndim != 2 or timeseries.shape[1] != N_ROIS or len(timeseries) < 2:
        raise ValueError(f"Expected at least two time points with {N_ROIS} ROIs")
    if not np.isfinite(timeseries).all():
        raise ValueError("ROI time series contains nonfinite values")

    flat = (timeseries == timeseries[0]).all(axis=0)
    varying = np.flatnonzero(~flat)
    matrix = np.zeros((N_ROIS, N_ROIS), dtype=np.float32)
    if len(varying) >= 2:
        correlation = np.corrcoef(timeseries[:, varying], rowvar=False)
        if not np.isfinite(correlation).all():
            raise ValueError("Nonfinite correlation between varying ROIs")
        correlation = (correlation + correlation.T) / 2
        z = np.arctanh(np.clip(correlation, -1 + CLIP_EPSILON, 1 - CLIP_EPSILON))
        np.fill_diagonal(z, 0)
        matrix[np.ix_(varying, varying)] = z
    return matrix, np.flatnonzero(flat)


def assign_splits(audit, spec, rules):
    """Freeze one diagnosis-stratified assignment before filtering silent ROIs."""
    shift = spec["shift"]
    if shift["type"] == "age":
        candidate = next(
            (rule for rule in rules["age_shift"]["candidates"] if rule["name"] == shift.get("candidate")),
            None,
        )
        if candidate is None:
            raise ValueError("Expected an age-shift candidate from the split specification")
        expected_rules = (
            f"AGE_AT_SCAN < {candidate['shift_max_age_exclusive']}",
            f"{candidate['id_min_age']} <= AGE_AT_SCAN <= {candidate['id_max_age']}",
        )
        if (shift["rule"], shift["id_rule"]) != expected_rules:
            raise ValueError("The shift specification disagrees with the age candidate rules")
        selected = {"type": "age", **candidate}
    elif shift["type"] == "site":
        site_id = str(shift.get("site_id", "")).strip()
        expected_rules = (f"SITE_ID == '{site_id}'", f"SITE_ID != '{site_id}'")
        if not site_id or (shift["rule"], shift["id_rule"]) != expected_rules:
            raise ValueError("The site-shift specification must identify one site with matching rules")
        selected = {"type": "site", "site_id": site_id}
    else:
        raise ValueError(f"Unsupported shift type: {shift['type']}")
    if spec["labels"]["project_labels"] != LABELS:
        raise ValueError("Expected the project diagnosis mapping 0=TD, 1=ASD")

    split_spec = spec["id_split"]
    fractions = split_spec["fractions"]
    if set(fractions) != set(ID_SPLITS) or split_spec["stratify_by"] != "diagnosis":
        raise ValueError("ID split fractions must cover the four ID splits and stratify by diagnosis")
    weights = np.array([fractions[split] for split in ID_SPLITS], dtype=float)
    if not np.isfinite(weights).all() or (weights <= 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("ID split fractions must be positive and sum to one")
    weights /= weights.sum()

    if not pd.api.types.is_bool_dtype(audit["eligible_base"]):
        raise ValueError("The audit must have a boolean eligible_base column")
    eligible = audit.loc[audit["eligible_base"]].copy()
    eligible["age"] = pd.to_numeric(eligible["age"], errors="raise")
    eligible["diagnosis"] = pd.to_numeric(eligible["diagnosis"], errors="raise")
    if not np.isfinite(eligible["age"]).all() or (eligible["age"] < 0).any():
        raise ValueError("Eligible participants need a finite, nonnegative age")
    if not eligible["diagnosis"].isin(LABELS).all():
        raise ValueError("Eligible participants need diagnosis 0 or 1")
    if not eligible["subject_id"].is_unique or eligible["subject_id"].str.strip().eq("").any():
        raise ValueError("Eligible participants need unique, nonempty subject IDs")
    if eligible["site_id"].str.strip().eq("").any():
        raise ValueError("Eligible participants need a site ID")
    if selected["type"] == "site" and not eligible["site_id"].eq(selected["site_id"]).any():
        raise ValueError(f"The held-out site {selected['site_id']!r} has no eligible participants")

    roles = assign_roles(eligible, selected)
    if not roles.eq(eligible["cohort_role"]).all():
        raise ValueError("The audit's cohort roles disagree with the selected shift design")
    cohort = eligible.loc[roles.isin(["id_pool", "shift_test"])].sort_values("subject_id")
    cohort["split"] = "shift_test"
    rng = np.random.default_rng(split_spec["seed"])
    for label in LABELS:
        id_rows = cohort.index[(roles.loc[cohort.index] == "id_pool") & (cohort["diagnosis"] == label)]
        indices = rng.permutation(id_rows)
        quotas = len(indices) * weights
        counts = np.floor(quotas).astype(int)
        remainder = len(indices) - counts.sum()
        counts[np.argsort(-(quotas - counts), kind="stable")[:remainder]] += 1
        cohort.loc[indices, "split"] = np.repeat(ID_SPLITS, counts)
    return cohort.reset_index(drop=True)


def write_variant(staged, destination, name, cohort, matrices, included, exclusions):
    frame = cohort.loc[included, MANIFEST_FIELDS].copy()
    counts = frame.groupby(["split", "diagnosis"]).size()
    if set(frame["split"]) != set(SPLITS) or any(
        (split, label) not in counts.index for split in ("train", "validation") for label in LABELS
    ):
        raise ValueError(f"{name} needs all five splits and both diagnoses in train and validation")
    labels = frame["diagnosis"].to_numpy(dtype=np.int64)
    frame["diagnosis"] = frame["diagnosis"].map(LABELS)
    directory = staged / name
    directory.mkdir()
    np.savez_compressed(
        directory / "connectivity.npz",
        X=matrices[included],
        y=labels,
        subject_id=frame["subject_id"].to_numpy(dtype=str),
    )
    frame.to_csv(directory / "split_manifest_v1.csv", index=False)
    exclusions.to_csv(directory / "exclusions_v1.csv", index=False)

    final_dir = destination / name
    release_id = f"{destination.name}_{name}"
    config = {
        "extends": os.path.relpath(ROOT / "configs/cnn_v1.yaml", final_dir),
        "experiment_id": release_id,
        "data": {
            "source": "npz",
            "release": release_id,
            "npz_path": os.path.relpath(final_dir / "connectivity.npz"),
            "manifest_path": os.path.relpath(final_dir / "split_manifest_v1.csv"),
        },
    }
    (directory / "train.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return frame.groupby(["split", "diagnosis"]).size().rename("count").reset_index().to_dict("records")


def build_releases(audit_path, raw_dir, split_spec_path, shift_rules_path, output_dir, exclude_scope,
                   acceptance_record=None):
    if exclude_scope not in ("all", "train"):
        raise ValueError("Exclusion scope must be 'all' or 'train'")
    acceptance = None
    if acceptance_record is not None:
        acceptance = json.loads(Path(acceptance_record).read_text(encoding="utf-8"))
        if not isinstance(acceptance, dict) or set(acceptance) != {"keep", "exclude"}:
            raise ValueError("Acceptance JSON requires separate keep and exclude sign-off records")
        if any(not isinstance(record, dict) or not record for record in acceptance.values()):
            raise ValueError("Both variants require nonempty external acceptance records")
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Release directory already exists: {output_dir}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", output_dir.name):
        raise ValueError("The release directory name must be a filename-safe identifier")

    inputs = {
        "audit": audit_path.read_bytes(),
        "split_spec": split_spec_path.read_bytes(),
        "shift_rules": shift_rules_path.read_bytes(),
        "source_config": (ROOT / "configs/data_source_v1.yaml").read_bytes(),
        "preprocess_config": (ROOT / "configs/preprocess_config_v1.yaml").read_bytes(),
    }
    preprocessing = yaml.safe_load(inputs["preprocess_config"])
    if (preprocessing["n_rois"] != N_ROIS
            or preprocessing["connectivity"]["clip_epsilon"] != CLIP_EPSILON
            or preprocessing["connectivity"]["dtype"] != "float32"
            or preprocessing["connectivity"]["diagonal"] != "zero"
            or preprocessing["cross_subject_transform"] is not None):
        raise ValueError("Preprocessing configuration disagrees with the versioned producer")
    audit = pd.read_csv(
        BytesIO(inputs["audit"]),
        dtype={"subject_id": "string", "site_id": "string", "roi_path": "string"},
        keep_default_na=False,
    )
    split_spec = yaml.safe_load(inputs["split_spec"])
    shift_rules = yaml.safe_load(inputs["shift_rules"])
    cohort = assign_splits(audit, split_spec, shift_rules)
    if cohort.empty:
        raise ValueError("The audit contains no eligible participants within the selected shift design")

    raw_dir = raw_dir.resolve()
    matrices = np.empty((len(cohort), 1, N_ROIS, N_ROIS), dtype=np.float32)
    flat_indices = []
    source_records = []
    for i, row in enumerate(cohort.itertuples(index=False)):
        path = (raw_dir / row.roi_path).resolve()
        if not path.is_relative_to(raw_dir):
            raise ValueError(f"ROI path for subject {row.subject_id} is outside the raw data directory")
        try:
            raw_bytes = path.read_bytes()
            timeseries = np.loadtxt(BytesIO(raw_bytes), ndmin=2)
            matrices[i, 0], flat = connectivity(timeseries)
        except (OSError, ValueError) as error:
            raise ValueError(f"Could not process ROI data for subject {row.subject_id}: {error}") from error
        flat_indices.append(flat)
        source_records.append({"subject_id": row.subject_id, "roi_path": row.roi_path,
                               "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                               "n_timepoints": timeseries.shape[0], "n_rois": timeseries.shape[1]})

    label_mapping_verified = "dx_group_source" in cohort.columns
    if label_mapping_verified:
        mapped = pd.to_numeric(cohort["dx_group_source"], errors="raise").map({2: 0, 1: 1})
        if mapped.isna().any() or not mapped.eq(cohort["diagnosis"]).all():
            raise ValueError("Audit source DX_GROUP does not match the frozen TD/ASD mapping")
    if acceptance is not None and not label_mapping_verified:
        raise ValueError("Accepted release requires dx_group_source evidence in the source audit")

    has_flat = np.array([len(indices) > 0 for indices in flat_indices])
    drop = has_flat if exclude_scope == "all" else has_flat & cohort["split"].eq("train").to_numpy()
    qc = cohort[["subject_id", "site_id", "split"]].copy()
    qc["n_flat_rois"] = [len(indices) for indices in flat_indices]
    qc["flat_roi_indices_one_based"] = [" ".join(str(index + 1) for index in indices) for indices in flat_indices]
    qc["excluded_in_exclude_release"] = drop
    exclusions = audit.loc[~audit["eligible_base"], ["subject_id", "exclusion_reason"]]
    outside_design = audit["eligible_base"] & audit["cohort_role"].eq("outside_design")
    outside_reason = "OUTSIDE_AGE_DESIGN" if split_spec["shift"]["type"] == "age" else "OUTSIDE_SITE_DESIGN"
    exclusions = pd.concat([
        exclusions,
        audit.loc[outside_design, ["subject_id"]].assign(exclusion_reason=outside_reason),
    ], ignore_index=True)
    silent_exclusions = cohort.loc[drop, ["subject_id"]].assign(exclusion_reason="FLAT_ROI")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temp:
        staged = Path(temp) / "release"
        staged.mkdir()
        counts = {
            "keep": write_variant(
                staged, output_dir, "keep", cohort, matrices, np.ones(len(cohort), dtype=bool), exclusions,
            ),
            "exclude": write_variant(
                staged, output_dir, "exclude", cohort, matrices, ~drop,
                pd.concat([exclusions, silent_exclusions], ignore_index=True),
            ),
        }
        qc.to_csv(staged / "roi_qc_v1.csv", index=False)
        source_inventory = pd.DataFrame(source_records)
        source_inventory.to_csv(staged / "source_inventory_v1.csv", index=False)
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            git_commit = None
        info = {
            "version": 1,
            "atlas": "AAL",
            "rois": N_ROIS,
            "transform": "Pearson correlation, clipped Fisher z, zero diagonal",
            "clip_epsilon": CLIP_EPSILON,
            "flat_roi_policy": "Fill rows and columns involving a constant ROI with zero",
            "exclude_scope": exclude_scope,
            "id_split": split_spec["id_split"],
            "id_allocation": "Sort IDs, permute by diagnosis with the split seed, allocate by largest remainder",
            "shift": split_spec["shift"],
            "input_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in inputs.items()},
            "participants_with_flat_rois": int(has_flat.sum()),
            "participants_excluded_for_flat_rois": int(drop.sum()),
            "split_class_counts": counts,
            "status": "ACCEPTED" if acceptance is not None else "NONFINAL",
            "label_mapping_verified_against_source": label_mapping_verified,
            "git_commit": git_commit,
            "software": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "pyyaml": yaml.__version__},
            "implementation_sha256": {"preprocessing.py": sha256_file(Path(__file__)),
                                       "release_validation.py": sha256_file(ROOT / "src/release_validation.py")},
        }
        (staged / "release_info_v1.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        if split_spec["shift"]["type"] == "age":
            age_rule = next(rule for rule in shift_rules["age_shift"]["candidates"]
                            if rule["name"] == split_spec["shift"]["candidate"])
            protocol = {"age_shift": age_rule, "gate": shift_rules["age_shift"]["gate"]}
        elif split_spec["shift"]["type"] == "site":
            protocol = {
                "site_shift": {"site_id": split_spec["shift"]["site_id"]},
                "gate": shift_rules["site_shift_gate"],
            }
        else:
            raise ValueError(f"Unsupported shift type: {split_spec['shift']['type']}")
        for name in ("keep", "exclude"):
            directory = staged / name
            # Every hashed input needed to inspect this variant travels with it.
            for key, filename in (("source_config", "data_source_v1.yaml"),
                                  ("preprocess_config", "preprocess_config_v1.yaml"),
                                  ("split_spec", "split_spec_v1.yaml"),
                                  ("shift_rules", "shift_rules_v1.yaml")):
                (directory / filename).write_bytes(inputs[key])
            frame = pd.read_csv(directory / "split_manifest_v1.csv", dtype={"subject_id": str})
            frame.groupby(["split", "diagnosis", "site_id"]).size().rename("count").reset_index().to_csv(
                directory / "site_diagnosis_split_counts_v1.csv", index=False,
            )
            frame.groupby(["split", "diagnosis"])["age"].agg(
                ["count", "min", "max", "mean", "median"],
            ).reset_index().to_csv(directory / "age_summary_v1.csv", index=False)
            excluded = pd.read_csv(directory / "exclusions_v1.csv", keep_default_na=False)
            excluded["exclusion_reason"].value_counts().rename_axis("reason").rename("count").reset_index().to_csv(
                directory / "exclusion_reason_counts_v1.csv", index=False,
            )
            source_inventory[source_inventory["subject_id"].isin(frame["subject_id"])].to_csv(
                directory / "source_inventory_v1.csv", index=False,
            )
            qc[qc["subject_id"].isin(frame["subject_id"])].to_csv(directory / "roi_qc_v1.csv", index=False)
            (directory / "release_info_v1.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
            write_release_manifest(
                directory, f"{output_dir.name}_{name}", kind="abide",
                provenance={"input_sha256": info["input_sha256"], "git_commit": git_commit,
                            "software": info["software"], "variant": name,
                            "exclude_scope": exclude_scope,
                            "label_mapping_verified_against_source": label_mapping_verified},
                protocol=protocol,
                acceptance=acceptance[name] if acceptance is not None else None,
            )
        if output_dir.exists():
            raise FileExistsError(f"Release directory already exists: {output_dir}")
        staged.rename(output_dir)
    print(f"Saved {len(cohort)} keep and {int((~drop).sum())} exclude participants to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=Path("data/processed/audit_table_v1.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path(os.environ.get("ABIDE_DATA_DIR") or "data/raw"))
    parser.add_argument("--split-spec", type=Path, default=Path("configs/split_spec_v1.yaml"))
    parser.add_argument("--shift-rules", type=Path, default=Path("configs/shift_rules_v1.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/connectivity_release_v1"))
    parser.add_argument("--exclude-scope", choices=("all", "train"), default="all")
    parser.add_argument("--acceptance-record", type=Path,
                        help="External JSON with keep/exclude dated Pair A/B/C sign-offs; default NONFINAL")
    args = parser.parse_args()
    try:
        build_releases(args.audit, args.raw_dir, args.split_spec, args.shift_rules, args.output_dir,
                       args.exclude_scope, args.acceptance_record)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
