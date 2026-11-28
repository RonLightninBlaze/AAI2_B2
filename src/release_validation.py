"""Checksum and structural intake for immutable Task 4 connectivity releases.

Sealing files records their identity; it does not grant scientific acceptance.
Only externally supplied acceptance records can mark a real release ACCEPTED.
This module needs NumPy, but does not require PyTorch or load a trained model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np


SPLITS = ("train", "validation", "calibration", "id_test", "shift_test")
CLASS_ORDER = ["TD", "ASD"]
FIELDS = ("subject_id", "site_id", "age", "diagnosis", "split")
MANIFEST_NAME = "release_manifest_v1.json"
AGE_GATE_FIELDS = ("shift_min_per_class", "id_min_per_class", "shift_min_sites_per_class", "min_overlapping_sites")
SITE_GATE_FIELDS = ("shift_min_per_class", "id_min_per_class")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_release(directory, release_id, protocol=None):
    with (directory / "split_manifest_v1.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Split manifest requires {FIELDS}")
        rows = [{field: row[field] for field in FIELDS} for row in reader]
    ids = [row["subject_id"] for row in rows]
    if not ids or any(not isinstance(sid, str) or not sid.strip() for sid in ids) or len(set(ids)) != len(ids):
        raise ValueError("Manifest IDs must be nonempty and unique")
    if any(row["split"] not in SPLITS or row["diagnosis"] not in CLASS_ORDER for row in rows):
        raise ValueError("Illegal split or diagnosis; expected 0=TD, 1=ASD")
    if set(row["split"] for row in rows) != set(SPLITS):
        raise ValueError("Release requires all five nonempty splits")
    if any(not isinstance(row["site_id"], str) or not row["site_id"].strip() for row in rows):
        raise ValueError("Every participant needs site_id")
    try:
        ages = np.array([float(row["age"]) for row in rows])
    except (TypeError, ValueError) as error:
        raise ValueError("Every participant needs a numeric age") from error
    if not np.isfinite(ages).all() or np.any(ages < 0):
        raise ValueError("Participant ages must be finite and nonnegative")
    with np.load(directory / "connectivity.npz", allow_pickle=False) as arrays:
        if not {"X", "y", "subject_id"}.issubset(arrays.files):
            raise ValueError("NPZ requires X, y, subject_id")
        X, y, array_ids = arrays["X"], arrays["y"], arrays["subject_id"]
    if array_ids.ndim != 1 or array_ids.dtype.kind not in "US":
        raise ValueError("NPZ subject_id must be a string vector")
    array_ids = [item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in array_ids]
    if len(set(array_ids)) != len(array_ids) or set(array_ids) != set(ids):
        raise ValueError("NPZ and manifest must have identical unique participant IDs")
    if X.dtype != np.float32 or X.shape != (len(ids), 1, 116, 116):
        raise ValueError("X must be float32 [N,1,116,116]")
    if y.shape != (len(ids),) or y.dtype.kind not in "iu" or not np.isin(y, [0, 1]).all():
        raise ValueError("y must be an integer [N] vector with 0=TD, 1=ASD")
    lookup = {sid: index for index, sid in enumerate(array_ids)}
    order = [lookup[sid] for sid in ids]
    X, y = X[order], y[order]
    if any(CLASS_ORDER[int(label)] != row["diagnosis"] for label, row in zip(y, rows)):
        raise ValueError("NPZ labels disagree with manifest diagnoses after joining subject_id")
    if not np.isfinite(X).all():
        raise ValueError("Connectivity contains non-finite values")
    symmetry_error = float(np.max(np.abs(X - X.swapaxes(-1, -2))))
    if symmetry_error > 1e-6:
        raise ValueError("Connectivity must be symmetric within the accepted model tolerance 1e-6")
    if np.any(np.diagonal(X, axis1=-2, axis2=-1) != 0):
        raise ValueError("Connectivity diagonal must be exactly zero")
    split_ids = {split: [row["subject_id"] for row in rows if row["split"] == split] for split in SPLITS}
    counts = {split: {label: sum(row["split"] == split and row["diagnosis"] == label for row in rows)
                      for label in CLASS_ORDER} for split in SPLITS}
    if any(counts[split][label] == 0 for split in SPLITS for label in CLASS_ORDER):
        raise ValueError("Every split needs both diagnoses for the declared evaluation")
    gate_failures = []
    protocol = protocol or {}
    if not isinstance(protocol, dict):
        raise ValueError("Release protocol must be an object")
    age_rule = protocol.get("age_shift")
    site_rule = protocol.get("site_shift")
    if age_rule and site_rule:
        raise ValueError("Release protocol cannot combine age and site shift rules")
    gate = protocol.get("gate", {})
    if not isinstance(gate, dict):
        raise ValueError("Release protocol gate must be an object")
    if age_rule:
        for row, age in zip(rows, ages):
            if row["split"] == "shift_test":
                valid = age < age_rule["shift_max_age_exclusive"]
            else:
                valid = age_rule["id_min_age"] <= age <= age_rule["id_max_age"]
            if not valid:
                raise ValueError("Participant split violates the frozen age-shift predicate")
        for label in CLASS_ORDER:
            if counts["shift_test"][label] < gate.get("shift_min_per_class", 0):
                gate_failures.append(f"shift_min_per_class:{label}")
            if sum(counts[split][label] for split in SPLITS[:-1]) < gate.get("id_min_per_class", 0):
                gate_failures.append(f"id_min_per_class:{label}")
            sites = {row["site_id"] for row in rows if row["split"] == "shift_test" and row["diagnosis"] == label}
            if len(sites) < gate.get("shift_min_sites_per_class", 0):
                gate_failures.append(f"shift_min_sites_per_class:{label}")
        shift_sites = {row["site_id"] for row in rows if row["split"] == "shift_test"}
        id_sites = {row["site_id"] for row in rows if row["split"] != "shift_test"}
        if len(shift_sites & id_sites) < gate.get("min_overlapping_sites", 0):
            gate_failures.append("min_overlapping_sites")
    elif site_rule:
        site_id = site_rule.get("site_id") if isinstance(site_rule, dict) else None
        if not isinstance(site_id, str) or not site_id.strip():
            raise ValueError("Site-shift protocol requires a nonempty held-out site_id")
        for row in rows:
            is_held_out_site = row["site_id"] == site_id
            if (row["split"] == "shift_test") != is_held_out_site:
                raise ValueError("Participant split violates the frozen held-out-site predicate")
        for label in CLASS_ORDER:
            if counts["shift_test"][label] < gate.get("shift_min_per_class", 0):
                gate_failures.append(f"shift_min_per_class:{label}")
            if sum(counts[split][label] for split in SPLITS[:-1]) < gate.get("id_min_per_class", 0):
                gate_failures.append(f"id_min_per_class:{label}")
    # Match model.data.ConnectivityBundle.fingerprint without importing PyTorch.
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(X).tobytes())
    digest.update(np.asarray(y, dtype=np.int64).tobytes())
    digest.update(json.dumps({"metadata": rows, "release": release_id, "missing_metadata": {}},
                             sort_keys=True, separators=(",", ":")).encode())
    return {"data_fingerprint": digest.hexdigest(), "participants": len(ids),
            "split_subject_ids": split_ids, "split_class_counts": counts,
            "post_qc_gate_failures": gate_failures,
            "matrix_qc": {"min": float(X.min()), "max": float(X.max()),
                          "nonfinite_count": 0, "max_symmetry_error": symmetry_error,
                          "nonzero_diagonal_count": 0}}


def _acceptance_valid(acceptance):
    return (isinstance(acceptance, dict)
            and all(isinstance(acceptance.get(key), str) and acceptance[key].strip()
                    for key in ("record", "date", "pair_a", "pair_b", "pair_c")))


def _production_protocol_valid(protocol):
    if not isinstance(protocol, dict):
        return False
    gate = protocol.get("gate", {})
    if not isinstance(gate, dict) or ("age_shift" in protocol) == ("site_shift" in protocol):
        return False
    if "age_shift" in protocol:
        rule = protocol["age_shift"]
        if not isinstance(rule, dict):
            return False
        if not all(isinstance(gate.get(key), int) and not isinstance(gate[key], bool)
                   and gate[key] > 0 for key in AGE_GATE_FIELDS):
            return False
        keys = ("shift_max_age_exclusive", "id_min_age", "id_max_age")
        if not all(isinstance(rule.get(key), (int, float)) and not isinstance(rule[key], bool)
                   and np.isfinite(rule[key]) for key in keys):
            return False
        return 0 < rule["shift_max_age_exclusive"] == rule["id_min_age"] <= rule["id_max_age"]
    rule = protocol["site_shift"]
    if not isinstance(rule, dict) or not isinstance(rule.get("site_id"), str) or not rule["site_id"].strip():
        return False
    return all(isinstance(gate.get(key), int) and not isinstance(gate[key], bool)
               and gate[key] > 0 for key in SITE_GATE_FIELDS)


def write_release_manifest(release_dir, release_id, *, kind="synthetic", provenance=None,
                           protocol=None, acceptance=None):
    """Seal an existing release once; acceptance must come from the project team.

    ``kind`` is ``synthetic`` or ``abide``. Without acceptance, status is NONFINAL.
    Real ACCEPTED releases need a frozen age- or site-shift predicate and passing post-QC gates.
    Returns the same intake record as :func:`validate_release`.
    """
    directory = Path(release_dir)
    target = directory / MANIFEST_NAME
    if target.exists():
        raise FileExistsError(f"Release manifest already exists: {target}")
    if not isinstance(release_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", release_id):
        raise ValueError("release_id must be a nonempty filename-safe identifier")
    if kind not in ("synthetic", "abide"):
        raise ValueError("kind must be synthetic or abide")
    inspection = _read_release(directory, release_id, protocol)
    if acceptance is not None:
        if kind != "abide" or not _acceptance_valid(acceptance):
            raise ValueError("Accepted real data require dated Pair A/B/C sign-off and a decision record")
        if not _production_protocol_valid(protocol):
            raise ValueError("Accepted real data require a frozen shift rule and valid sample-size gates")
        if inspection["post_qc_gate_failures"]:
            raise ValueError("Post-QC sample-size/site gates failed; cannot accept this release")
    artifacts = {path.name: sha256_file(path) for path in sorted(directory.iterdir()) if path.is_file()}
    payload = {"schema_version": 1, "release_id": release_id, "kind": kind,
               "status": "ACCEPTED" if acceptance else "NONFINAL", "class_order": CLASS_ORDER,
               "artifacts": artifacts, "provenance": provenance or {}, "protocol": protocol or {},
               "acceptance": acceptance, "qc": {key: value for key, value in inspection.items()
                                                  if key != "split_subject_ids"}}
    with target.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return validate_release(directory)


def validate_release(release_dir, *, expected_release_sha256=None, expected_manifest_sha256=None,
                     require_accepted=False):
    """Verify hashes and ID-aligned arrays without changing files or fitting anything."""
    directory = Path(release_dir)
    manifest_path = directory / MANIFEST_NAME
    release_hash = sha256_file(manifest_path)
    manifest_hash = sha256_file(directory / "split_manifest_v1.csv")
    for actual, expected, name in ((release_hash, expected_release_sha256, "release"),
                                   (manifest_hash, expected_manifest_sha256, "split manifest")):
        if expected is not None and actual != expected:
            raise ValueError(f"Frozen {name} SHA-256 mismatch")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("class_order") != CLASS_ORDER:
        raise ValueError("Unsupported release schema or class order")
    if payload.get("kind") not in ("abide", "synthetic") or payload.get("status") not in ("ACCEPTED", "NONFINAL"):
        raise ValueError("Unknown release kind or status")
    artifacts = payload.get("artifacts", {})
    if not {"connectivity.npz", "split_manifest_v1.csv"}.issubset(artifacts):
        raise ValueError("Release manifest must hash the NPZ and split manifest")
    for name, expected in artifacts.items():
        if not isinstance(name, str) or Path(name).name != name or name in (".", "..", MANIFEST_NAME):
            raise ValueError("Release artifact names must be local basenames")
        path = directory / name
        if path.is_symlink() or not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Release artifact SHA-256 mismatch: {name}")
    inspection = _read_release(directory, payload["release_id"], payload.get("protocol"))
    if payload.get("qc") != {key: value for key, value in inspection.items() if key != "split_subject_ids"}:
        raise ValueError("Release QC/fingerprint metadata disagrees with actual files")
    if require_accepted or payload["status"] == "ACCEPTED":
        if payload["status"] != "ACCEPTED" or payload["kind"] != "abide" or not _acceptance_valid(payload.get("acceptance")):
            raise ValueError("Production requires an ACCEPTED real Task 4 release with Pair A/B/C sign-off")
        protocol = payload.get("protocol", {})
        if not _production_protocol_valid(protocol) or inspection["post_qc_gate_failures"]:
            raise ValueError("Production requires frozen shift rules and passing post-QC gates")
    return {"release_id": payload["release_id"], "release_sha256": release_hash,
            "manifest_sha256": manifest_hash, "npz_sha256": artifacts["connectivity.npz"],
            "status": payload["status"], "kind": payload["kind"], **inspection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_dir", type=Path)
    parser.add_argument("--expected-release-sha256")
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--require-accepted", action="store_true")
    args = parser.parse_args()
    result = validate_release(args.release_dir, expected_release_sha256=args.expected_release_sha256,
                              expected_manifest_sha256=args.expected_manifest_sha256,
                              require_accepted=args.require_accepted)
    # IDs remain available to programmatic consumers; CLI emits aggregate evidence only.
    print(json.dumps({key: value for key, value in result.items() if key != "split_subject_ids"}, indent=2))


if __name__ == "__main__":
    main()
