import csv
import hashlib
import json

import numpy as np
import pytest

from src.release_validation import (
    CLASS_ORDER, FIELDS, MANIFEST_NAME, SPLITS, sha256_file,
    validate_release, write_release_manifest,
)


def make_release(directory):
    directory.mkdir()
    rows = [{"subject_id": f"00{split_index}{index}", "site_id": f"SITE_{index % 2}",
             "age": "11" if split == "shift_test" else "16", "diagnosis": CLASS_ORDER[index % 2],
             "split": split} for split_index, split in enumerate(SPLITS) for index in range(4)]
    X = np.zeros((len(rows), 1, 116, 116), dtype=np.float32)
    for index in range(len(rows)):
        X[index, 0, 0, 1] = X[index, 0, 1, 0] = index / 100
    # Opposite archive order proves identity alignment rather than positional matching.
    np.savez(directory / "connectivity.npz", X=X[::-1],
             y=np.array([index % 2 for index in range(len(rows))], dtype=np.int64)[::-1],
             subject_id=np.array([row["subject_id"] for row in rows])[::-1])
    with (directory / "split_manifest_v1.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows, X


@pytest.fixture
def protocol():
    return {"age_shift": {"shift_max_age_exclusive": 12, "id_min_age": 12, "id_max_age": 25},
            "gate": {"shift_min_per_class": 2, "id_min_per_class": 8,
                     "shift_min_sites_per_class": 1, "min_overlapping_sites": 1}}


@pytest.fixture
def acceptance():
    return {"record": "TEST_ONLY_DECISION", "date": "2026-11-24",
            "pair_a": "test A", "pair_b": "test B", "pair_c": "test C"}


def test_nonfinal_intake_preserves_ids_and_matches_model_fingerprint(tmp_path):
    rows, X = make_release(tmp_path / "release")
    info = write_release_manifest(tmp_path / "release", "fixture_v1")
    assert info["status"] == "NONFINAL"
    assert info["split_subject_ids"]["train"] == [row["subject_id"] for row in rows[:4]]
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(X).tobytes())
    digest.update(np.array([index % 2 for index in range(len(rows))], dtype=np.int64).tobytes())
    digest.update(json.dumps({"metadata": rows, "release": "fixture_v1", "missing_metadata": {}},
                            sort_keys=True, separators=(",", ":")).encode())
    assert info["data_fingerprint"] == digest.hexdigest()
    assert validate_release(tmp_path / "release", expected_release_sha256=info["release_sha256"],
                            expected_manifest_sha256=info["manifest_sha256"]) == info
    with pytest.raises(ValueError, match="ACCEPTED"):
        validate_release(tmp_path / "release", require_accepted=True)
    with pytest.raises(FileExistsError):
        write_release_manifest(tmp_path / "release", "fixture_v1")


def test_hash_mismatches_stop_intake(tmp_path):
    directory = tmp_path / "release"
    make_release(directory)
    write_release_manifest(directory, "fixture_v1")
    with pytest.raises(ValueError, match="Frozen release SHA-256 mismatch"):
        validate_release(directory, expected_release_sha256="0" * 64)
    with (directory / "split_manifest_v1.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="artifact SHA-256 mismatch"):
        validate_release(directory)


@pytest.mark.parametrize("fault", ["reversed_labels", "duplicate_id", "nonfinite", "diagonal", "asymmetric"])
def test_invalid_arrays_never_get_sealed(tmp_path, fault):
    directory = tmp_path / "release"
    make_release(directory)
    path = directory / "connectivity.npz"
    with np.load(path) as stored:
        arrays = dict(stored)
    if fault == "reversed_labels":
        arrays["y"] = 1 - arrays["y"]
    elif fault == "duplicate_id":
        arrays["subject_id"][0] = arrays["subject_id"][1]
    elif fault == "nonfinite":
        arrays["X"][0, 0, 1, 2] = np.nan
    elif fault == "diagonal":
        arrays["X"][0, 0, 1, 1] = 1e-8
    else:
        arrays["X"][0, 0, 1, 2] = 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        write_release_manifest(directory, "fixture_v1")
    assert not (directory / MANIFEST_NAME).exists()


def test_accepted_release_requires_real_kind_complete_protocol_and_signoff(tmp_path, protocol, acceptance):
    directory = tmp_path / "release"
    make_release(directory)
    with pytest.raises(ValueError, match="real data require"):
        write_release_manifest(directory, "fixture", acceptance=acceptance, protocol=protocol)
    with pytest.raises(ValueError, match="sample-size gates"):
        write_release_manifest(directory, "fixture", kind="abide", acceptance=acceptance,
                               protocol={"age_shift": protocol["age_shift"], "gate": {"x": 1}})
    info = write_release_manifest(directory, "fixture", kind="abide", acceptance=acceptance, protocol=protocol)
    assert validate_release(directory, require_accepted=True) == info
    assert info["status"] == "ACCEPTED"


def test_post_qc_gate_failure_blocks_acceptance_but_is_reported_for_pilot(tmp_path, protocol, acceptance):
    directory = tmp_path / "release"
    make_release(directory)
    protocol["gate"]["shift_min_per_class"] = 25
    with pytest.raises(ValueError, match="Post-QC"):
        write_release_manifest(directory, "fixture", kind="abide", acceptance=acceptance, protocol=protocol)
    info = write_release_manifest(directory, "fixture", kind="abide", protocol=protocol)
    assert info["post_qc_gate_failures"] == ["shift_min_per_class:TD", "shift_min_per_class:ASD"]


def test_age_predicate_and_artifact_paths_are_enforced(tmp_path, protocol):
    directory = tmp_path / "release"
    make_release(directory)
    protocol["age_shift"]["shift_max_age_exclusive"] = 10
    with pytest.raises(ValueError, match="age-shift predicate"):
        write_release_manifest(directory, "fixture", protocol=protocol)
    write_release_manifest(directory, "fixture")
    manifest = directory / MANIFEST_NAME
    payload = json.loads(manifest.read_text())
    payload["artifacts"]["../outside.txt"] = "0" * 64
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="local basenames"):
        validate_release(directory)


def test_accepted_site_release_enforces_site_predicate_without_age_restrictions(tmp_path, acceptance):
    directory = tmp_path / "release"
    rows, _ = make_release(directory)
    for row in rows:
        row["site_id"] = "NYU" if row["split"] == "shift_test" else "OTHER"
        row["age"] = "32" if row["split"] == "shift_test" else "7"
    with (directory / "split_manifest_v1.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    protocol = {"site_shift": {"site_id": "NYU"},
                "gate": {"shift_min_per_class": 2, "id_min_per_class": 8}}

    info = write_release_manifest(directory, "site_fixture", kind="abide", protocol=protocol,
                                  acceptance=acceptance)
    assert info["status"] == "ACCEPTED"
    assert not info["post_qc_gate_failures"]
    assert validate_release(directory, require_accepted=True) == info


def test_site_release_rejects_held_out_site_in_id_split(tmp_path):
    directory = tmp_path / "release"
    rows, _ = make_release(directory)
    rows[0]["site_id"] = "NYU"  # first participant is assigned to train
    with (directory / "split_manifest_v1.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    protocol = {"site_shift": {"site_id": "NYU"},
                "gate": {"shift_min_per_class": 2, "id_min_per_class": 8}}
    with pytest.raises(ValueError, match="held-out-site predicate"):
        write_release_manifest(directory, "site_fixture", protocol=protocol)
