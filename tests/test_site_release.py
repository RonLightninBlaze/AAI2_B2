import csv
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import brainnetcnn_colab as colab
from src import site_release
from src.release_validation import FIELDS, SPLITS, sha256_file, validate_release


def _write_source_variant(directory, rows, matrices, variant):
    directory.mkdir(parents=True)
    ids = [row["subject_id"] for row in rows]
    labels = np.array([0 if row["diagnosis"] == "TD" else 1 for row in rows], dtype=np.int64)
    order = np.arange(len(rows))[::-1]
    np.savez_compressed(directory / "connectivity.npz", X=matrices[order], y=labels[order],
                        subject_id=np.array(ids, dtype=str)[order])
    with (directory / "split_manifest_v1.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (directory / "exclusions_v1.csv").write_text("subject_id,exclusion_reason\n", encoding="utf-8")
    (directory / "train.yaml").write_text(f"variant: {variant}\n", encoding="utf-8")


def _make_source(root, monkeypatch, tmp_path):
    rows = []
    matrices = []
    for split in SPLITS:
        for index in range(8):
            rows.append({
                "subject_id": f"{split}_{index}",
                "site_id": "NYU" if index < 4 else "OTHER",
                "age": "11" if split == "shift_test" else "16",
                "diagnosis": "TD" if index % 2 == 0 else "ASD",
                "split": split,
            })
            matrix = np.zeros((1, 116, 116), dtype=np.float32)
            matrix[0, 0, 1] = matrix[0, 1, 0] = len(rows) / 100
            matrices.append(matrix)
    matrices = np.stack(matrices)
    _write_source_variant(root / "keep", rows, matrices, "keep")
    excluded_index = next(i for i, row in enumerate(rows) if row["split"] == "train" and row["diagnosis"] == "TD")
    exclude_rows = [row for i, row in enumerate(rows) if i != excluded_index]
    exclude_matrices = np.delete(matrices, excluded_index, axis=0)
    _write_source_variant(root / "exclude", exclude_rows, exclude_matrices, "exclude")
    (root / "roi_qc_v1.csv").write_text(
        "subject_id,n_flat_rois\n" + "".join(f"{row['subject_id']},0\n" for row in rows),
        encoding="utf-8",
    )
    (root / "release_info_v1.json").write_text('{"release_id":"source_fixture"}\n', encoding="utf-8")

    files = {
        path.relative_to(root).as_posix(): {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in root.rglob("*") if path.is_file()
    }
    reference = {
        "release_id": "source_fixture_v1",
        "files": files,
        "checks_passed": "40/40",
        "n_participants": {"keep": len(rows), "exclude": len(exclude_rows)},
    }
    reference_path = tmp_path / "pair_a_reference.json"
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    monkeypatch.setattr(colab, "REFERENCE", reference_path)
    monkeypatch.setattr(colab, "REFERENCE_SHA256", sha256_file(reference_path))

    repo = tmp_path / "repo"
    configs = repo / "configs"
    configs.mkdir(parents=True)
    age_rules = {
        "age_shift": {
            "candidates": [{"name": "A1", "shift_max_age_exclusive": 12,
                            "id_min_age": 12, "id_max_age": 25}],
            "gate": {"shift_min_per_class": 1, "id_min_per_class": 1,
                     "shift_min_sites_per_class": 1, "min_overlapping_sites": 1},
        },
    }
    (configs / "shift_rules_v1.yaml").write_text(yaml.safe_dump(age_rules), encoding="utf-8")
    (configs / "pair_a_pr1_release_manifest.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(colab, "ROOT", repo)
    monkeypatch.setattr(site_release, "ROOT", repo)

    split_spec = tmp_path / "split_spec.yaml"
    split_spec.write_text(
        yaml.safe_dump({
            "labels": {"project_labels": {0: "TD", 1: "ASD"}},
            "shift": {"type": "site", "site_id": "NYU", "rule": "SITE_ID == 'NYU'",
                      "id_rule": "SITE_ID != 'NYU'"},
            "id_split": {"fractions": {"train": 0.60, "validation": 0.15,
                                       "calibration": 0.10, "id_test": 0.15},
                         "stratify_by": "diagnosis", "seed": 20261031},
        }),
        encoding="utf-8",
    )
    site_rules = tmp_path / "site_rules.yaml"
    site_rules.write_text(yaml.safe_dump({"site_shift_gate": {
        "shift_min_per_class": 1, "id_min_per_class": 1,
    }}), encoding="utf-8")
    return split_spec, site_rules


def test_build_site_release_reuses_verified_matrices_and_shared_assignment(tmp_path, monkeypatch):
    source = tmp_path / "connectivity_release_v1"
    source.mkdir()
    split_spec, site_rules = _make_source(source, monkeypatch, tmp_path)

    output = tmp_path / "derived_site_release"
    result = site_release.build_site_releases(source, output, split_spec, site_rules)

    assert result["status"] == "NONFINAL"
    assert result["source_participants"] == 40
    assert result["age_range"] == [11.0, 16.0]
    keep = validate_release(output / "keep")
    exclude = validate_release(output / "exclude")
    assert keep["post_qc_gate_failures"] == []
    assert exclude["post_qc_gate_failures"] == []

    keep_manifest = pd.read_csv(output / "keep/split_manifest_v1.csv", dtype={"subject_id": str})
    exclude_manifest = pd.read_csv(output / "exclude/split_manifest_v1.csv", dtype={"subject_id": str})
    keep_assignment = keep_manifest.set_index("subject_id")["split"].to_dict()
    exclude_assignment = exclude_manifest.set_index("subject_id")["split"].to_dict()
    assert all(keep_assignment[sid] == split for sid, split in exclude_assignment.items())
    assert set(keep_manifest.loc[keep_manifest["split"] == "shift_test", "site_id"]) == {"NYU"}
    assert set(keep_manifest.loc[keep_manifest["split"] != "shift_test", "site_id"]) == {"OTHER"}

    keep_provenance = json.loads((output / "keep/release_manifest_v1.json").read_text())["provenance"]
    exclude_provenance = json.loads((output / "exclude/release_manifest_v1.json").read_text())["provenance"]
    assert keep_provenance["source_connectivity_sha256"] == sha256_file(source / "keep/connectivity.npz")
    assert exclude_provenance["source_connectivity_sha256"] == sha256_file(source / "exclude/connectivity.npz")
    assert keep_provenance["post_hoc_site_selection"] is True
    with pytest.raises(ValueError, match="ACCEPTED real Task 4 release"):
        validate_release(output / "keep", require_accepted=True)


def test_build_site_release_rejects_mismatched_paired_matrices(tmp_path, monkeypatch):
    source = tmp_path / "connectivity_release_v1"
    source.mkdir()
    split_spec, site_rules = _make_source(source, monkeypatch, tmp_path)
    path = source / "exclude/connectivity.npz"
    with np.load(path, allow_pickle=False) as bundle:
        arrays = {name: bundle[name] for name in bundle.files}
    arrays["X"][0, 0, 0, 1] += 0.01
    arrays["X"][0, 0, 1, 0] += 0.01
    np.savez_compressed(path, **arrays)

    reference_path = colab.REFERENCE
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    entry = reference["files"]["exclude/connectivity.npz"]
    entry.update(bytes=path.stat().st_size, sha256=sha256_file(path))
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    monkeypatch.setattr(colab, "REFERENCE_SHA256", sha256_file(reference_path))

    with pytest.raises(ValueError, match="Paired source matrices differ"):
        site_release.build_site_releases(source, tmp_path / "bad_derived", split_spec, site_rules)
