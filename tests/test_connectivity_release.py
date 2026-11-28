from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.preprocessing import assign_splits, build_releases, connectivity
from src.release_validation import validate_release


ROOT = Path(__file__).resolve().parents[1]


def test_connectivity_zero_fills_only_flat_roi_edges():
    timeseries = np.random.default_rng(9).normal(size=(16, 116))
    flat_indices = [0, 42]
    timeseries[:, flat_indices] = [0, 7]
    varying = np.delete(np.arange(116), flat_indices)

    matrix, flat = connectivity(timeseries)
    expected = np.corrcoef(timeseries[:, varying], rowvar=False)
    expected = np.arctanh(np.clip(expected, -1 + 1e-7, 1 - 1e-7))
    np.fill_diagonal(expected, 0)

    np.testing.assert_array_equal(flat, flat_indices)
    np.testing.assert_array_equal(matrix[flat, :], 0)
    np.testing.assert_array_equal(matrix[:, flat], 0)
    np.testing.assert_allclose(matrix[np.ix_(varying, varying)], expected, atol=1e-7)
    assert matrix.dtype == np.float32


@pytest.mark.parametrize("scope", ["all", "train"])
def test_paired_releases_preserve_ids_and_split_assignments(tmp_path, scope):
    split_spec = ROOT / "configs/split_spec_v1.yaml"
    shift_rules = ROOT / "configs/shift_rules_v1.yaml"
    rows = []
    for label in (0, 1):
        for index in range(12):
            subject_id = f"{label}{index:03d}"
            shifted = index >= 10
            rows.append({
                "subject_id": subject_id,
                "site_id": "EXAMPLE",
                "age": 11.5 if shifted else 13.5,
                "diagnosis": label,
                "eligible_base": True,
                "cohort_role": "shift_test" if shifted else "id_pool",
                "roi_path": f"{subject_id}.1D",
                "exclusion_reason": "",
            })
    audit = pd.DataFrame(rows)
    assignments = assign_splits(audit, yaml.safe_load(split_spec.read_text()), yaml.safe_load(shift_rules.read_text()))
    flat_train = assignments.loc[assignments["split"].eq("train"), "subject_id"].iloc[0]
    flat_shift = assignments.loc[assignments["split"].eq("shift_test"), "subject_id"].iloc[0]
    silent = {flat_train, flat_shift}
    rng = np.random.default_rng(10)
    for row in rows:
        timeseries = rng.normal(size=(8, 116))
        if row["subject_id"] in silent:
            timeseries[:, 6] = 7
        np.savetxt(tmp_path / row["roi_path"], timeseries)

    audit_path = tmp_path / "audit.csv"
    audit.iloc[::-1].to_csv(audit_path, index=False)
    release = tmp_path / "test_release"
    build_releases(audit_path, tmp_path, split_spec, shift_rules, release, scope)
    keep = pd.read_csv(release / "keep/split_manifest_v1.csv", dtype={"subject_id": str}).set_index("subject_id")
    exclude = pd.read_csv(release / "exclude/split_manifest_v1.csv", dtype={"subject_id": str}).set_index("subject_id")
    dropped = silent if scope == "all" else {flat_train}
    assert set(keep.index) - set(exclude.index) == dropped
    assert keep["split"].to_dict() == assignments.set_index("subject_id")["split"].to_dict()
    pd.testing.assert_frame_equal(exclude, keep.loc[exclude.index])
    assert set(keep["diagnosis"]) == {"TD", "ASD"}

    with np.load(release / "keep/connectivity.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["subject_id"], keep.index.to_numpy())
        assert arrays["X"].shape == (len(rows), 1, 116, 116)
        np.testing.assert_array_equal(arrays["X"][keep.index.get_loc(flat_train), 0, 6], 0)

    for name in ("keep", "exclude"):
        paths = yaml.safe_load((release / name / "train.yaml").read_text())
        assert paths["data"]["release"] == f"test_release_{name}"
        assert Path(paths["data"]["manifest_path"]).resolve() == release / name / "split_manifest_v1.csv"
        assert Path(paths["data"]["npz_path"]).resolve() == release / name / "connectivity.npz"
        intake = validate_release(release / name)
        assert intake["status"] == "NONFINAL"
        assert intake["release_id"] == f"test_release_{name}"
        assert intake["post_qc_gate_failures"]
        assert (release / name / "source_inventory_v1.csv").is_file()
        with pytest.raises(ValueError, match="ACCEPTED"):
            validate_release(release / name, require_accepted=True)

    with pytest.raises(FileExistsError):
        build_releases(audit_path, tmp_path, split_spec, shift_rules, release, scope)


def test_site_shift_release_holds_out_nyu_across_all_ages(tmp_path):
    spec = yaml.safe_load((ROOT / "configs/split_spec_v1.yaml").read_text())
    spec["shift"] = {
        "type": "site",
        "rule": "SITE_ID == 'NYU'",
        "id_rule": "SITE_ID != 'NYU'",
        "site_id": "NYU",
    }
    split_spec = tmp_path / "split_spec_site_nyu_v1.yaml"
    split_spec.write_text(yaml.safe_dump(spec, sort_keys=False))
    shift_rules = ROOT / "configs/shift_rules_site_nyu_v1.yaml"

    rows = []
    for label in (0, 1):
        for index in range(20):
            subject_id = f"ID{label}{index:03d}"
            rows.append({
                "subject_id": subject_id, "site_id": "OTHER", "age": 58.0 if index == 0 else 15.0,
                "diagnosis": label, "eligible_base": True, "cohort_role": "id_pool",
                "roi_path": f"{subject_id}.1D", "exclusion_reason": "",
            })
        for index in range(10):
            subject_id = f"NYU{label}{index:03d}"
            rows.append({
                "subject_id": subject_id, "site_id": "NYU", "age": 7.0 if index == 0 else 32.0,
                "diagnosis": label, "eligible_base": True, "cohort_role": "shift_test",
                "roi_path": f"{subject_id}.1D", "exclusion_reason": "",
            })

    rng = np.random.default_rng(23)
    for row in rows:
        np.savetxt(tmp_path / row["roi_path"], rng.normal(size=(8, 116)))
    audit_path = tmp_path / "audit_site_nyu.csv"
    pd.DataFrame(rows).to_csv(audit_path, index=False)
    release = tmp_path / "release_site_nyu"

    build_releases(audit_path, tmp_path, split_spec, shift_rules, release, "all")

    manifest = pd.read_csv(release / "keep/split_manifest_v1.csv", dtype={"subject_id": str})
    assert len(manifest) == len(rows)
    assert set(manifest.loc[manifest["split"] == "shift_test", "site_id"]) == {"NYU"}
    assert set(manifest.loc[manifest["split"] != "shift_test", "site_id"]) == {"OTHER"}
    assert manifest["age"].max() == 58.0  # site split does not impose the old age window
    info = yaml.safe_load((release / "release_info_v1.json").read_text())
    assert info["shift"]["type"] == "site"
    assert info["shift"]["site_id"] == "NYU"
    release_manifest = yaml.safe_load((release / "keep/release_manifest_v1.json").read_text())
    assert release_manifest["protocol"] == {
        "site_shift": {"site_id": "NYU"},
        "gate": {"shift_min_per_class": 20, "id_min_per_class": 100},
    }
    intake = validate_release(release / "keep")
    assert set(intake["post_qc_gate_failures"]) == {
        "shift_min_per_class:TD", "shift_min_per_class:ASD",
        "id_min_per_class:TD", "id_min_per_class:ASD",
    }
