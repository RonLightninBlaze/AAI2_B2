"""Lightweight transfer and notebook checks; no torch import or local training."""
import ast
import csv
import json
from pathlib import Path
import zipfile

import pytest

from scripts.task5_cloud_io import pack_task1, unpack_task1, write_once


def inputs(tmp_path):
    root = tmp_path / "drive"
    raw = root / "abide_data"
    raw.mkdir(parents=True)
    (raw / "ABIDE_pcp").mkdir()
    (raw / "ABIDE_pcp/example_rois_aal.1D").write_text("1 2 3\n4 5 6\n")
    audit = root / "audit_table_v1.csv"
    with audit.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["subject_id", "eligible_base", "roi_path"])
        writer.writeheader()
        writer.writerows([
            {"subject_id": "001", "eligible_base": True, "roi_path": "ABIDE_pcp/example_rois_aal.1D"},
            {"subject_id": "002", "eligible_base": False, "roi_path": "missing.1D"},
        ])
    configs = root / "configs"
    configs.mkdir()
    for name in ("data_source_v1.yaml", "split_spec_v1.yaml", "shift_rules_v1.yaml"):
        (configs / name).write_text("version: 1\n")
    return audit, raw, configs


def test_transfer_preserves_original_audit_paths_bytes_and_checksums(tmp_path):
    audit, raw, configs = inputs(tmp_path)
    archive = tmp_path / "task1_inputs.zip"
    info = pack_task1(audit, raw, configs, archive)
    assert info["audit_rows"] == 2 and info["eligible_roi_files"] == 1
    destination = tmp_path / "kaggle"
    manifest = unpack_task1(archive, destination, info["sha256"])
    assert (destination / "audit_table_v1.csv").read_bytes() == audit.read_bytes()
    assert (destination / "abide_data/ABIDE_pcp/example_rois_aal.1D").read_bytes() == (
        raw / "ABIDE_pcp/example_rois_aal.1D").read_bytes()
    assert not (destination / "abide_data/missing.1D").exists()
    assert "NOT_AN_ACCEPTED_TASK4_RELEASE" in manifest["scope"]
    before = archive.read_bytes()
    with pytest.raises(FileExistsError):
        pack_task1(audit, raw, configs, archive)
    assert archive.read_bytes() == before
    with pytest.raises(FileExistsError):
        unpack_task1(archive, destination)


def test_missing_eligible_roi_stops_before_archive_creation(tmp_path):
    audit, raw, configs = inputs(tmp_path)
    (raw / "ABIDE_pcp/example_rois_aal.1D").unlink()
    with pytest.raises(ValueError, match="Missing"):
        pack_task1(audit, raw, configs, tmp_path / "transfer.zip")
    assert not (tmp_path / "transfer.zip").exists()


@pytest.mark.parametrize("name", ["../outside.txt", "/absolute.txt", "task1_inputs/../outside.txt",
                                  "task1_inputs\\outside.txt"])
def test_archive_traversal_rejected_without_partial_destination(tmp_path, name):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr(name, "bad")
    with pytest.raises(ValueError):
        unpack_task1(archive, tmp_path / "destination")
    assert not (tmp_path / "destination").exists()


def test_tampered_transfer_bytes_are_rejected(tmp_path):
    audit, raw, configs = inputs(tmp_path)
    archive = tmp_path / "good.zip"
    info = pack_task1(audit, raw, configs, archive)
    with pytest.raises(ValueError, match="archive SHA"):
        unpack_task1(archive, tmp_path / "out1", "0" * 64)
    altered = tmp_path / "changed.zip"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(altered, "w") as target:
        for name in source.namelist():
            content = source.read(name)
            target.writestr(name, content + b"changed" if name.endswith(".1D") else content)
    with pytest.raises(ValueError, match="checksum mismatch"):
        unpack_task1(altered, tmp_path / "out2")
    assert not (tmp_path / "out2").exists()


def test_notebook_configuration_write_is_idempotent_and_immutable(tmp_path):
    path = tmp_path / "config.yaml"
    write_once(path, "seed: 42\n")
    before = path.stat().st_mtime_ns
    write_once(path, "seed: 42\n")
    assert before == path.stat().st_mtime_ns
    with pytest.raises(ValueError, match="differs"):
        write_once(path, "seed: 43\n")
    assert path.read_text() == "seed: 42\n"


@pytest.mark.parametrize("name", ["run_task5_kaggle.ipynb", "export_task1_drive_to_kaggle.ipynb"])
def test_notebook_code_is_valid_and_has_no_embedded_execution_outputs(name):
    path = Path(__file__).resolve().parents[1] / "notebooks" / name
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            ast.parse(cell["source"], filename=f"{name}:cell{index}")
            assert cell["outputs"] == [] and cell["execution_count"] is None


def test_kaggle_resume_uses_saved_release_without_original_input(tmp_path):
    """A new runtime needs the saved output, not the original Drive/Kaggle mount."""
    notebook = json.loads((Path(__file__).resolve().parents[1] /
                           "notebooks/run_task5_kaggle.ipynb").read_text())
    cell = next(c["source"] for c in notebook["cells"] if c["source"].startswith("release_dir = None"))
    workspace = tmp_path / "task5"
    workspace.mkdir()
    release = workspace / "attached_release/keep"
    release.mkdir(parents=True)
    saved = {"variant": "keep", "exclude_scope": "all", "release_dir": str(release),
             "release_sha256": "a" * 64, "manifest_sha256": "b" * 64,
             "source_input": "/kaggle/input/OLD_MOUNT/keep"}
    selection = workspace / "release_selection.json"
    write_once(selection, json.dumps(saved, indent=2) + "\n")
    calls = []

    def validate(directory, **kwargs):
        calls.append((directory, kwargs))
        assert directory == release
        return {"release_sha256": "a" * 64, "manifest_sha256": "b" * 64, "status": "NONFINAL"}

    context = {"Path": Path, "json": json, "WORKSPACE": workspace, "STAGE": "pilot",
               "VARIANT": "keep", "EXCLUDE_SCOPE": "all", "RELEASE_INPUT": None,
               "TASK1_ARCHIVE": None, "TASK1_ARCHIVE_SHA256": None,
               "validate_release": validate, "write_once": write_once}
    exec(compile(cell, "kaggle_release_cell", "exec"), context)
    assert len(calls) == 1
    assert json.loads(selection.read_text()) == saved
