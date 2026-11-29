"""Pair A's two-variant handoff must be authenticated before the pilot can start."""
import json
import ast
import shutil

import pytest
import yaml

from scripts import brainnetcnn_colab as colab
from src.release_validation import sha256_file, validate_release
from tests.test_release_validation import make_release


@pytest.fixture
def submission(tmp_path, monkeypatch):
    source = tmp_path / "drive"
    source.mkdir()
    rows, _ = make_release(source / "keep")
    (source / "keep/train.yaml").write_text("test: true")
    (source / "keep/exclusions_v1.csv").write_text("subject_id,exclusion_reason\n")
    shutil.copytree(source / "keep", source / "exclude")
    (source / "roi_qc_v1.csv").write_text("fixture\n")
    (source / "release_info_v1.json").write_text("{}")
    files = {p.relative_to(source).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
             for p in source.rglob("*") if p.is_file()}
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({"release_id": "fixture", "files": files, "checks_passed": "40/40",
                                     "n_participants": {"keep": len(rows), "exclude": len(rows)}}))
    monkeypatch.setattr(colab, "REFERENCE", reference)
    monkeypatch.setattr(colab, "REFERENCE_SHA256", sha256_file(reference))
    configs = tmp_path / "configs"
    configs.mkdir()
    rules = yaml.safe_load((colab.ROOT / "configs/shift_rules_v1.yaml").read_text())
    rules["age_shift"]["gate"].update(shift_min_per_class=1, id_min_per_class=1, shift_min_sites_per_class=1)
    (configs / "shift_rules_v1.yaml").write_text(yaml.safe_dump(rules))
    monkeypatch.setattr(colab, "ROOT", tmp_path)
    return source


def test_pilot_cache_reuse_does_not_promote_or_change_drive(submission, tmp_path):
    directory, info = colab.staged_release(submission, tmp_path / "cache", "keep")
    assert info["status"] == "NONFINAL"
    assert not (submission / "keep/release_manifest_v1.json").exists()
    assert colab.staged_release(submission, tmp_path / "cache", "keep") == (directory, info)
    with pytest.raises(ValueError, match="sign-off"):
        validate_release(directory, require_accepted=True)
    (directory / "split_manifest_v1.csv").write_text("tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        colab.staged_release(submission, tmp_path / "cache", "keep")


def test_unselected_variant_is_also_checked(submission, tmp_path):
    (submission / "exclude/connectivity.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch: exclude"):
        colab.staged_release(submission, tmp_path / "cache", "keep")
    assert not (tmp_path / "cache").exists()


def test_nyu_task5_task6_colab_notebook_is_valid_and_guarded():
    notebook_path = colab.ROOT / "notebooks/run_task5_task6_colab.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    sources = []
    for index, cell in enumerate(notebook["cells"]):
        source = "".join(cell.get("source", []))
        sources.append(source)
        if cell["cell_type"] == "code":
            ast.parse(source, filename=f"run_task5_task6_colab.ipynb:cell{index}")
            assert cell["outputs"] == [] and cell["execution_count"] is None
    combined = "\n".join(sources)
    for contract in (
        "pair-b-task-6-nyu-site-shift", "SOURCE_RELEASE_DIR", "site_id", "exploratory",
        "RUN_TASK6_AFTER_FULL_TASK5"):
        assert contract in combined
    assert "--acceptance-record" in combined
    assert "scripts.run_final_analysis" in combined
    assert "--release-manifest" in combined
    assert "getpass" in combined and "GIT_ASKPASS" in combined
    assert "ABIDE_pcp/" not in combined
    assert "src.site_release" in combined
    assert "connectivity_release_v1" in combined
    assert "DRIVE_BASE.mkdir(parents=True, exist_ok=True)" in combined
    assert "raw AAL time series are not required" in combined
    assert "omits participants over 25" in combined
    assert "import yaml" in combined
    assert "sys.path.insert(0, str(REPO.resolve()))" in combined
