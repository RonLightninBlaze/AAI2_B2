"""Safety tests for the Task 4 QC tools on tiny SYNTHETIC releases (no private data needed).

Covers the review of PR pair-a-task4-release:
  1. `report` never overwrites the reference after failed checks or by default; candidates go to fresh folders;
     replacing keeps the hand-written sections. `verify` rejects empty/incomplete inventories and failed checks.
  2. Scratch runs never delete or write inside the repo, also when setup or a command fails.
"""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import task4_scratch as S
from src import release_qc as Q
from src.preprocessing import assign_splits, build_releases

ROOT = Path(__file__).resolve().parents[1]
SPEC, RULES = ROOT / "configs/split_spec_v1.yaml", ROOT / "configs/shift_rules_v1.yaml"


# ----------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """Small valid release: 12 TD + 12 ASD, 2 per class in shift_test, one silent ROI."""
    d = tmp_path_factory.mktemp("synthetic")
    rows = []
    for label in (0, 1):
        for i in range(12):
            sid, shifted = f"{label}{i:03d}", i >= 10
            rows.append({"subject_id": sid, "site_id": "EXAMPLE", "age": 11.5 if shifted else 13.5 + i / 2,
                         "diagnosis": label, "dx_group_source": 1 if label == 1 else 2,
                         "eligible_base": True, "cohort_role": "shift_test" if shifted else "id_pool",
                         "roi_path": f"{sid}.1D", "n_timepoints": 30, "n_rois": 116, "exclusion_reason": ""})
    audit = pd.DataFrame(rows)
    split = assign_splits(audit, yaml.safe_load(SPEC.read_text()), yaml.safe_load(RULES.read_text()))
    silent = split.loc[split["split"].eq("train"), "subject_id"].iloc[0]
    rng = np.random.default_rng(3)
    for r in rows:
        ts = rng.normal(size=(30, 116))
        if r["subject_id"] == silent:
            ts[:, 6] = 7
        np.savetxt(d / r["roi_path"], ts)
    audit.to_csv(d / "audit.csv", index=False)
    release = d / "connectivity_release_v1"
    build_releases(d / "audit.csv", d, SPEC, RULES, release, "all")
    return {"dir": d, "audit": d / "audit.csv", "release": release}


@pytest.fixture
def work(tmp_path, synthetic):
    """Fresh copy of the release + reference paths for each test."""
    release = tmp_path / "connectivity_release_v1"
    shutil.copytree(synthetic["release"], release)
    return {"release": release, "audit": synthetic["audit"], "manifest": tmp_path / "results/release_manifest_v1.json",
            "report": tmp_path / "report/data_qc_report_v1.md", "candidates": tmp_path / "results/qc_candidates"}


def _report(w, *extra, audit=None):
    return Q.main(["report", "--release", str(w["release"]), "--audit", str(audit or w["audit"]),
                   "--manifest", str(w["manifest"]), "--report", str(w["report"]),
                   "--candidates", str(w["candidates"]), *extra])


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bad_audit(w, tmp_path):
    a = pd.read_csv(w["audit"], dtype={"subject_id": str})
    a.loc[0, "dx_group_source"] = 3 - a.loc[0, "dx_group_source"]  # class reversal -> a check fails
    p = tmp_path / "bad_audit.csv"
    a.to_csv(p, index=False)
    return p


# ----------------------------------------------------------------------------- 1. report
def test_first_report_publishes_reference_and_verifies(work):
    assert _report(work) == Q.EXIT_OK
    man = json.loads(work["manifest"].read_text())
    assert set(man["files"]) == Q.EXPECTED_FILES and Q.checks_all_passed(man["checks_passed"])
    assert Q.verify(work["release"], work["manifest"]) == 0
    assert len(list(work["candidates"].iterdir())) == 1


def test_failed_checks_leave_reference_untouched(work, tmp_path):
    assert _report(work) == Q.EXIT_OK
    before = (_digest(work["manifest"]), _digest(work["report"]))
    assert _report(work, audit=_bad_audit(work, tmp_path)) == Q.EXIT_CHECKS_FAILED
    assert (_digest(work["manifest"]), _digest(work["report"])) == before
    assert len(list(work["candidates"].iterdir())) == 2  # failed run still kept as its own candidate


def test_failed_checks_with_replace_flag_still_do_not_publish(work, tmp_path):
    assert _report(work) == Q.EXIT_OK
    before = _digest(work["manifest"])
    assert _report(work, "--replace-reference", audit=_bad_audit(work, tmp_path)) == Q.EXIT_CHECKS_FAILED
    assert _digest(work["manifest"]) == before


def test_failed_checks_never_create_a_reference(work, tmp_path):
    assert _report(work, audit=_bad_audit(work, tmp_path)) == Q.EXIT_CHECKS_FAILED
    assert not work["manifest"].exists() and not work["report"].exists()


def test_existing_reference_is_not_overwritten_by_default(work):
    assert _report(work) == Q.EXIT_OK
    work["report"].write_text(work["report"].read_text().replace("- ...", "- hand-written limitation"))
    before = (_digest(work["manifest"]), _digest(work["report"]))
    assert _report(work) == Q.EXIT_REFERENCE_KEPT
    assert (_digest(work["manifest"]), _digest(work["report"])) == before
    runs = sorted(work["candidates"].iterdir())
    assert len(runs) == 2 and runs[0] != runs[1]  # every run gets a fresh folder


def test_replace_keeps_hand_written_sections_and_archives_old_reference(work):
    assert _report(work) == Q.EXIT_OK
    text = work["report"].read_text()
    text = text.replace("- ...", "- HAND LIMITATION").replace("| A (producer) | | | |", "| A (producer) | Emin | x | OK |")
    work["report"].write_text(text)
    old = _digest(work["report"])
    assert _report(work, "--replace-reference") == Q.EXIT_OK
    new = work["report"].read_text()
    assert "HAND LIMITATION" in new          # sections 10-11 kept
    assert "| A (producer) | | | |" in new    # sign-off emptied: a replaced release must be signed again
    archived = list(work["candidates"].rglob("previous_reference/data_qc_report_v1.md"))
    assert len(archived) == 1 and _digest(archived[0]) == old


# ----------------------------------------------------------------------------- 1. verify
def _manifest_variant(work, tmp_path, **change):
    assert _report(work) == Q.EXIT_OK
    man = json.loads(work["manifest"].read_text())
    man.update(change)
    p = tmp_path / "variant_manifest.json"
    p.write_text(json.dumps(man))
    return p, man


def test_verify_rejects_empty_inventory(work, tmp_path):
    p, _ = _manifest_variant(work, tmp_path, files={})
    assert Q.verify(work["release"], p) == 1


def test_verify_rejects_incomplete_inventory_marked_39_of_40(work, tmp_path):
    assert _report(work) == Q.EXIT_OK
    man = json.loads(work["manifest"].read_text())
    man["files"].pop("exclude/train.yaml")
    man["checks_passed"] = "39/40"
    p = tmp_path / "incomplete.json"
    p.write_text(json.dumps(man))
    assert Q.verify(work["release"], p) == 1


@pytest.mark.parametrize("record", ["39/40", "1/1", "0/0", "", None, "all"])
def test_verify_rejects_manifest_without_all_checks_passed(work, tmp_path, record):
    p, _ = _manifest_variant(work, tmp_path, checks_passed=record)
    assert Q.verify(work["release"], p) == 1


def test_verify_rejects_unexpected_manifest_entry(work, tmp_path):
    assert _report(work) == Q.EXIT_OK
    man = json.loads(work["manifest"].read_text())
    man["files"]["extra.txt"] = {"sha256": "0" * 64, "bytes": 0}
    p = tmp_path / "extra.json"
    p.write_text(json.dumps(man))
    assert Q.verify(work["release"], p) == 1


def test_verify_rejects_extra_or_missing_release_file(work):
    assert _report(work) == Q.EXIT_OK
    (work["release"] / "keep" / "notes.txt").write_text("x")
    assert Q.verify(work["release"], work["manifest"]) == 1
    (work["release"] / "keep" / "notes.txt").unlink()
    (work["release"] / "exclude" / "train.yaml").unlink()
    assert Q.verify(work["release"], work["manifest"]) == 1


def test_verify_detects_a_changed_file(work):
    assert _report(work) == Q.EXIT_OK
    p = work["release"] / "keep" / "split_manifest_v1.csv"
    p.write_text(p.read_text() + "\n")
    assert Q.verify(work["release"], work["manifest"]) == 1


def test_verify_rejects_malformed_or_missing_manifest(work, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert Q.verify(work["release"], bad) == 1
    assert Q.verify(work["release"], tmp_path / "missing.json") == 1


# ----------------------------------------------------------------------------- 2. scratch runs
@pytest.fixture
def fake_repo(tmp_path, synthetic):
    """Minimal stand-in for the team repo on Drive, with a release and reference outputs inside."""
    repo = tmp_path / "drive" / "AAI2_B2-main"
    for f in ("src/preprocessing.py", "src/release_qc.py", "configs/split_spec_v1.yaml"):
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, repo / f)
    shutil.copytree(synthetic["release"], repo / S.RELEASE_REL)
    for f in ("results/release_manifest_v1.json", "report/data_qc_report_v1.md"):
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / f).write_text("reference")
    return repo


def _snapshot(repo: Path) -> dict:
    return {p.relative_to(repo).as_posix(): _digest(p) for p in repo.rglob("*") if p.is_file()}


def test_scratch_copy_excludes_release_and_reference(fake_repo, tmp_path):
    before = _snapshot(fake_repo)
    scratch = S.new_scratch_dir(fake_repo.resolve(), tmp_path)
    work = S.copy_repo(fake_repo.resolve(), scratch / "repo")
    assert not (work / S.RELEASE_REL).exists()
    assert not (work / "results/release_manifest_v1.json").exists()
    assert (work / "src/preprocessing.py").exists()
    assert _snapshot(fake_repo) == before


def test_scratch_refuses_a_base_inside_the_repo(fake_repo):
    before = _snapshot(fake_repo)
    with pytest.raises(SystemExit):
        S.new_scratch_dir(fake_repo.resolve(), fake_repo / "data")
    assert _snapshot(fake_repo) == before


def test_failed_setup_leaves_source_release_intact(fake_repo, tmp_path, monkeypatch):
    before = _snapshot(fake_repo)
    calls = []
    monkeypatch.setattr(S, "run", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(S.shutil, "copytree", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        S.practice(fake_repo, "all", tmp_path)
    assert calls == []                      # no command ran after the failed copy
    assert _snapshot(fake_repo) == before   # release and reference untouched


def test_failed_command_stops_and_leaves_source_intact(fake_repo, tmp_path, monkeypatch):
    before = _snapshot(fake_repo)
    calls = []

    def failing_run(cmd, cwd, env=None):
        calls.append(cwd)
        assert Path(cwd).resolve() != fake_repo.resolve() and not Path(cwd).resolve().is_relative_to(fake_repo.resolve())
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(S, "run", failing_run)
    monkeypatch.setenv("ABIDE_DATA_DIR", str(tmp_path))
    assert S.main(["rerun", "--repo", str(fake_repo), "--base", str(tmp_path)]) == 1
    assert len(calls) == 1                  # stopped at the first failing command
    assert _snapshot(fake_repo) == before


def test_wrong_repo_path_stops_before_anything_is_created(tmp_path):
    with pytest.raises((SystemExit, FileNotFoundError)):
        S.practice(tmp_path / "no_such_repo", "all", tmp_path)
    assert not list(tmp_path.glob("task4_scratch_*"))
