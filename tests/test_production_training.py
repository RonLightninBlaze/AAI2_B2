"""Task 5 acceptance: fabricated participants only; no test metrics."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

pytest.importorskip("torch")

from experiments.task5_production import (intake, load_plan, make_fixture, run_plan,
                                          sha256, verify_export, verify_package)
from model.data import load_npz_bundle


def small_plan(directory):
    path = Path(make_fixture(directory / "fixture"))
    plan = yaml.safe_load(path.read_text())
    base = yaml.safe_load(Path("configs/cnn_v1.yaml").read_text())
    base["model"]["name"] = "BrainNetCNN_small_v1"
    base["training"]["max_epochs"] = 1
    base["runtime"].update(device="cpu", num_threads=1)
    base_path = directory / "base.yaml"
    base_path.write_text(yaml.safe_dump(base))
    plan.update(base_config=str(base_path), seeds=[11, 23, 37], pilot_epochs=1)
    path.write_text(yaml.safe_dump(plan))
    return path, plan


@pytest.fixture
def tiny_plan(tmp_path):
    return small_plan(tmp_path)[0]


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    path, plan = small_plan(tmp_path_factory.mktemp("task5_package"))
    run_plan(path)
    return path, plan


def test_production_template_fails_until_task4_freeze():
    with pytest.raises(ValueError, match="release_sha256"):
        load_plan("configs/brainnetcnn_production_v1.yaml")


def test_nonfinal_cannot_be_used_as_accepted_release(tiny_plan):
    plan, _ = load_plan(tiny_plan)
    plan["mode"] = "production"
    with pytest.raises(ValueError):
        intake(plan)


def test_exploratory_mode_accepts_nonfinal_abide_without_signoff(tiny_plan, monkeypatch):
    saved = yaml.safe_load(tiny_plan.read_text())
    saved["mode"] = "exploratory"
    tiny_plan.write_text(yaml.safe_dump(saved))
    plan, _ = load_plan(tiny_plan)
    release = {"status": "NONFINAL", "kind": "abide", "post_qc_gate_failures": []}
    monkeypatch.setattr("experiments.task5_production.validate_release", lambda *args, **kwargs: release)
    assert intake(plan) == release

    failed_release = {**release, "post_qc_gate_failures": ["sample-size gate"]}
    monkeypatch.setattr("experiments.task5_production.validate_release", lambda *args, **kwargs: failed_release)
    with pytest.raises(ValueError, match="passing technical post-QC gates"):
        intake(plan)


def test_exploratory_mode_rejects_synthetic_fixture_as_real_data(tiny_plan, monkeypatch):
    plan, _ = load_plan(tiny_plan)
    plan["mode"] = "exploratory"
    release = {"status": "NONFINAL", "kind": "synthetic", "post_qc_gate_failures": []}
    monkeypatch.setattr("experiments.task5_production.validate_release", lambda *args, **kwargs: release)
    with pytest.raises(ValueError, match="NONFINAL real ABIDE"):
        intake(plan)


@pytest.mark.parametrize("change", [
    {"seeds": [11, 11, 23]}, {"export_splits": ["validation", "id_test"]},
    {"mode": "production", "seeds": [11, 23]},
    {"mode": "exploratory", "seeds": [11, 23]},
    {"candidates": [{"id": "illegal", "learning_rate": .001, "weight_decay": .0001,
                     "dropout": .3, "test_score": .9}]},
])
def test_invalid_plan_rejected(tiny_plan, change):
    plan = yaml.safe_load(tiny_plan.read_text())
    plan.update(change)
    tiny_plan.write_text(yaml.safe_dump(plan))
    with pytest.raises(ValueError):
        load_plan(tiny_plan)


def test_changed_release_bytes_fail_before_training(tiny_plan):
    plan, _ = load_plan(tiny_plan)
    archive = Path(plan["release_dir"]) / "connectivity.npz"
    with archive.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError):
        run_plan(tiny_plan)
    assert not Path(plan["output_dir"]).exists()


def test_all_seeds_complete_and_task3_ingests_without_metrics(package):
    path, plan = package
    verified = verify_package(path)
    assert verified["completed_seeds"] == [11, 23, 37]
    assert verified["task3_ingestion"].startswith("passed")
    assert verified["final_test_metrics_computed"] is False
    root = Path(plan["output_dir"])
    selection = json.loads((root / "frozen_selection.json").read_text())
    scores = selection["tuning_results"]
    expected = min(range(len(scores)), key=lambda i: scores[i]["validation_loss"])
    assert selection["candidate"]["id"] == scores[expected]["candidate"]
    initializations, checkpoints, fingerprints = set(), set(), set()
    for seed in plan["seeds"]:
        done = json.loads((root / f"seed{seed:02d}_complete.json").read_text())
        assert done["coverage"] == dict.fromkeys(plan["export_splits"], 16)
        summary = done["summary"]
        assert summary["parameter_count"] == 24202
        assert summary["best_epoch"] == 1
        assert summary["scope"] == "NONFINAL"
        initializations.add(summary["initial_weights_sha256"])
        checkpoints.add(summary["checkpoint_id"])
        fingerprints.add(summary["data_fingerprint"])
    assert len(initializations) == len(checkpoints) == 3
    assert len(fingerprints) == 1


def test_completed_rerun_preserves_checkpoint_and_prediction_bytes(package):
    path, plan = package
    root = Path(plan["output_dir"])
    paths = [*root.glob("checkpoints/production/*/best.pt"), *root.glob("predictions/*.csv")]
    before = {p: (sha256(p), p.stat().st_mtime_ns) for p in paths}
    run_plan(path)
    assert before == {p: (sha256(p), p.stat().st_mtime_ns) for p in paths}


def test_export_labels_splits_and_coverage_checked(package, tmp_path):
    _, plan = package
    release = Path(plan["release_dir"])
    bundle = load_npz_bundle(release / "connectivity.npz", release / "split_manifest_v1.csv",
                             "NONFINAL_task5_synthetic_v1")
    source = Path(plan["output_dir"]) / "predictions/predictions_seed11.csv"
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    checkpoint = rows[0]["checkpoint_id"]
    for mutation in ("label", "split", "missing", "duplicate", "checkpoint"):
        bad = deepcopy(rows)
        if mutation == "label":
            bad[0]["y_true"] = 1 - int(bad[0]["y_true"])
        elif mutation == "split":
            bad[0]["split"] = "train"
        elif mutation == "missing":
            bad.pop()
        elif mutation == "duplicate":
            bad[-1] = deepcopy(bad[0])
        else:
            bad[0]["checkpoint_id"] = "wrong"
        target = tmp_path / f"{mutation}.csv"
        with target.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(bad)
        with pytest.raises(ValueError):
            verify_export(target, bundle, plan["export_splits"], 11, checkpoint)


def test_cli_verifies_package_in_clean_process(package):
    path, _ = package
    result = subprocess.run([sys.executable, "-m", "experiments.task5_production", "verify",
                             "--config", str(path)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert '"task3_ingestion": "passed for every seed"' in result.stdout


def test_seed_failure_is_recorded_and_other_seeds_finish(tiny_plan, monkeypatch):
    import experiments.task5_production as production
    original = production.completed_training

    def interrupted(cfg):
        if cfg["experiment_id"] == "production" and cfg["reproducibility"]["seed"] == 23:
            raise RuntimeError("injected compute failure")
        return original(cfg)

    monkeypatch.setattr(production, "completed_training", interrupted)
    with pytest.raises(RuntimeError, match="1 seed"):
        run_plan(tiny_plan)
    plan, _ = load_plan(tiny_plan)
    root = Path(plan["output_dir"])
    assert (root / "seed11_complete.json").exists()
    assert (root / "seed37_complete.json").exists()
    assert "injected compute failure" in (root / "seed23_failure.json").read_text()
    monkeypatch.setattr(production, "completed_training", original)
    assert run_plan(tiny_plan)["completed_seeds"] == [11, 23, 37]


def test_verification_rejects_modified_summary_without_rebaselining(package):
    path, plan = package
    root = Path(plan["output_dir"])
    summary = root / "training_summary_v1.csv"
    original = summary.read_bytes()
    inventory = (root / "package_checksums.json").read_bytes()
    try:
        summary.write_bytes(original + b"tampered\n")
        with pytest.raises(ValueError, match="Frozen artifact changed"):
            verify_package(path)
        assert (root / "package_checksums.json").read_bytes() == inventory
    finally:
        summary.write_bytes(original)


def test_predeclaration_payload_cannot_drift():
    from experiments.task5_production import object_hash, verify_declaration
    current = {"plan": {"seed": 42}}
    saved = {**current, "declaration_sha256": object_hash(current), "created_at": "fixed"}
    verify_declaration(saved, current)
    saved["plan"] = {"seed": 43}
    with pytest.raises(ValueError, match="frozen"):
        verify_declaration(saved, current)


def test_standalone_pilot_never_exports_heldouts_or_tunes(tiny_plan):
    from experiments.task5_production import run_pilot
    result = run_pilot(tiny_plan)
    plan, _ = load_plan(tiny_plan)
    root = Path(plan["output_dir"])
    assert result["scope"] == "NONFINAL_PILOT"
    assert result["coverage"] == {"validation": 16}
    assert result["cpu_interface"]["status"] == "passed"
    assert not (root / "frozen_selection.json").exists()
    assert not (root / "predictions").exists()
    assert run_pilot(tiny_plan) == result
