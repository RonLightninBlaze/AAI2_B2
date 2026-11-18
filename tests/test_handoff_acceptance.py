"""End-of-Block-1 acceptance interface checks, tested from a clean Python process."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.task3_acceptance import ROOT, check_config, run


def test_frozen_evaluation_config_is_compatible():
    settings = check_config()
    assert settings["class_order"] == ["TD", "ASD"]
    assert settings["calibration"]["temperature_fit_split"] == "calibration"


def test_synthetic_acceptance_exports_all_core_artifacts(tmp_path):
    summary = run(tmp_path, n_resamples=12)
    assert summary["status"] == "PASS"
    assert summary["unique_participants"] == 36
    assert summary["defined_temperature_invariance_checks"] == 10
    assert (tmp_path / "acceptance_summary.json").is_file()
    assert len(list(tmp_path.glob("*.png"))) == 4
    assert len(list(tmp_path.glob("*.csv"))) >= 8


def test_clean_process_cli_and_reproducible_hashes(tmp_path):
    completed = subprocess.run(
        [sys.executable, "-m", "scripts.task3_acceptance",
         "--resamples", "10", "--out-dir", str(tmp_path)],
        cwd=ROOT, env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    data = json.loads((tmp_path / "acceptance_summary.json").read_text())
    assert data["status"] == "PASS"
    assert data["bootstrap_seed"] == 3102026
    assert data["fixture_sha256"] != data["config_sha256"]
    assert "PASS Task 3" in completed.stdout


def test_reject_zero_resamples_without_writing_outputs(tmp_path):
    with pytest.raises(ValueError, match="resamples"):
        run(tmp_path, n_resamples=0)
    assert not (tmp_path / "acceptance_summary.json").exists()
