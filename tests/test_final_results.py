"""Final-results reproducibility and adversarial QA tests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.contracts import ROOT
from analysis.final_results import run
from analysis.provenance import (
    read_predictions,
    read_split_manifest,
    read_task5_run_manifest,
    reconcile_inputs,
)

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = ROOT / "configs" / "evaluation_v1.yaml"
MANIFEST = FIXTURES / "synthetic_final_analysis_split_manifest_v1.csv"
RUN_MANIFEST = FIXTURES / "synthetic_final_analysis_prediction_manifest_v1.json"


def make_args(tmp_path: Path, *, overwrite: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        config=CONFIG,
        manifest=MANIFEST,
        run_manifest=RUN_MANIFEST,
        predictions=None,
        out_dir=tmp_path / "results",
        report_dir=tmp_path / "report",
        run_manifest_out=tmp_path / "evaluation_run_manifest_v1.json",
        resamples=12,
        allow_reduced_resamples=True,
        min_seeds=1,
        overwrite=overwrite,
    )


def test_final_outputs_are_complete_and_scope_labelled(tmp_path):
    summary = run(make_args(tmp_path))
    out_dir = tmp_path / "results"
    assert summary["scope"] == "synthetic_fixture_only_not_real_ABIDE_results"
    for name in (
        "metrics_per_seed_v1.csv", "metrics_summary.csv", "calibration_summary.csv",
        "ood_subgroup_v1.csv", "participant_bootstrap_v1.csv", "bootstrap_summary_v1.csv",
        "temperature_fits_v1.csv", "temperature_invariance_v1.csv",
    ):
        assert (out_dir / name).is_file(), name
    assert (tmp_path / "report" / "analysis_notes_v1.md").is_file()
    assert (tmp_path / "report" / "final_results_interpretation_v1.md").is_file()
    assert (tmp_path / "evaluation_run_manifest_v1.json").is_file()
    assert len(list((out_dir / "figures").glob("*.png"))) >= 8
    assert len(list((out_dir / "figure_data_v1").glob("*.csv"))) >= 5

    metrics = pd.read_csv(out_dir / "metrics_per_seed_v1.csv")
    temps = pd.read_csv(out_dir / "temperature_fits_v1.csv")
    invariants = pd.read_csv(out_dir / "temperature_invariance_v1.csv")
    shift = pd.read_csv(out_dir / "ood_subgroup_v1.csv")
    assert set(metrics["stage"]) == {"decision", "uncalibrated", "calibrated"}
    assert temps["fit_split"].eq("calibration").all()
    assert (temps["temperature"] > 0).all()
    defined = invariants.loc[invariants["invariant"].notna()]
    assert len(defined) == 10
    assert defined["invariant"].all()
    assert np.allclose(
        defined["auroc_before"], defined["auroc_after"], rtol=0, atol=1e-12
    )
    assert set(shift["diagnostic_group"]) == {"TD", "ASD"}
    report = (tmp_path / "report" / "final_results_interpretation_v1.md").read_text(encoding="utf-8")
    assert "Result scope warning" in report
    assert "not a new diagnosis" in report or "same two diagnostic classes" in report


def test_synthetic_fixture_score_directions_match_frozen_handoff(tmp_path):
    run(make_args(tmp_path))
    out_dir = tmp_path / "results"
    metrics = pd.read_csv(out_dir / "metrics_per_seed_v1.csv")
    error_auroc = metrics.loc[
        metrics["analysis"].eq("error") & metrics["metric"].eq("error_auroc")
        & metrics["split"].eq("id_test")
    ]
    shift_auroc = metrics.loc[
        metrics["analysis"].eq("shift") & metrics["metric"].eq("shift_auroc")
        & metrics["subgroup"].eq("overall")
    ]
    assert error_auroc["value"].to_numpy() == pytest.approx([0.55, 0.55])
    assert shift_auroc["value"].to_numpy() == pytest.approx([67 / 72, 67 / 72])
    assert error_auroc["positive_n"].to_numpy().tolist() == [2, 2]
    assert shift_auroc["positive_n"].to_numpy().tolist() == [12, 12]


def test_manifest_split_mismatch_is_rejected():
    run_manifest, entries = read_task5_run_manifest(RUN_MANIFEST)
    predictions = read_predictions(entries, None)
    manifest = read_split_manifest(MANIFEST)
    manifest.loc[manifest["subject_id"].eq("CAL_000"), "split"] = "id_test"
    with pytest.raises(ValueError, match="split disagrees"):
        reconcile_inputs(
            predictions, manifest, run_manifest, entries,
            manifest_path=MANIFEST, manifest_hash="synthetic", min_seeds=1,
        )


def test_missing_prediction_participant_is_rejected():
    run_manifest, entries = read_task5_run_manifest(RUN_MANIFEST)
    predictions = read_predictions(entries, None)
    manifest = read_split_manifest(MANIFEST)
    first = predictions.index[0]
    predictions = predictions.drop(index=first).reset_index(drop=True)
    with pytest.raises(ValueError, match="Participant coverage mismatch"):
        reconcile_inputs(
            predictions, manifest, run_manifest, entries,
            manifest_path=MANIFEST, manifest_hash="synthetic", min_seeds=1,
        )


def test_duplicate_seed_in_run_manifest_is_rejected(tmp_path):
    payload = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))
    payload["seeds"].append(dict(payload["seeds"][0]))
    path = tmp_path / "duplicate_seed_run_manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="repeats seed"):
        read_task5_run_manifest(path, base_dir=FIXTURES)


def test_rerun_with_overwrite_reproduces_numeric_outputs(tmp_path):
    first_args = make_args(tmp_path)
    run(first_args)
    second_args = make_args(tmp_path, overwrite=True)
    run(second_args)
    names = (
        "metrics_per_seed_v1.csv", "metrics_summary.csv", "calibration_summary.csv",
        "ood_subgroup_v1.csv", "participant_bootstrap_v1.csv", "bootstrap_summary_v1.csv",
        "temperature_fits_v1.csv", "temperature_invariance_v1.csv",
    )
    for name in names:
        original = (tmp_path / "results" / name).read_bytes()
        rerun = (tmp_path / "results" / name).read_bytes()
        assert original == rerun, name
    notes = (tmp_path / "report" / "analysis_notes_v1.md").read_text(encoding="utf-8")
    assert "participant rows" in notes
