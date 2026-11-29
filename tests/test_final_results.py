"""Final-results reproducibility and adversarial QA tests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.contracts import ROOT
from analysis.common import sha256_file
from analysis.final_results import run
from analysis.provenance import (
    read_predictions,
    read_task4_release_manifest,
    read_split_manifest,
    read_task5_run_manifest,
    reconcile_inputs,
)

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = ROOT / "configs" / "evaluation_v1.yaml"
MANIFEST = FIXTURES / "synthetic_final_analysis_split_manifest_v1.csv"
RUN_MANIFEST = FIXTURES / "synthetic_final_analysis_prediction_manifest_v1.json"
RELEASE_MANIFEST = FIXTURES / "synthetic_final_analysis_release_manifest_v1.json"


def make_args(tmp_path: Path, *, overwrite: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        config=CONFIG,
        manifest=MANIFEST,
        release_manifest=RELEASE_MANIFEST,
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
    metric_summary = pd.read_csv(out_dir / "metrics_summary.csv")
    temps = pd.read_csv(out_dir / "temperature_fits_v1.csv")
    invariants = pd.read_csv(out_dir / "temperature_invariance_v1.csv")
    shift = pd.read_csv(out_dir / "ood_subgroup_v1.csv")
    calibrated = metrics.loc[
        metrics["analysis"].eq("calibration") & metrics["stage"].eq("calibrated")
    ]
    calibrated_summary = metric_summary.loc[
        metric_summary["analysis"].eq("calibration")
        & metric_summary["stage"].eq("calibrated")
    ]
    assert set(metrics["stage"]) == {"decision", "uncalibrated", "calibrated"}
    assert set(calibrated["metric"]) == {"nll", "brier_binary", "ece"}
    assert calibrated["value"].notna().all()
    assert calibrated_summary["n_defined_seeds"].eq(2).all()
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
    notes = (tmp_path / "report" / "analysis_notes_v1.md").read_text(encoding="utf-8")
    assert "does not execute the Task 3 acceptance runner" in notes
    assert "was used to verify" not in notes
    evaluation_manifest = json.loads((tmp_path / "evaluation_run_manifest_v1.json").read_text())
    assert evaluation_manifest["task3_acceptance_runner"] == "not_run_by_task6_cli"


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
        reconcile_fixture(predictions, manifest, run_manifest, entries)


def test_missing_prediction_participant_is_rejected():
    run_manifest, entries = read_task5_run_manifest(RUN_MANIFEST)
    predictions = read_predictions(entries, None)
    manifest = read_split_manifest(MANIFEST)
    first = predictions.index[0]
    predictions = predictions.drop(index=first).reset_index(drop=True)
    with pytest.raises(ValueError, match="Participant coverage mismatch"):
        reconcile_fixture(predictions, manifest, run_manifest, entries)


def reconcile_fixture(predictions, manifest, run_manifest, entries, *, release_path=RELEASE_MANIFEST):
    release_manifest = read_task4_release_manifest(release_path)
    return reconcile_inputs(
        predictions, manifest, run_manifest, entries,
        manifest_path=MANIFEST,
        manifest_hash=sha256_file(MANIFEST),
        release_manifest_path=release_path,
        release_manifest_hash=sha256_file(release_path),
        release_manifest=release_manifest,
        min_seeds=1,
    )


def test_validation_rows_are_allowed_as_optional_task5_export():
    run_manifest, entries = read_task5_run_manifest(RUN_MANIFEST)
    predictions = read_predictions(entries, None)
    manifest = read_split_manifest(MANIFEST)
    result = reconcile_fixture(predictions, manifest, run_manifest, entries)
    assert result["counts"]["expected_evaluation_ids_per_run"] == 36


def test_run_manifest_scope_must_be_explicit():
    run_manifest, entries = read_task5_run_manifest(RUN_MANIFEST)
    predictions = read_predictions(entries, None)
    manifest = read_split_manifest(MANIFEST)
    run_manifest.pop("scope")
    with pytest.raises(ValueError, match="must declare scope"):
        reconcile_fixture(predictions, manifest, run_manifest, entries)


def test_task4_release_and_split_hashes_are_required_and_matched():
    run_manifest, entries = read_task5_run_manifest(RUN_MANIFEST)
    predictions = read_predictions(entries, None)
    manifest = read_split_manifest(MANIFEST)
    run_manifest["data_release_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="does not match the supplied Task 4 release manifest"):
        reconcile_fixture(predictions, manifest, run_manifest, entries)
    run_manifest["data_release_sha256"] = sha256_file(RELEASE_MANIFEST)
    run_manifest.pop("split_manifest_sha256")
    with pytest.raises(ValueError, match="Split manifest SHA-256"):
        reconcile_fixture(predictions, manifest, run_manifest, entries)


def test_production_scope_rejects_nonaccepted_release(tmp_path):
    run_manifest, entries = read_task5_run_manifest(RUN_MANIFEST)
    predictions = read_predictions(entries, None)
    manifest = read_split_manifest(MANIFEST)
    run_manifest["scope"] = "production"
    release_payload = json.loads(RELEASE_MANIFEST.read_text(encoding="utf-8"))
    release_payload.update(kind="abide", status="candidate")
    release_payload["acceptance"] = {
        "record": "synthetic placeholder", "date": "2026-01-01",
        "pair_a": "A", "pair_b": "B", "pair_c": "C",
    }
    release_path = tmp_path / "candidate_release_manifest.json"
    release_path.write_text(json.dumps(release_payload), encoding="utf-8")
    run_manifest["data_release_sha256"] = sha256_file(release_path)
    with pytest.raises(ValueError, match="ACCEPTED ABIDE Task 4 release"):
        reconcile_fixture(predictions, manifest, run_manifest, entries, release_path=release_path)


def test_exploratory_scope_accepts_nonfinal_abide_and_labels_reports(tmp_path):
    site_manifest = pd.read_csv(MANIFEST)
    shift_rows = site_manifest["split"].eq("shift_test")
    site_manifest["site_id"] = "OTHER"
    site_manifest.loc[shift_rows, "site_id"] = "NYU"
    site_manifest_path = tmp_path / "site_split_manifest.csv"
    site_manifest.to_csv(site_manifest_path, index=False)
    split_hash = sha256_file(site_manifest_path)

    release_payload = json.loads(RELEASE_MANIFEST.read_text(encoding="utf-8"))
    release_payload.update(kind="abide", status="NONFINAL")
    release_payload["acceptance"] = None
    release_payload["artifacts"]["split_manifest_v1.csv"] = split_hash
    release_payload["protocol"] = {
        "site_shift": {"site_id": "NYU"},
        "gate": {"shift_min_per_class": 1, "id_min_per_class": 1},
    }
    release_payload["qc"] = {"post_qc_gate_failures": []}
    release_payload["provenance"] = {
        "post_hoc_site_selection": True,
        "source_age_design": "A1; ages below 12 and ages 12 through 25 only",
    }
    release_path = tmp_path / "nonfinal_abide_release_manifest.json"
    release_path.write_text(json.dumps(release_payload), encoding="utf-8")

    run_manifest = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))
    run_manifest["scope"] = "exploratory"
    run_manifest["data_release_sha256"] = sha256_file(release_path)
    run_manifest["split_manifest_sha256"] = split_hash
    for entry in run_manifest["seeds"]:
        entry["prediction_file"] = str(FIXTURES / "synthetic_final_analysis_predictions_v1.csv")
    run_path = tmp_path / "exploratory_run_manifest.json"
    run_path.write_text(json.dumps(run_manifest), encoding="utf-8")

    args = make_args(tmp_path / "outputs")
    args.manifest = site_manifest_path
    args.release_manifest = release_path
    args.run_manifest = run_path
    result = run(args)
    assert result["scope"] == "exploratory"
    report = (tmp_path / "outputs/report/final_results_interpretation_v1.md").read_text(encoding="utf-8")
    assert "exploratory results from a NONFINAL ABIDE release" in report
    assert "formal Task 4 acceptance is pending" in report
    assert "do not report these numbers as real ABIDE results" not in report
    notes = (tmp_path / "outputs/report/analysis_notes_v1.md").read_text(encoding="utf-8")
    assert "Task 4 release manifest" in notes
    assert "accepted Task 4 release manifest" not in notes


def test_exploratory_scope_rejects_failed_release_gates(tmp_path):
    run_manifest, entries = read_task5_run_manifest(RUN_MANIFEST)
    predictions = read_predictions(entries, None)
    manifest = read_split_manifest(MANIFEST)
    run_manifest["scope"] = "exploratory"
    release_payload = json.loads(RELEASE_MANIFEST.read_text(encoding="utf-8"))
    release_payload.update(kind="abide", status="NONFINAL")
    release_payload["protocol"] = {"site_shift": {"site_id": "NYU"}, "gate": {}}
    release_payload["qc"] = {"post_qc_gate_failures": ["shift_min_per_class:TD"]}
    release_path = tmp_path / "failed_nonfinal_release_manifest.json"
    release_path.write_text(json.dumps(release_payload), encoding="utf-8")
    run_manifest["data_release_sha256"] = sha256_file(release_path)
    with pytest.raises(ValueError, match="failed post-QC gates"):
        reconcile_fixture(predictions, manifest, run_manifest, entries, release_path=release_path)


def test_site_release_source_limits_are_reported_as_protocol_flags(tmp_path):
    run_manifest, entries = read_task5_run_manifest(RUN_MANIFEST)
    predictions = read_predictions(entries, None)
    manifest = read_split_manifest(MANIFEST)
    run_manifest["scope"] = "production"
    release_payload = json.loads(RELEASE_MANIFEST.read_text(encoding="utf-8"))
    release_payload.update(kind="abide", status="ACCEPTED")
    release_payload["acceptance"] = {
        "record": "fixture only", "date": "2026-01-01",
        "pair_a": "A", "pair_b": "B", "pair_c": "C",
    }
    release_payload["qc"] = {"post_qc_gate_failures": []}
    release_payload["provenance"] = {
        "post_hoc_site_selection": True,
        "source_age_design": "A1; ages below 12 and ages 12 through 25 only",
    }
    release_path = tmp_path / "site_release_manifest.json"
    release_path.write_text(json.dumps(release_payload), encoding="utf-8")
    run_manifest["data_release_sha256"] = sha256_file(release_path)

    result = reconcile_fixture(predictions, manifest, run_manifest, entries, release_path=release_path)
    assert any("post-hoc" in flag for flag in result["protocol_flags"])
    assert any("ages below 12 and ages 12 through 25 only" in flag
               for flag in result["protocol_flags"])


def test_prediction_overrides_are_checked_against_seed_hashes(tmp_path):
    _, entries = read_task5_run_manifest(RUN_MANIFEST)
    original = entries[0]["prediction_path"]
    read_predictions(entries, [original, original])
    changed = tmp_path / "changed_predictions.csv"
    content = original.read_text(encoding="utf-8")
    changed.write_text(content.replace("0.0,-3.4", "0.1,-3.4", 1), encoding="utf-8")
    _, entries = read_task5_run_manifest(RUN_MANIFEST)
    with pytest.raises(ValueError, match="SHA-256 mismatch for override"):
        read_predictions(entries, [changed, original])


def test_duplicate_seed_in_run_manifest_is_rejected(tmp_path):
    payload = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))
    payload["seeds"].append(dict(payload["seeds"][0]))
    path = tmp_path / "duplicate_seed_run_manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="repeats seed"):
        read_task5_run_manifest(path, base_dir=FIXTURES)


def _write_task5_csv_bundle(tmp_path: Path, *, selection_sidecars: bool = True):
    manifest_dir = tmp_path / "task5"
    prediction_dir = manifest_dir / "predictions"
    prediction_dir.mkdir(parents=True)
    source = pd.read_csv(FIXTURES / "synthetic_final_analysis_predictions_v1.csv")
    rows = []
    summaries = []
    for seed, frame in source.groupby("seed", sort=True):
        prediction_path = prediction_dir / f"predictions_seed{seed}.csv"
        frame.to_csv(prediction_path, index=False)
        summary = {
            "seed": int(seed),
            "run_id": f"synthetic_seed{seed}",
            "status": "complete",
            "scope": "synthetic_fixture_only_not_real_ABIDE_results",
            "model_name": "synthetic_cnn_v1",
            "data_release": "synthetic_final_analysis_fixture_v1",
            "release_sha256": sha256_file(RELEASE_MANIFEST),
            "manifest_sha256": sha256_file(MANIFEST),
            "config_sha256": "a" * 64,
            "checkpoint_id": str(frame["checkpoint_id"].iloc[0]),
            "checkpoint_sha256": "b" * 64,
            "predictions_sha256": sha256_file(prediction_path),
        }
        summaries.append(summary)
        rows.append(summary)
    run_manifest_path = manifest_dir / "run_manifest_v1.csv"
    pd.DataFrame(rows).to_csv(run_manifest_path, index=False)
    if selection_sidecars:
        frozen_path = manifest_dir / "frozen_selection.json"
        frozen_path.write_text(json.dumps({
            "mode": "synthetic_fixture_only_not_real_ABIDE_results",
            "seeds": [row["seed"] for row in summaries],
            "selection_rule": "minimum validation cross-entropy; ties use declaration order",
        }), encoding="utf-8")
        frozen_hash = sha256_file(frozen_path)
        for row in summaries:
            (manifest_dir / f"seed{row['seed']:02d}_complete.json").write_text(
                json.dumps({"frozen_selection_sha256": frozen_hash, "summary": row}),
                encoding="utf-8",
            )
    return run_manifest_path


def test_task5_csv_manifest_adapts_predictions_and_selection_provenance(tmp_path):
    path = _write_task5_csv_bundle(tmp_path)
    run_manifest, entries = read_task5_run_manifest(path)
    predictions = read_predictions(entries, None)
    manifest = read_split_manifest(MANIFEST)
    result = reconcile_fixture(predictions, manifest, run_manifest, entries)

    assert run_manifest["data_release_sha256"] == sha256_file(RELEASE_MANIFEST)
    assert run_manifest["split_manifest_sha256"] == sha256_file(MANIFEST)
    assert run_manifest["selection_splits"] == ["validation"]
    assert result["counts"]["runs"] == 2
    assert not result["protocol_flags"]


def test_task5_csv_manifest_checks_prediction_hash(tmp_path):
    path = _write_task5_csv_bundle(tmp_path)
    _, entries = read_task5_run_manifest(path)
    original = entries[0]["prediction_path"]
    original.write_text(original.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    run_manifest, entries = read_task5_run_manifest(path)
    predictions = read_predictions(entries, None)
    manifest = read_split_manifest(MANIFEST)
    with pytest.raises(ValueError, match="Prediction SHA-256 mismatch"):
        reconcile_fixture(predictions, manifest, run_manifest, entries)


def test_task5_csv_without_selection_sidecars_is_flagged(tmp_path):
    path = _write_task5_csv_bundle(tmp_path, selection_sidecars=False)
    run_manifest, entries = read_task5_run_manifest(path)
    predictions = read_predictions(entries, None)
    manifest = read_split_manifest(MANIFEST)
    result = reconcile_fixture(predictions, manifest, run_manifest, entries)
    assert "selection_splits" not in run_manifest
    assert any("checkpoint-selection splits are not recorded" in flag
               for flag in result["protocol_flags"])


def test_rerun_with_overwrite_reproduces_numeric_outputs(tmp_path):
    first_args = make_args(tmp_path)
    run(first_args)
    names = (
        "metrics_per_seed_v1.csv", "metrics_summary.csv", "calibration_summary.csv",
        "ood_subgroup_v1.csv", "participant_bootstrap_v1.csv", "bootstrap_summary_v1.csv",
        "temperature_fits_v1.csv", "temperature_invariance_v1.csv",
    )
    original = {
        name: (tmp_path / "results" / name).read_bytes()
        for name in names
    }
    second_args = make_args(tmp_path, overwrite=True)
    run(second_args)
    for name in names:
        rerun = (tmp_path / "results" / name).read_bytes()
        assert original[name] == rerun, name
    notes = (tmp_path / "report" / "analysis_notes_v1.md").read_text(encoding="utf-8")
    assert "participant rows" in notes
