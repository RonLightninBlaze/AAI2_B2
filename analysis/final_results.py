"""End-to-end final results analysis pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from analysis.common import relative_path, sha256_file, write_frame
from analysis.contracts import DETECTION_SELECTIONS
from analysis.figures import build_detection_support, build_figures
from analysis.provenance import (
    load_config,
    read_predictions,
    read_split_manifest,
    read_task4_release_manifest,
    read_task5_run_manifest,
    reconcile_inputs,
)
from analysis.reporting import write_reports, write_run_manifest
from analysis.summaries import (
    build_bootstrap_tables,
    build_calibration_summary,
    build_metrics_per_seed,
    summarize_per_seed,
)
from evaluation.calibration import calibration_report
from evaluation.classification import classification_report
from evaluation.detection import error_detection_report, shift_detection_report
from evaluation.selective import risk_coverage_report, risk_coverage_rows
from evaluation.temperature import (
    fit_temperatures,
    temperature_calibration_report,
    temperature_invariance_report,
    temperature_reliability_report,
)


def run(args: argparse.Namespace) -> dict[str, Any]:
    config_path = Path(args.config).resolve()
    manifest_path = Path(args.manifest).resolve()
    release_manifest_path = Path(args.release_manifest).resolve()
    prediction_manifest_path = Path(args.run_manifest).resolve()
    out_dir = Path(args.out_dir).resolve()
    report_dir = Path(args.report_dir).resolve()
    run_manifest_out = Path(args.run_manifest_out).resolve()

    config = load_config(config_path)
    frozen_resamples = int(config["uncertainty"]["bootstrap_resamples"])
    bootstrap_seed = int(config["uncertainty"]["bootstrap_seed"])
    n_resamples = frozen_resamples if args.resamples is None else int(args.resamples)
    if n_resamples < 1:
        raise ValueError("--resamples must be positive.")
    if n_resamples != frozen_resamples and not args.allow_reduced_resamples:
        raise ValueError(
            f"Frozen bootstrap resamples are {frozen_resamples}; use --allow-reduced-resamples "
            "only for explicit smoke checks."
        )

    expected_files = [
        out_dir / "metrics_per_seed_v1.csv",
        out_dir / "metrics_summary.csv",
        out_dir / "calibration_summary.csv",
        out_dir / "ood_subgroup_v1.csv",
        report_dir / "analysis_notes_v1.md",
        report_dir / "final_results_interpretation_v1.md",
        run_manifest_out,
    ]
    if not args.overwrite:
        existing = [p for p in expected_files if p.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing final-analysis outputs: "
                + ", ".join(relative_path(p) for p in existing)
            )

    config_hash = sha256_file(config_path)
    manifest_hash = sha256_file(manifest_path)
    release_manifest_hash = sha256_file(release_manifest_path)
    prediction_manifest_hash = sha256_file(prediction_manifest_path)
    prediction_manifest, entries = read_task5_run_manifest(prediction_manifest_path)
    manifest = read_split_manifest(manifest_path)
    release_manifest = read_task4_release_manifest(release_manifest_path)
    predictions = read_predictions(entries, args.predictions)
    reconciliation = reconcile_inputs(
        predictions, manifest, prediction_manifest, entries,
        manifest_path=manifest_path, manifest_hash=manifest_hash,
        release_manifest_path=release_manifest_path,
        release_manifest_hash=release_manifest_hash,
        release_manifest=release_manifest,
        min_seeds=int(args.min_seeds),
    )

    ece_bins = int(config["calibration"]["ece_bins"])
    classification = classification_report(predictions)
    error = error_detection_report(predictions)
    shift = shift_detection_report(predictions)
    selective = risk_coverage_report(predictions)
    risk_curves = risk_coverage_rows(predictions)
    calibration = calibration_report(predictions, n_bins=ece_bins)
    temperature_fits = fit_temperatures(predictions)
    temperature = temperature_calibration_report(predictions, n_bins=ece_bins)
    invariance = temperature_invariance_report(predictions)
    reliability_bins = temperature_reliability_report(predictions, n_bins=ece_bins)
    detection_curves, detection_summary, confidence = build_detection_support(predictions)

    bootstrap_intervals, bootstrap_summary = build_bootstrap_tables(
        predictions, n_resamples=n_resamples, bootstrap_seed=bootstrap_seed,
    )

    metrics_tables = {
        "classification": classification,
        "error": error,
        "shift": shift,
        "selective": selective,
        "calibration": calibration,
        "temperature": temperature,
        "temperature_fits": temperature_fits,
    }
    metrics_per_seed = build_metrics_per_seed(metrics_tables)
    metrics_summary = summarize_per_seed(metrics_per_seed)
    calibration_summary = build_calibration_summary(metrics_tables)
    ood_subgroup = shift.loc[shift["diagnostic_group"].isin(("TD", "ASD"))].copy()

    written_tables = [
        out_dir / "metrics_per_seed_v1.csv",
        out_dir / "metrics_summary.csv",
        out_dir / "calibration_summary.csv",
        out_dir / "ood_subgroup_v1.csv",
        out_dir / "participant_bootstrap_v1.csv",
        out_dir / "bootstrap_summary_v1.csv",
        out_dir / "classification_per_seed_v1.csv",
        out_dir / "error_detection_per_seed_v1.csv",
        out_dir / "shift_detection_per_seed_v1.csv",
        out_dir / "risk_coverage_per_seed_v1.csv",
        out_dir / "calibration_unscaled_per_seed_v1.csv",
        out_dir / "temperature_fits_v1.csv",
        out_dir / "temperature_calibration_v1.csv",
        out_dir / "temperature_invariance_v1.csv",
        out_dir / "risk_coverage_curves_v1.csv",
    ]
    output_frames = [
        metrics_per_seed,
        metrics_summary,
        calibration_summary,
        ood_subgroup,
        bootstrap_intervals,
        bootstrap_summary,
        classification,
        error,
        shift,
        selective,
        calibration,
        temperature_fits,
        temperature,
        invariance,
        risk_curves,
    ]
    for frame, path in zip(output_frames, written_tables):
        write_frame(frame, path)

    all_tables = {
        "classification": classification,
        "error": error,
        "shift": shift,
        "selective": selective,
        "calibration": calibration,
        "temperature": temperature,
        "temperature_fits": temperature_fits,
        "detection_curves": detection_curves,
        "detection_summary": detection_summary,
        "confidence": confidence,
        "reliability_bins": reliability_bins,
        "risk_curves": risk_curves,
        "paths": written_tables,
    }
    figures, skipped_figures = build_figures(predictions, all_tables, out_dir)

    report_paths = write_reports(
        report_dir=report_dir,
        config_path=config_path,
        config_hash=config_hash,
        run_manifest_path=prediction_manifest_path,
        run_manifest=prediction_manifest,
        entries=entries,
        manifest_path=manifest_path,
        manifest_hash=manifest_hash,
        reconciliation=reconciliation,
        tables=all_tables,
        metrics_summary=metrics_summary,
        bootstrap_summary=bootstrap_summary,
        figures=figures,
        skipped_figures=skipped_figures,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    status = "PASS_WITH_PROTOCOL_FLAGS" if reconciliation["protocol_flags"] else "PASS"
    evaluation_manifest = write_run_manifest(
        run_manifest_out,
        config_path=config_path,
        config_hash=config_hash,
        run_manifest_path=prediction_manifest_path,
        run_manifest_hash=prediction_manifest_hash,
        prediction_manifest=prediction_manifest,
        manifest_path=manifest_path,
        manifest_hash=manifest_hash,
        entries=entries,
        reconciliation=reconciliation,
        tables=all_tables,
        metrics_summary=metrics_summary,
        figures=figures,
        skipped_figures=skipped_figures,
        report_paths=report_paths,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
        status=status,
    )
    return {
        "status": status,
        "scope": reconciliation["scope"],
        "runs": reconciliation["counts"]["runs"],
        "participants_per_run": reconciliation["counts"]["expected_evaluation_ids_per_run"],
        "figures": len(figures),
        "skipped_figures": len(skipped_figures),
        "out_dir": relative_path(out_dir),
        "evaluation_manifest": relative_path(evaluation_manifest),
        "reports": [relative_path(p) for p in report_paths],
        "protocol_flags": reconciliation["protocol_flags"],
    }
