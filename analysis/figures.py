"""Figure data and publication figure generation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from analysis.common import safe_name, write_frame
from analysis.contracts import DETECTION_SELECTIONS, TEST_SPLITS
from evaluation.plots import (
    confidence_distribution_data,
    detection_curve_data,
    plot_confidence_distribution,
    plot_detection_curve,
)
from evaluation.selective import plot_risk_coverage
from evaluation.temperature import plot_temperature_reliability


def _filter_run(frame: pd.DataFrame, seed: int, checkpoint: str, **filters: Any) -> pd.DataFrame:
    selected = frame.loc[frame["seed"].eq(seed) & frame["checkpoint_id"].eq(checkpoint)]
    for column, value in filters.items():
        selected = selected.loc[selected[column].eq(value)]
    return selected


def build_detection_support(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    curves_frames: list[pd.DataFrame] = []
    detection_summary_frames: list[pd.DataFrame] = []
    confidence_frames: list[pd.DataFrame] = []
    runs = predictions[["seed", "checkpoint_id"]].drop_duplicates().sort_values(
        ["seed", "checkpoint_id"]
    ).itertuples(index=False, name=None)
    for seed, checkpoint in runs:
        one = predictions.loc[
            predictions["seed"].eq(seed) & predictions["checkpoint_id"].eq(checkpoint)
        ]
        for analysis, split, group in DETECTION_SELECTIONS:
            curves, summary = detection_curve_data(
                one, analysis=analysis, split=split, diagnostic_group=group,
            )
            curves_frames.append(curves)
            detection_summary_frames.append(summary)
            confidence_frames.append(confidence_distribution_data(
                one, analysis=analysis, split=split, diagnostic_group=group,
            ))
    return (
        pd.concat(curves_frames, ignore_index=True),
        pd.concat(detection_summary_frames, ignore_index=True),
        pd.concat(confidence_frames, ignore_index=True),
    )


def build_figures(
    predictions: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    out_dir: Path,
) -> tuple[list[Path], list[str]]:
    figures_dir = out_dir / "figures"
    figure_data_dir = out_dir / "figure_data_v1"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_data_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    skipped: list[str] = []

    write_frame(tables["detection_curves"], figure_data_dir / "detection_curves_v1.csv")
    write_frame(tables["detection_summary"], figure_data_dir / "detection_summary_v1.csv")
    write_frame(tables["confidence"], figure_data_dir / "confidence_distribution_v1.csv")
    write_frame(tables["reliability_bins"], figure_data_dir / "reliability_bins_v1.csv")
    write_frame(tables["risk_curves"], figure_data_dir / "risk_coverage_curves_v1.csv")

    for split in TEST_SPLITS:
        curves = tables["risk_curves"].loc[tables["risk_curves"]["split"].eq(split)]
        path = figures_dir / f"risk_coverage_{split}.png"
        written.append(plot_risk_coverage(curves, path))

    runs = predictions[["seed", "checkpoint_id"]].drop_duplicates().sort_values(
        ["seed", "checkpoint_id"]
    ).itertuples(index=False, name=None)
    for seed, checkpoint in runs:
        label = f"seed{int(seed):02d}_{safe_name(checkpoint)}"
        for split in TEST_SPLITS:
            bins = _filter_run(tables["reliability_bins"], int(seed), str(checkpoint), split=split)
            if bins.empty:
                skipped.append(f"reliability {split} seed={seed}: no bins")
                continue
            path = figures_dir / f"reliability_{split}_{label}.png"
            written.append(plot_temperature_reliability(
                bins, path,
                title=f"Reliability before/after T | {split} | seed {seed} | {checkpoint}",
            ))

        for analysis, split, group in DETECTION_SELECTIONS:
            cohort = split if analysis == "error" else group
            summary = _filter_run(
                tables["detection_summary"], int(seed), str(checkpoint),
                analysis=analysis, cohort=cohort,
            )
            if summary.empty:
                skipped.append(f"{analysis} {cohort} seed={seed}: no summary row")
                continue
            meta = summary.iloc[0]
            reason = str(meta.get("undefined_reason", "") or "")
            curves = _filter_run(
                tables["detection_curves"], int(seed), str(checkpoint),
                analysis=analysis, cohort=cohort,
            )
            for kind in ("roc", "pr"):
                if curves.empty or curves.loc[curves["curve"].eq(kind)].empty:
                    skipped.append(
                        f"{analysis} {cohort} {kind} seed={seed}: "
                        + (reason or "no curve coordinates")
                    )
                    continue
                path = figures_dir / f"{analysis}_{safe_name(cohort)}_{kind}_{label}.png"
                written.append(plot_detection_curve(
                    curves, summary, path, kind=kind,
                ))
            confidence = _filter_run(
                tables["confidence"], int(seed), str(checkpoint),
                analysis=analysis, cohort=cohort,
            )
            if confidence.empty:
                skipped.append(f"{analysis} {cohort} confidence seed={seed}: no observations")
            else:
                path = figures_dir / f"{analysis}_{safe_name(cohort)}_msp_{label}.png"
                written.append(plot_confidence_distribution(confidence, path))
    return written, skipped
