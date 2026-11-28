"""Per-seed metric assembly, summaries, and bootstrap tables."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analysis.common import finite, run_id
from analysis.contracts import (
    BOOTSTRAP_SPECS,
    CALIBRATED_METRICS,
    CALIBRATION_METRICS,
    CLASSIFICATION_METRICS,
    ERROR_METRICS,
    SELECTIVE_METRICS,
    SHIFT_METRICS,
)
from evaluation.bootstrap import bootstrap_report, seed_summary


def _first_present(record: dict[str, Any], names: tuple[str, ...], default: Any = np.nan) -> Any:
    for name in names:
        if name in record:
            return record[name]
    return default


def _append_metric_rows(
    rows: list[dict[str, Any]],
    frame: pd.DataFrame,
    *,
    analysis: str,
    metrics: tuple[str, ...],
    split: str | None = None,
    split_column: str = "split",
    stage: str,
    positive_column: str | None = None,
    reason_column: str = "undefined_reason",
    metric_columns: dict[str, str] | None = None,
) -> None:
    for record in frame.to_dict("records"):
        seed = int(record["seed"])
        checkpoint = str(record["checkpoint_id"])
        row_split = str(record.get(split_column, split or "id_test+shift_test"))
        subgroup = record.get("diagnostic_group", "")
        reason = str(record.get(reason_column, "") or "")
        fit_warning = str(record.get("fit_warning", "") or "")
        if fit_warning:
            reason = (reason + "; " if reason else "") + fit_warning
        positive_n = finite(_first_present(record, (positive_column,) if positive_column else ()))
        temperature = finite(record.get("temperature"))
        n_value = _first_present(record, ("n", "n_total"), np.nan)
        for metric in metrics:
            value = finite(record.get((metric_columns or {}).get(metric, metric)))
            rows.append({
                "run_id": run_id(seed, checkpoint),
                "seed": seed,
                "checkpoint_id": checkpoint,
                "split": row_split,
                "subgroup": "" if subgroup is None else str(subgroup),
                "analysis": analysis,
                "metric": metric,
                "stage": stage,
                "value": value,
                "n": n_value,
                "positive_n": positive_n,
                "temperature": temperature,
                "status": "defined" if np.isfinite(value) else "undefined",
                "reason": reason,
            })


def build_metrics_per_seed(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    _append_metric_rows(
        rows, tables["classification"], analysis="classification", metrics=CLASSIFICATION_METRICS,
        stage="decision", positive_column="n_asd",
    )
    _append_metric_rows(
        rows, tables["error"], analysis="error", metrics=ERROR_METRICS,
        stage="uncalibrated", positive_column="n_incorrect",
    )
    _append_metric_rows(
        rows, tables["shift"], analysis="shift", metrics=SHIFT_METRICS,
        split="id_test+shift_test", stage="uncalibrated", positive_column="n_shift",
    )
    _append_metric_rows(
        rows, tables["selective"], analysis="selective", metrics=SELECTIVE_METRICS,
        stage="uncalibrated", positive_column="n_incorrect",
    )
    _append_metric_rows(
        rows, tables["calibration"], analysis="calibration", metrics=CALIBRATION_METRICS,
        stage="uncalibrated",
    )
    _append_metric_rows(
        rows, tables["temperature"], analysis="calibration", metrics=CALIBRATED_METRICS,
        stage="calibrated", reason_column="fit_warning",
        metric_columns={
            "nll": "nll_after",
            "brier_binary": "brier_binary_after",
            "ece": "ece_after",
        },
    )
    frame = pd.DataFrame.from_records(rows)
    if frame.empty:
        raise ValueError("No per-seed metrics were produced.")
    return frame


def summarize_per_seed(per_seed: pd.DataFrame) -> pd.DataFrame:
    keys = ["analysis", "metric", "split", "subgroup", "stage"]
    records: list[dict[str, Any]] = []
    for values, group in per_seed.groupby(keys, sort=True, dropna=False):
        if group["seed"].duplicated().any():
            raise ValueError("Multiple checkpoints per seed; cannot aggregate as independent seeds.")
        point = pd.to_numeric(group["value"], errors="coerce").to_numpy(dtype=float)
        n_defined = int(np.isfinite(point).sum())
        undefined_reason = "; ".join(
            sorted({r for r in group.loc[~np.isfinite(point), "reason"].tolist() if r})
        )
        if n_defined == 0:
            mean, std = np.nan, np.nan
        else:
            defined = point[np.isfinite(point)]
            mean = float(defined.mean())
            std = float(defined.std(ddof=1)) if len(defined) > 1 else np.nan
        records.append(dict(zip(keys, values)) | {
            "n_seeds": int(len(group)),
            "n_defined_seeds": n_defined,
            "seed_mean": mean,
            "seed_std": std,
            "seed_std_convention": "sample_sd_ddof_1",
            "aggregation": "per_seed_then_mean_sd",
            "undefined_reason": undefined_reason,
        })
    return pd.DataFrame.from_records(records)


def build_calibration_summary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    messages = tables["temperature_fits"][[
        "seed", "checkpoint_id", "optimizer_message",
    ]]
    merged = tables["temperature"].merge(messages, on=["seed", "checkpoint_id"], how="left",
                                         validate="many_to_one")
    columns = [
        "seed", "checkpoint_id", "split", "n", "temperature", "fit_split", "n_calibration",
        "calibration_nll_before", "calibration_nll_after", "optimizer_success",
        "nll_before", "nll_after", "brier_binary_before", "brier_binary_after",
        "ece_before", "ece_after", "ece_bins_requested", "ece_bins_actual_before",
        "ece_bins_actual_after", "ece_strategy", "fit_warning", "optimizer_message",
    ]
    return merged.loc[:, columns].sort_values(["seed", "checkpoint_id", "split"]).reset_index(drop=True)


def build_bootstrap_tables(
    predictions: pd.DataFrame, *, n_resamples: int, bootstrap_seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    intervals = []
    for analysis, metric, split, group in BOOTSTRAP_SPECS:
        intervals.append(bootstrap_report(
            predictions,
            analysis=analysis,
            metric=metric,
            split=split,
            diagnostic_group=group,
            n_resamples=n_resamples,
            bootstrap_seed=bootstrap_seed,
        ))
    combined = pd.concat(intervals, ignore_index=True)
    return combined, seed_summary(combined)
