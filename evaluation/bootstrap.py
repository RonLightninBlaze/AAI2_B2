"""Task 3 Step 9: participant bootstrap intervals and cross-seed summaries.

Frozen design (Task 3 guide, section 11):
  * One inference row per participant per (seed, checkpoint_id, split).
  * Percentile CIs resample PARTICIPANTS WITH REPLACEMENT within ONE model.
    Repeated bootstrap draws of a subject are repeated observations, not new subjects.
  * Diagnostic metrics are stratified by y_true; error AUROC/AP by error
    status; shift metrics by split and diagnosis to preserve both populations.
  * Every score is recomputed from the sampled RAW LOGITS, not stored MSP.
  * Seed mean and sample SD are calculated across per-seed POINT estimates.
    Do not pool the same participant's predictions across model seeds.
  * If temperature-scaled calibration is requested, fit T on the ORIGINAL
    calibration split once per seed, and HOLD IT FIXED during test bootstraps.
  * Default 2,000 bootstrap resamples with reproducible seed 3102026.

Percentile intervals describe sampling variability conditional on the
observed population/stratum proportions and the fixed model/seed; they are
not confidence intervals for clinical performance or for all sources of
population/site shift. Seed SD describes variation across training runs, not
participant sampling uncertainty.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.calibration import calibration_metrics
from evaluation.classification import metrics_from_logits
from evaluation.detection import error_detection_metrics, shift_detection_metrics
from evaluation.schema import read_and_validate_predictions, validate_predictions
from evaluation.selective import risk_coverage_curve

DEFAULT_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 3102026
METRIC_CATALOG = {
    "classification": ("balanced_accuracy", "roc_auc", "macro_f1", "sensitivity", "specificity"),
    "error": ("error_auroc", "error_aupr", "error_rate"),
    "shift": ("shift_auroc", "shift_aupr"),
    "calibration": ("nll", "brier_binary", "ece",
                    "calibrated_nll", "calibrated_brier_binary", "calibrated_ece"),
    "selective": ("full_coverage_risk", "aurc_discrete"),
}
TEST_SPLITS = ("id_test", "shift_test")
SHIFT_GROUPS = {"overall": None, "TD": 0, "ASD": 1}


def _validate_parameters(n_resamples: int, seed: int, confidence_level: float) -> None:
    if isinstance(n_resamples, (bool, np.bool_)) or not isinstance(n_resamples, (int, np.integer)) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer (2000 is the documented default).")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("bootstrap_seed must be a nonnegative integer.")
    if not np.isfinite(confidence_level) or not (0 < confidence_level < 1):
        raise ValueError("confidence_level must lie strictly between 0 and 1.")


def _stratum_index_groups(rows: pd.DataFrame, columns: Sequence[str]) -> list[np.ndarray]:
    """Indices of the independent participant strata; keep original sizes fixed."""
    if not columns:
        return [np.arange(len(rows), dtype=np.int64)]
    missing = set(columns) - set(rows.columns)
    if missing:
        raise ValueError(f"Stratification columns missing: {sorted(missing)}")
    # Use stable sorting rather than pandas grouping behavior with NA.
    keys = list(zip(*(rows[c].tolist() for c in columns)))
    partitions: dict[tuple, list[int]] = {}
    for i, key in enumerate(keys):
        if any(pd.isna(v) for v in key):
            raise ValueError("Stratification columns cannot contain missing values.")
        partitions.setdefault(tuple(key), []).append(i)
    return [np.asarray(idx, dtype=np.int64) for _, idx in sorted(partitions.items())]


def bootstrap_metric(
    rows: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    strata_columns: Sequence[str] = (),
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence_level: float = 0.95,
) -> dict:
    """Percentile CI for one scalar metric, resampling participant rows.

    `rows` must contain ONE model run, and exactly one original record per
    participant. The caller must NOT pass mixed model seeds/checkpoints.
    The callback receives a resample DataFrame with potentially repeated
    subject IDs (as appropriate for sampling with replacement). Do NOT
    call the prediction schema validator inside the bootstrap callback.

    When the observed metric is undefined, CI is NA with an explanation.
    Any undefined resamples are counted, rather than silently invented.
    The CI is NA if fewer than 95% of resamples are defined.
    """
    _validate_parameters(n_resamples, bootstrap_seed, confidence_level)
    if not isinstance(rows, pd.DataFrame) or rows.empty or "subject_id" not in rows:
        raise ValueError("bootstrap_metric needs a nonempty participant DataFrame with subject_id.")
    if rows["subject_id"].isna().any() or rows["subject_id"].duplicated().any():
        raise ValueError("Original participant IDs must be unique and nonmissing within one model run.")
    # The function must operate on one model only. Other grouping columns may be
    # present but cannot vary (e.g. ID vs shift_test is allowed for OOD).
    for col in ("seed", "checkpoint_id"):
        if col in rows and rows[col].nunique() != 1:
            raise ValueError(f"bootstrap_metric cannot mix {col} values.")

    rows = rows.sort_values("subject_id", kind="stable").reset_index(drop=True)
    partitions = _stratum_index_groups(rows, tuple(strata_columns))

    def evaluate(frame: pd.DataFrame) -> float:
        result = float(statistic(frame))
        if not np.isfinite(result):
            return np.nan
        return result

    observed = evaluate(rows)
    output = {
        "estimate": observed, "ci_lower": np.nan, "ci_upper": np.nan,
        "n_participants": len(rows), "n_resamples": int(n_resamples),
        "n_valid_resamples": 0, "n_invalid_resamples": 0,
        "bootstrap_seed": int(bootstrap_seed),
        "confidence_level": float(confidence_level),
        "ci_method": "percentile", "bootstrap_unit": "participant",
        "stratification": ",".join(strata_columns) if strata_columns else "unstratified",
        "undefined_reason": "",
    }
    if not np.isfinite(observed):
        output["undefined_reason"] = "Metric is undefined on the original participant sample."
        return output

    rng = np.random.default_rng(bootstrap_seed)
    samples = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        sampled_idx = np.concatenate([rng.choice(group, size=len(group), replace=True)
                                      for group in partitions])
        # Duplicate participant rows are a NORMAL part of the bootstrap.
        # A private draw index keeps tied-confidence selective curves
        # deterministic without treating repeats as independent subjects.
        resample = rows.iloc[sampled_idx].copy().reset_index(drop=True)
        resample["_bootstrap_draw"] = np.arange(len(resample), dtype=np.int64)
        samples[i] = evaluate(resample)

    defined = samples[np.isfinite(samples)]
    output["n_valid_resamples"] = int(len(defined))
    output["n_invalid_resamples"] = int(len(samples) - len(defined))
    if len(defined) < np.ceil(0.95 * n_resamples):
        output["undefined_reason"] = (
            "Fewer than 95% of bootstrap resamples produced a defined metric; "
            "interval omitted. Review sample sizes and strata."
        )
    else:
        alpha = (1 - confidence_level) / 2
        output["ci_lower"], output["ci_upper"] = (
            float(x) for x in np.quantile(defined, [alpha, 1 - alpha])
        )
        if len(defined) != n_resamples:
            output["undefined_reason"] = (
                f"{n_resamples-len(defined)} resamples had undefined metrics and were excluded."
            )
    return output


def _logits(group: pd.DataFrame) -> np.ndarray:
    return group[["logit_td", "logit_asd"]].to_numpy(dtype=np.float64)


def _select_statistic(analysis: str, metric: str, *, temperature: float) -> Callable[[pd.DataFrame], float]:
    def run(rows: pd.DataFrame) -> float:
        y = rows["y_true"].to_numpy(dtype=np.int64)
        z = _logits(rows)
        if analysis == "classification":
            return metrics_from_logits(y, z)[metric]
        if analysis == "error":
            return error_detection_metrics(y, z)[metric]
        if analysis == "shift":
            id_z = _logits(rows.loc[rows["split"] == "id_test"])
            shift_z = _logits(rows.loc[rows["split"] == "shift_test"])
            return shift_detection_metrics(id_z, shift_z)[metric]
        if analysis == "calibration":
            key = metric.removeprefix("calibrated_")
            t = temperature if metric.startswith("calibrated_") else 1.0
            return calibration_metrics(y, z, temperature=t)[key]
        if analysis == "selective":
            if metric == "full_coverage_risk":
                return float(np.mean(np.argmax(z, axis=1) != y))
            # Sampled copies get unique, deterministic tie-break IDs.
            if "_bootstrap_draw" in rows.columns:
                ids = [f"{sid}~{int(j):08d}" for sid,j in zip(
                    rows["subject_id"], rows["_bootstrap_draw"]) ]
            else:
                ids = rows["subject_id"].astype(str).tolist()
            curve = risk_coverage_curve(y, z, subject_ids=ids)
            return float(curve["risk"].mean())
        raise AssertionError(f"Internal error: invalid analysis {analysis}")
    return run


def _default_strata(analysis: str, metric: str) -> tuple[str, ...]:
    if analysis == "shift":
        return ("split", "y_true")
    if analysis == "error" and metric in ("error_auroc", "error_aupr"):
        return ("is_error",)
    if analysis in ("classification", "calibration"):
        return ("y_true",)
    return ()


def bootstrap_report(
    predictions: pd.DataFrame,
    *,
    analysis: str = "classification",
    metric: str = "balanced_accuracy",
    split: str = "id_test",
    diagnostic_group: str = "overall",
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    """One bootstrap interval per model seed/checkpoint for a frozen metric.

    The same participants must occur in the selected evaluation population
    for EVERY seed. This is checked before making any seed-level summaries.
    Cross-seed aggregation is performed separately by `seed_summary`.
    """
    _validate_parameters(n_resamples, bootstrap_seed, confidence_level)
    if analysis not in METRIC_CATALOG or metric not in METRIC_CATALOG[analysis]:
        raise ValueError(f"Unsupported analysis/metric pair: {analysis!r}, {metric!r}. "
                         f"Valid metrics: {METRIC_CATALOG.get(analysis)}")
    if split not in TEST_SPLITS:
        raise ValueError(f"split must be one of {TEST_SPLITS}; never bootstrap calibration as test data.")
    if diagnostic_group not in SHIFT_GROUPS:
        raise ValueError(f"Unknown diagnostic_group: {diagnostic_group}")
    if analysis == "shift" and split != "id_test":
        raise ValueError("Shift analysis compares both id_test and shift_test; do not specify a split.")
    if analysis != "shift" and diagnostic_group != "overall":
        raise ValueError("diagnostic_group applies only to shift detection.")

    df = validate_predictions(predictions)
    models = df[["seed", "checkpoint_id"]].drop_duplicates()
    if models["seed"].duplicated().any():
        raise ValueError("Multiple checkpoints for one seed: select the final checkpoint before seed aggregation.")

    temperature_by_run: dict[tuple[int, str], float] = {}
    if analysis == "calibration" and metric.startswith("calibrated_"):
        # Temperature is learned only from the original calibration rows.
        # Its value is fixed across bootstrap test-set resamples.
        from evaluation.temperature import fit_temperatures
        fitted = fit_temperatures(df)
        temperature_by_run = {
            (int(r.seed), str(r.checkpoint_id)): float(r.temperature)
            for r in fitted.itertuples(index=False)
        }

    results = []
    reference_ids: set[str] | None = None
    for (seed, checkpoint), run in df.groupby(["seed", "checkpoint_id"], sort=True):
        if analysis == "shift":
            selected = run.loc[run["split"].isin(TEST_SPLITS)]
            if not set(TEST_SPLITS).issubset(set(selected["split"])):
                raise ValueError("Shift detection requires both id_test and shift_test for each seed.")
            label = SHIFT_GROUPS[diagnostic_group]
            if label is not None:
                selected = selected.loc[selected["y_true"] == label]
                # A missing class in either split is an undefined metric, not an exception.
        else:
            selected = run.loc[run["split"] == split]
            if selected.empty:
                raise ValueError(f"Missing {split} data for seed={seed}, checkpoint={checkpoint}.")

        current_ids = set(selected["subject_id"].tolist())
        if reference_ids is None:
            reference_ids = current_ids
        elif current_ids != reference_ids:
            raise ValueError("Participant sets differ between seeds; cannot compare per-seed results.")
        if selected.empty:
            raise ValueError("No participants in selected evaluation group.")
        if analysis == "shift" and selected["split"].nunique() < 2:
            # Allow downstream metric to return NA with the explicit reason.
            pass

        selected = selected.copy()
        if analysis == "error":
            selected["is_error"] = (np.argmax(_logits(selected), axis=1) !=
                                    selected["y_true"].to_numpy(dtype=np.int64)).astype(int)
        t = temperature_by_run.get((int(seed), str(checkpoint)), 1.0)
        statistic = _select_statistic(analysis, metric, temperature=t)
        result = bootstrap_metric(
            selected, statistic, strata_columns=_default_strata(analysis, metric),
            n_resamples=n_resamples, bootstrap_seed=bootstrap_seed,
            confidence_level=confidence_level,
        )
        results.append({
            "seed": int(seed), "checkpoint_id": str(checkpoint),
            "analysis": analysis, "metric": metric,
            "split": "id_test+shift_test" if analysis == "shift" else split,
            "diagnostic_group": diagnostic_group,
            "temperature": t if analysis == "calibration" else np.nan,
            "temperature_fit_split": "calibration" if metric.startswith("calibrated_") else "none",
            **result,
        })
    return pd.DataFrame.from_records(results)


def seed_summary(per_seed_report: pd.DataFrame) -> pd.DataFrame:
    """Mean and SAMPLE standard deviation (ddof=1) across independent seeds.

    Rows must be per-seed point estimates produced by bootstrap_report.
    Never pool/concatenate participant predictions from different seeds.
    Undefined seed metrics are not silently omitted: summary becomes NA.
    """
    required = {"seed", "checkpoint_id", "analysis", "metric", "split", "diagnostic_group", "estimate"}
    if not isinstance(per_seed_report, pd.DataFrame) or per_seed_report.empty or not required.issubset(per_seed_report.columns):
        raise ValueError(f"Expected a nonempty per-seed report with {sorted(required)}")
    keys = ["analysis", "metric", "split", "diagnostic_group"]
    out = []
    for values, group in per_seed_report.groupby(keys, sort=True):
        if group["seed"].duplicated().any():
            raise ValueError("A seed appears more than once for one metric; cannot count checkpoints as independent seeds.")
        estimates = pd.to_numeric(group["estimate"], errors="coerce").to_numpy(dtype=float)
        n = len(estimates)
        undefined = np.count_nonzero(~np.isfinite(estimates))
        if undefined:
            mean, sd = np.nan, np.nan
            reason = f"{undefined} seed estimates undefined; aggregation withheld."
        elif n == 1:
            mean, sd = float(estimates[0]), np.nan
            reason = "Only one seed: sample SD is undefined."
        else:
            mean, sd = float(np.mean(estimates)), float(np.std(estimates, ddof=1))
            reason = ""
        out.append(dict(zip(keys, values)) | {
            "n_seeds": n, "seed_mean": mean, "seed_std": sd,
            "std_convention": "sample_sd_ddof_1",
            "undefined_reason": reason,
        })
    return pd.DataFrame.from_records(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 9: participant bootstrap CI and seed mean/SD")
    parser.add_argument("csv_file", type=Path, help="Canonical predictions (e.g. synthetic fixture)")
    parser.add_argument("--analysis", choices=tuple(METRIC_CATALOG), default="classification")
    parser.add_argument("--metric", default="balanced_accuracy", help="Metric valid for selected analysis")
    parser.add_argument("--split", choices=TEST_SPLITS, default=None,
                        help="Evaluation split (not applicable to shift detection)")
    parser.add_argument("--group", choices=tuple(SHIFT_GROUPS), default="overall",
                        help="Shift-detection subgroup: overall, TD, or ASD")
    parser.add_argument("--resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--output", type=Path, help="Per-seed intervals CSV")
    parser.add_argument("--summary-output", type=Path, help="Cross-seed mean and sample-SD CSV")
    args = parser.parse_args()
    if args.analysis == "shift" and args.split is not None:
        parser.error("--split is not applicable to shift analysis; both test splits are compared.")
    df = read_and_validate_predictions(args.csv_file)
    intervals = bootstrap_report(
        df, analysis=args.analysis, metric=args.metric, split=args.split or "id_test",
        diagnostic_group=args.group, n_resamples=args.resamples,
        bootstrap_seed=args.bootstrap_seed,
    )
    summary = seed_summary(intervals)
    print("Per-seed estimates and participant-bootstrap percentile 95% CIs:")
    cols = ["seed", "checkpoint_id", "analysis", "metric", "split", "diagnostic_group",
            "n_participants", "estimate", "ci_lower", "ci_upper", "n_valid_resamples", "undefined_reason"]
    print(intervals[cols].to_string(index=False, na_rep="NA", float_format=lambda x: f"{x:.4f}"))
    print("\nSeparate seed summary (mean, sample SD; NOT participant-pooled CI):")
    print(summary[["analysis", "metric", "split", "diagnostic_group", "n_seeds",
                   "seed_mean", "seed_std", "undefined_reason"]].to_string(
                       index=False, na_rep="NA", float_format=lambda x: f"{x:.4f}"))
    for path, table in ((args.output, intervals), (args.summary_output, summary)):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False, na_rep="NA")
            print(f"Wrote {path}")


if __name__ == "__main__":
    main()
