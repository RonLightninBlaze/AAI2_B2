"""Task 3 Step 8: per-checkpoint temperature scaling, fitted on calibration ONLY.

Frozen project conventions:
  - Two raw logits are ordered [TD, ASD], with diagnostic labels 0=TD, 1=ASD.
  - Fit one positive scalar T per (seed, checkpoint_id), minimizing calibration NLL.
  - NEVER use validation/id_test/shift_test labels or logits to choose T.
  - Report unscaled and scaled NLL, binary Brier, 5-quantile confidence ECE
    on id_test and shift_test separately; no seed pooling.
  - Positive error label = incorrect; positive shift label = shift_test.
    Detection score = 1-MSP. Binary MSP AUROC/AP is invariant to T>0
    except for ties caused by finite precision.

Additional module (no modification to Step 7 calibration.py required).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, average_precision_score

from evaluation.calibration import (
    DEFAULT_ECE_BINS, calibration_metrics, reliability_bins,
)
from evaluation.probabilities import softmax_two_logits
from evaluation.schema import read_and_validate_predictions, validate_predictions

LOG_T_BOUNDS = (-6.0, 6.0)  # T in roughly [0.0025, 403]; finite search domain
TEST_SPLITS = ("id_test", "shift_test")


def _raw_arrays(group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return (group["y_true"].to_numpy(dtype=np.int64),
            group[["logit_td", "logit_asd"]].to_numpy(dtype=np.float64))


def _nll_at_log_temperature(log_t: float, z: np.ndarray, y: np.ndarray) -> float:
    """Mean NLL using logaddexp; never log(softmax) or test-set statistics."""
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        scaled = z / np.exp(log_t)
        if not np.isfinite(scaled).all():
            return float("inf")
        value = np.mean(np.logaddexp(scaled[:, 0], scaled[:, 1]) -
                        scaled[np.arange(len(y)), y])
    return float(value)


def fit_temperature(
    calibration_logits: np.ndarray,
    calibration_y_true: Sequence[int] | np.ndarray,
    *,
    log_t_bounds: tuple[float, float] = LOG_T_BOUNDS,
) -> dict:
    """Fit one positive T using ONLY an explicitly supplied calibration subset.

    No optimization, initialization, or threshold selection uses test data.
    Returns fit diagnostics and flags bound-limited solutions. If numerical
    optimization is worse than T=1, fails loudly rather than reporting a
    supposedly calibrated result.

    The bounds constrain a potentially non-finite/unidentifiable optimum;
    a boundary warning is not proof that the fitted T is an interior optimum.
    """
    # Reuse Step 7's validated input semantics, including raw-logit shape.
    baseline = calibration_metrics(calibration_y_true, calibration_logits)
    y = np.asarray(calibration_y_true, dtype=np.int64)
    z = np.asarray(calibration_logits, dtype=np.float64)
    try:
        low, high = map(float, log_t_bounds)
    except (TypeError, ValueError) as exc:
        raise ValueError("log_t_bounds must contain two finite floats.") from exc
    if not (np.isfinite(low) and np.isfinite(high) and low < 0 < high):
        raise ValueError("log_t_bounds must be finite, increasing, and include log(T=1)=0.")
    if low < -30 or high > 30:
        raise ValueError("log_t_bounds must stay within [-30, 30] to avoid numerical instability.")

    result = minimize_scalar(
        lambda u: _nll_at_log_temperature(float(u), z, y),
        bounds=(low, high), method="bounded", options={"xatol": 1e-10, "maxiter": 1000},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Temperature fit did not converge: {result.message}")

    candidate_t = float(np.exp(result.x))
    after = float(_nll_at_log_temperature(float(result.x), z, y))
    before = float(baseline["nll"])
    if after > before + 1e-8:
        raise RuntimeError(
            f"Temperature fit worsened calibration NLL: {after:.8g} > {before:.8g}."
        )
    # A perfectly flat objective (all equal logits) has no identifiable T.
    # An all-correct/all-incorrect subset can have no finite unconstrained optimum.
    warning = ""
    margins = z[np.arange(len(y)), y] - z[np.arange(len(y)), 1 - y]
    if np.all(margins == 0):
        warning = "All calibration logits are tied: temperature is unidentifiable."
    elif np.all(margins >= 0):
        warning = ("No finite unconstrained NLL optimum: all non-tied "
                   "calibration cases are correct; T may tend toward zero (boundary).")
    elif np.all(margins <= 0):
        warning = ("All non-tied calibration predictions are incorrect; the "
                   "optimum may favor a very large T (boundary).")
    if min(float(result.x) - low, high - float(result.x)) < 1e-3:
        warning = (warning + " " if warning else "") + (
            "Optimum near log-T bound: optimum may lie outside the search range.")
    if after >= before - 1e-12:
        warning = (warning + " " if warning else "") + "No material NLL improvement over T=1."
        candidate_t = 1.0
        after = before

    return {
        "temperature": candidate_t,
        "fit_split": "calibration",
        "n_calibration": int(len(y)),
        "calibration_nll_before": before,
        "calibration_nll_after": after,
        "optimizer": "scipy.optimize.minimize_scalar(method=bounded, optimize_log_T)",
        "optimizer_success": bool(result.success),
        "optimizer_nfev": int(result.nfev),
        "optimizer_message": str(result.message),
        "log_t_bound_low": low,
        "log_t_bound_high": high,
        "fit_warning": warning,
    }


def _validate_test_splits(splits: Sequence[str]) -> tuple[str, ...]:
    if isinstance(splits, (str, bytes)):
        raise ValueError("splits must be a sequence of test split names.")
    try:
        names = tuple(splits)
    except TypeError as exc:
        raise ValueError("splits must be a sequence of test split names.") from exc
    if not names or len(set(names)) != len(names) or set(names) - set(TEST_SPLITS):
        raise ValueError("Evaluation splits must be distinct names from ('id_test', 'shift_test').")
    return names


def fit_temperatures(predictions: pd.DataFrame) -> pd.DataFrame:
    """One independent temperature per seed+checkpoint, using calibration ONLY.

    Validates all rows first, then selects rows whose split == 'calibration'.
    Missing calibration data raises, and other splits never enter the optimizer.
    """
    df = validate_predictions(predictions)
    rows = []
    for (seed, checkpoint), run in df.groupby(["seed", "checkpoint_id"], sort=True):
        cal = run.loc[run["split"] == "calibration"]
        if cal.empty:
            raise ValueError(f"Missing 'calibration' split for seed={seed}, checkpoint={checkpoint!r}.")
        y, z = _raw_arrays(cal)
        rows.append({"seed": int(seed), "checkpoint_id": str(checkpoint),
                     **fit_temperature(z, y)})
    return pd.DataFrame.from_records(rows)


def temperature_calibration_report(
    predictions: pd.DataFrame,
    *,
    splits: Sequence[str] = TEST_SPLITS,
    n_bins: int = DEFAULT_ECE_BINS,
) -> pd.DataFrame:
    """Before/after NLL, binary Brier, and ECE on test splits, for each model.

    The fitted temperature comes solely from the associated calibration split.
    Produces one row per (seed, checkpoint_id, split), not per participant.
    """
    requested = _validate_test_splits(splits)
    df = validate_predictions(predictions)
    fitted = fit_temperatures(df).set_index(["seed", "checkpoint_id"])
    rows = []
    for (seed, checkpoint), run in df.groupby(["seed", "checkpoint_id"], sort=True):
        fit = fitted.loc[(seed, checkpoint)]
        t = float(fit["temperature"])
        for split in requested:
            group = run.loc[run["split"] == split]
            if group.empty:
                raise ValueError(f"Missing {split!r} for seed={seed}, checkpoint={checkpoint!r}.")
            y, z = _raw_arrays(group)
            original = calibration_metrics(y, z, temperature=1.0, n_bins=n_bins)
            scaled = calibration_metrics(y, z, temperature=t, n_bins=n_bins)
            rows.append({
                "seed": int(seed), "checkpoint_id": str(checkpoint), "split": split,
                "n": len(group), "temperature": t, "fit_split": "calibration",
                "n_calibration": int(fit["n_calibration"]),
                "calibration_nll_before": float(fit["calibration_nll_before"]),
                "calibration_nll_after": float(fit["calibration_nll_after"]),
                "nll_before": original["nll"], "nll_after": scaled["nll"],
                "brier_binary_before": original["brier_binary"],
                "brier_binary_after": scaled["brier_binary"],
                "ece_before": original["ece"], "ece_after": scaled["ece"],
                "ece_bins_actual_before": original["ece_bins_actual"],
                "ece_bins_actual_after": scaled["ece_bins_actual"],
                "ece_bins_requested": original["ece_bins_requested"],
                "ece_strategy": original["ece_strategy"],
                "optimizer_success": bool(fit["optimizer_success"]),
                "fit_warning": str(fit["fit_warning"]),
            })
    return pd.DataFrame.from_records(rows)


def temperature_reliability_report(
    predictions: pd.DataFrame,
    *,
    splits: Sequence[str] = TEST_SPLITS,
    n_bins: int = DEFAULT_ECE_BINS,
) -> pd.DataFrame:
    """Per-bin confidence reliability data before/after temperature scaling."""
    requested = _validate_test_splits(splits)
    df = validate_predictions(predictions)
    fitted = fit_temperatures(df).set_index(["seed", "checkpoint_id"])
    rows = []
    for (seed, checkpoint), run in df.groupby(["seed", "checkpoint_id"], sort=True):
        t = float(fitted.loc[(seed, checkpoint), "temperature"])
        for split in requested:
            group = run.loc[run["split"] == split]
            if group.empty:
                raise ValueError(f"Missing {split!r} for seed={seed}, checkpoint={checkpoint!r}.")
            y, z = _raw_arrays(group)
            for stage, temp in (("before", 1.0), ("after", t)):
                bins = reliability_bins(y, z, temperature=temp, n_bins=n_bins)
                bins.insert(0, "temperature", temp)
                bins.insert(0, "stage", stage)
                bins.insert(0, "split", split)
                bins.insert(0, "checkpoint_id", str(checkpoint))
                bins.insert(0, "seed", int(seed))
                rows.append(bins)
    return pd.concat(rows, ignore_index=True)


def plot_temperature_reliability(
    bins: pd.DataFrame,
    output_path: str | Path,
    *,
    title: str = "Confidence reliability before vs after temperature scaling",
) -> Path:
    """Draw one seed/checkpoint/split before-and-after plot, never pool runs."""
    needed = {"seed", "checkpoint_id", "split", "stage", "mean_confidence", "accuracy", "n"}
    if not isinstance(bins, pd.DataFrame) or bins.empty or not needed.issubset(bins.columns):
        raise ValueError("Expected nonempty before/after reliability data.")
    if len(bins[["seed", "checkpoint_id", "split"]].drop_duplicates()) != 1:
        raise ValueError("Plot exactly one seed/checkpoint/split at a time.")
    if set(bins["stage"]) != {"before", "after"}:
        raise ValueError("Plot requires both before and after calibration bins.")
    values = bins[["mean_confidence", "accuracy", "n"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values[:, 2] <= 0):
        raise ValueError("Invalid confidence, accuracy, or bin counts.")
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7, 5.5), constrained_layout=True)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.5", label="Perfect calibration")
    for stage, marker in (("before", "o"), ("after", "s")):
        subset = bins.loc[bins["stage"] == stage].sort_values("mean_confidence")
        ax.plot(subset["mean_confidence"], subset["accuracy"],
                marker=marker, label=f"{stage.capitalize()} T scaling")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence (MSP)",
           ylabel="Empirical accuracy", title=title)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    return out


def _detector_scores(logits: np.ndarray, temperature: float) -> np.ndarray:
    return 1.0 - softmax_two_logits(logits, temperature=temperature).max(axis=1)


def _paired_ranking_metrics(labels: np.ndarray, z: np.ndarray, t: float) -> tuple[float, float, float, float]:
    before = _detector_scores(z, 1.0)
    after = _detector_scores(z, t)
    return (float(roc_auc_score(labels, before)),
            float(roc_auc_score(labels, after)),
            float(average_precision_score(labels, before)),
            float(average_precision_score(labels, after)))


def temperature_invariance_report(predictions: pd.DataFrame, *, tolerance: float = 1e-12) -> pd.DataFrame:
    """Check error and shift detector AUROC/AP ranking invariance after T fit.

    This check does NOT optimize anything from test sets. It checks a
    mathematical invariant. Undefined cases have NaN metrics and a reason.
    Differences beyond tolerance raise: inspect finite-precision ties before
    interpreting the results. The same check should be done for each seed.
    """
    df = validate_predictions(predictions)
    fitted = fit_temperatures(df).set_index(["seed", "checkpoint_id"])
    rows = []
    for (seed, checkpoint), run in df.groupby(["seed", "checkpoint_id"], sort=True):
        t = float(fitted.loc[(seed, checkpoint), "temperature"])
        groups = {}
        for split in TEST_SPLITS:
            group = run.loc[run["split"] == split]
            if group.empty:
                raise ValueError(f"Missing {split!r} for seed={seed}, checkpoint={checkpoint!r}.")
            groups[split] = group
            y, z = _raw_arrays(group)
            error = (np.argmax(z, axis=1) != y).astype(int)
            yield_key = f"error_{split}"
            yield_data = (error, z)
            if len(np.unique(error)) == 2:
                rows.append(_invariance_row(seed, checkpoint, yield_key, yield_data, t, tolerance))
            else:
                rows.append(_undefined_invariance(seed, checkpoint, yield_key, t, "no errors or all errors"))

        for name, diagnostic in (("shift_overall", None), ("shift_TD", 0), ("shift_ASD", 1)):
            id_group, shifted_group = groups["id_test"], groups["shift_test"]
            if diagnostic is not None:
                id_group = id_group.loc[id_group["y_true"] == diagnostic]
                shifted_group = shifted_group.loc[shifted_group["y_true"] == diagnostic]
            if id_group.empty or shifted_group.empty:
                rows.append(_undefined_invariance(seed, checkpoint, name, t,
                                                   "one population absent from subgroup"))
                continue
            labels = np.r_[np.zeros(len(id_group), dtype=int), np.ones(len(shifted_group), dtype=int)]
            z = np.vstack([_raw_arrays(id_group)[1], _raw_arrays(shifted_group)[1]])
            rows.append(_invariance_row(seed, checkpoint, name, (labels, z), t, tolerance))
    return pd.DataFrame.from_records(rows)


def _undefined_invariance(seed, checkpoint, analysis, t, reason):
    return {"seed": int(seed), "checkpoint_id": str(checkpoint), "analysis": analysis,
            "temperature": float(t), "auroc_before": np.nan, "auroc_after": np.nan,
            "aupr_before": np.nan, "aupr_after": np.nan, "invariant": np.nan,
            "undefined_reason": reason}


def _invariance_row(seed, checkpoint, analysis, data, t, tolerance):
    labels, z = data
    roc0, roc1, ap0, ap1 = _paired_ranking_metrics(labels, z, t)
    ok = abs(roc0 - roc1) <= tolerance and abs(ap0 - ap1) <= tolerance
    if not ok:
        raise AssertionError(
            f"Binary MSP ranking invariant failed for seed={seed}, checkpoint={checkpoint!r}, "
            f"analysis={analysis!r}. Possible numerical softmax saturation/ties. "
            f"AUROC {roc0} vs {roc1}; AP {ap0} vs {ap1}."
        )
    return {"seed": int(seed), "checkpoint_id": str(checkpoint), "analysis": analysis,
            "temperature": float(t), "auroc_before": roc0, "auroc_after": roc1,
            "aupr_before": ap0, "aupr_after": ap1, "invariant": True,
            "undefined_reason": ""}


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 8: temperature scaling fitted on calibration split ONLY")
    parser.add_argument("csv_file", type=Path, help="Canonical prediction fixture/production CSV")
    parser.add_argument("--output", type=Path, help="Save pre/post test calibration metrics CSV")
    parser.add_argument("--fits-output", type=Path, help="Save per-model temperature fitting diagnostics CSV")
    parser.add_argument("--bins-output", type=Path, help="Save pre/post reliability-bin CSV")
    parser.add_argument("--plot-output", type=Path, help="Save one before/after reliability diagram")
    parser.add_argument("--invariance-output", type=Path, help="Save per-seed MSP AUROC/AP invariance checks")
    parser.add_argument("--seed", type=int, help="Limit reports to one model seed")
    parser.add_argument("--split", choices=TEST_SPLITS, help="Limit report/plot to one test split")
    parser.add_argument("--bins", type=int, default=DEFAULT_ECE_BINS)
    args = parser.parse_args()
    if args.plot_output and (args.seed is None or args.split is None):
        parser.error("--plot-output needs --seed and --split to select one model and split")
    df = read_and_validate_predictions(args.csv_file)
    if args.seed is not None:
        df = df.loc[df["seed"] == args.seed].copy()
        if df.empty:
            parser.error(f"No data for seed {args.seed}")
    requested = (args.split,) if args.split else TEST_SPLITS
    report = temperature_calibration_report(df, splits=requested, n_bins=args.bins)
    cols = ["seed", "checkpoint_id", "split", "temperature", "nll_before", "nll_after",
            "brier_binary_before", "brier_binary_after", "ece_before", "ece_after"]
    print(report[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    fits = fit_temperatures(df)
    for row in fits.itertuples():
        if row.fit_warning:
            print(f"WARNING seed={row.seed}, checkpoint={row.checkpoint_id}: {row.fit_warning}")
    targets = ((args.output, report), (args.fits_output, fits))
    for path, table in targets:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False)
            print(f"Wrote {path}")
    if args.bins_output or args.plot_output:
        bins = temperature_reliability_report(df, splits=requested, n_bins=args.bins)
        if args.bins_output:
            args.bins_output.parent.mkdir(parents=True, exist_ok=True)
            bins.to_csv(args.bins_output, index=False)
            print(f"Wrote {args.bins_output}")
        if args.plot_output:
            if len(bins[["seed", "checkpoint_id", "split"]].drop_duplicates()) != 1:
                parser.error("Multiple checkpoints for selected seed: choose one for plotting")
            plot_temperature_reliability(bins, args.plot_output)
            print(f"Wrote {args.plot_output}")
    if args.invariance_output:
        invariants = temperature_invariance_report(df)
        args.invariance_output.parent.mkdir(parents=True, exist_ok=True)
        invariants.to_csv(args.invariance_output, index=False)
        print(f"Wrote {args.invariance_output}; {int(invariants['invariant'].fillna(False).sum())} invariant cases checked")


if __name__ == "__main__":
    main()
