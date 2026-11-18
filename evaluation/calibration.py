"""Task 3, Step 7: calibration metrics and reliability diagrams.

Frozen conventions (Task 3 guide, §§9–10):
* Class labels: 0=TD, 1=ASD, logits [TD, ASD].
* NLL: mean negative log probability of the TRUE class; evaluated with
  logaddexp for numerical stability, never with a naïve log(softmax).
* Binary Brier score: mean((p_asd - y_true)**2), NOT summed 2-class Brier.
* Confidence ECE: five equal-frequency (quantile) bins by DEFAULT;
  ECE = sum_b (n_b/N) * |accuracy_b - mean_confidence_b|.
* Duplicate confidence values are never split between bins; collapsed
  quantile boundaries and empty bins are removed and actual bins reported.
* Reports are separate for seed, checkpoint, and split. By default only
  id_test and shift_test are evaluated.

THIS MODULE DOES NOT FIT TEMPERATURES. Step 8 will fit a scalar using
calibration split ONLY and then pass the frozen T into these functions.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from evaluation.probabilities import softmax_two_logits
from evaluation.schema import read_and_validate_predictions, validate_predictions

DEFAULT_ECE_BINS = 5
DEFAULT_REPORT_SPLITS = ("id_test", "shift_test")
ALLOWED_CALIBRATION_SPLITS = frozenset(("calibration", "id_test", "shift_test"))


def _calibration_arrays(
    y_true: Sequence[int] | np.ndarray,
    logits: np.ndarray,
    *,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate diagnostic labels and compute p, MSP, and correctness."""
    try:
        y_raw = np.asarray(y_true, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("y_true must contain 0=TD or 1=ASD labels.") from exc
    if y_raw.ndim != 1 or y_raw.size == 0:
        raise ValueError("y_true must be a nonempty one-dimensional array.")
    if not np.isfinite(y_raw).all() or not np.isin(y_raw, [0, 1]).all():
        raise ValueError("y_true must contain only 0=TD or 1=ASD labels.")
    y = y_raw.astype(np.int64)
    p = softmax_two_logits(logits, temperature=temperature)  # validates logits and T
    if len(p) != len(y):
        raise ValueError(f"Length mismatch: {len(y)} labels and {len(p)} logit rows.")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    return y, p, p.max(axis=1), (np.argmax(scaled, axis=1) == y)


def _confidence_bins(
    confidence: np.ndarray,
    correct: np.ndarray,
    *,
    n_bins: int,
) -> pd.DataFrame:
    """Return actual nonempty equal-frequency confidence bins.

    Quantile cut positions are chosen by cumulative participant counts, but
    identical confidences are atomic (never split across bins). If there are
    fewer distinct confidences than requested bins, each distinct confidence
    gets one bin. Otherwise each requested quantile cut is moved to the
    closest boundary between distinct confidence values. Repeated choices
    collapse, producing only the actual nonempty bins.
    """
    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    unique_confidences, inverse, counts = np.unique(
        confidence, return_inverse=True, return_counts=True
    )
    if len(unique_confidences) <= n_bins:
        group_id = inverse
    else:
        cumulative = np.cumsum(counts)[:-1]
        targets = len(confidence) * np.arange(1, n_bins) / n_bins
        cut_ids = np.unique(np.abs(cumulative[:, None] - targets).argmin(axis=0))
        group_id = np.searchsorted(cut_ids, inverse, side="left")

    n = len(confidence)
    data: list[dict] = []
    for index, key in enumerate(np.unique(group_id), start=1):
        member = group_id == key
        count = int(member.sum())
        mean_conf = float(confidence[member].mean())
        accuracy = float(correct[member].mean())
        data.append({
            "bin_index": index,
            "bin_lower": float(confidence[member].min()),
            "bin_upper": float(confidence[member].max()),
            "n": count,
            "fraction": count / n,
            "mean_confidence": mean_conf,
            "accuracy": accuracy,
            "absolute_gap": abs(accuracy - mean_conf),
        })
    return pd.DataFrame.from_records(data)


def reliability_bins(
    y_true: Sequence[int] | np.ndarray,
    logits: np.ndarray,
    *,
    temperature: float = 1.0,
    n_bins: int = DEFAULT_ECE_BINS,
) -> pd.DataFrame:
    """Confidence reliability data, one row per actual nonempty bin.

    `mean_confidence` = mean MSP; `accuracy` = mean correctness. This is
    CONFIDENCE calibration, not p(ASD) versus ASD prevalence.
    """
    _, _, confidence, correct = _calibration_arrays(y_true, logits, temperature=temperature)
    return _confidence_bins(confidence, correct, n_bins=n_bins)


def calibration_metrics(
    y_true: Sequence[int] | np.ndarray,
    logits: np.ndarray,
    *,
    temperature: float = 1.0,
    n_bins: int = DEFAULT_ECE_BINS,
) -> dict:
    """Return NLL, binary Brier, ECE and bin counts for one independent group.

    Temperature is an externally provided parameter and is NEVER fitted
    here. NLL is evaluated in logit space (stable even if p_true underflows
    to zero), rather than clipping p_true and understating large losses.
    """
    y, p, confidence, correct = _calibration_arrays(y_true, logits, temperature=temperature)
    # Use the same temperature that the stable softmax validated.
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    log_normalizer = np.logaddexp(scaled[:, 0], scaled[:, 1])
    true_logits = scaled[np.arange(len(y)), y]
    nll = float(np.mean(log_normalizer - true_logits))
    brier = float(np.mean((p[:, 1] - y) ** 2))
    bins = _confidence_bins(confidence, correct, n_bins=n_bins)
    ece = float((bins["fraction"] * bins["absolute_gap"]).sum())
    return {
        "n": len(y),
        "nll": nll,
        "brier_binary": brier,
        "ece": ece,
        "ece_bins_requested": int(n_bins),
        "ece_bins_actual": len(bins),
        "ece_strategy": "quantile_confidence",
        "temperature": float(temperature),
    }


def _validate_report_splits(splits: Sequence[str]) -> tuple[str, ...]:
    if isinstance(splits, (str, bytes)):
        raise ValueError("splits must be a sequence, such as ['id_test'].")
    try:
        requested = tuple(splits)
    except TypeError as exc:
        raise ValueError("splits must be a sequence of split strings.") from exc
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("splits must contain distinct split names.")
    if set(requested) - ALLOWED_CALIBRATION_SPLITS:
        raise ValueError(
            f"Calibration metrics support only {sorted(ALLOWED_CALIBRATION_SPLITS)}; "
            f"got {requested!r}."
        )
    return requested


def _per_run_groups(predictions: pd.DataFrame, splits: Sequence[str]):
    """Validate entire frame before filtering; yield independent model/split groups."""
    requested = _validate_report_splits(splits)
    df = validate_predictions(predictions)
    for (seed, checkpoint_id), run in df.groupby(["seed", "checkpoint_id"], sort=True):
        for split in requested:
            group = run.loc[run["split"] == split]
            if group.empty:
                raise ValueError(
                    f"Missing {split!r} predictions for seed={seed}, "
                    f"checkpoint_id={checkpoint_id!r}."
                )
            yield int(seed), str(checkpoint_id), split, group


def calibration_report(
    predictions: pd.DataFrame,
    *,
    splits: Sequence[str] = DEFAULT_REPORT_SPLITS,
    n_bins: int = DEFAULT_ECE_BINS,
    temperature: float = 1.0,
) -> pd.DataFrame:
    """NLL/Brier/ECE independently for each model run and requested split.

    By default reports UNCALIBRATED predictions at T=1. For final Task 6,
    Step 8 will manage a separately-fitted temperature per model run;
    never pass a T estimated from ID/shift test data.
    """
    records: list[dict] = []
    for seed, checkpoint_id, split, group in _per_run_groups(predictions, splits):
        measurements = calibration_metrics(
            group["y_true"].to_numpy(),
            group[["logit_td", "logit_asd"]].to_numpy(dtype=np.float64),
            temperature=temperature, n_bins=n_bins,
        )
        records.append({"seed": seed, "checkpoint_id": checkpoint_id, "split": split,
                        **measurements})
    return pd.DataFrame.from_records(records)


def reliability_report(
    predictions: pd.DataFrame,
    *,
    splits: Sequence[str] = DEFAULT_REPORT_SPLITS,
    n_bins: int = DEFAULT_ECE_BINS,
    temperature: float = 1.0,
) -> pd.DataFrame:
    """Reliability diagram data, grouped by model and split with no seed pooling."""
    rows = []
    for seed, checkpoint_id, split, group in _per_run_groups(predictions, splits):
        bins = reliability_bins(
            group["y_true"].to_numpy(),
            group[["logit_td", "logit_asd"]].to_numpy(dtype=np.float64),
            temperature=temperature, n_bins=n_bins,
        )
        bins.insert(0, "temperature", float(temperature))
        bins.insert(0, "split", split)
        bins.insert(0, "checkpoint_id", checkpoint_id)
        bins.insert(0, "seed", seed)
        rows.append(bins)
    return pd.concat(rows, ignore_index=True)


def plot_reliability_diagram(
    bins: pd.DataFrame,
    output_path: str | Path,
    *,
    title: str = "Confidence reliability diagram",
) -> Path:
    """Plot ONE model/seed/split's calibration bins; never silently pool models."""
    needed = {"n", "mean_confidence", "accuracy"}
    if not isinstance(bins, pd.DataFrame) or bins.empty or not needed.issubset(bins.columns):
        raise ValueError(f"Expected nonempty reliability data with {sorted(needed)}.")
    if {"seed", "checkpoint_id", "split"}.issubset(bins.columns):
        if len(bins[["seed", "checkpoint_id", "split"]].drop_duplicates()) != 1:
            raise ValueError("Plot one seed/checkpoint/split at a time (no pooling).")
    if not np.isfinite(bins[["n", "mean_confidence", "accuracy"]].to_numpy(dtype=float)).all():
        raise ValueError("Reliability bins must have finite numeric data.")
    if (bins["n"] <= 0).any():
        raise ValueError("Reliability bins must have positive counts.")
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.0, 5.5), constrained_layout=True)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.45", label="Perfect calibration")
    ax.plot(bins["mean_confidence"], bins["accuracy"], marker="o",
            linewidth=1.8, label="Observed bin accuracy")
    # Keep bin counts visible without overlapping closely spaced markers.
    bin_counts = ", ".join(str(int(count)) for count in bins["n"])
    ax.text(
        0.04, 0.04, f"Bin counts (low \u2192 high MSP): {bin_counts}",
        transform=ax.transAxes, fontsize=8, ha="left", va="bottom",
        bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.92},
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Mean confidence (MSP)")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(title)
    ax.grid(alpha=0.2)
    ax.legend(loc="best", fontsize=9)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Task 3 Step 7: uncalibrated NLL, binary Brier, 5-bin confidence ECE"
    )
    parser.add_argument("csv_file", type=Path, help="Canonical participant predictions CSV")
    parser.add_argument("--seed", type=int, help="Filter to one model seed")
    parser.add_argument("--split", choices=DEFAULT_REPORT_SPLITS,
                        help="Report only one test split (default: both)")
    parser.add_argument("--bins", type=int, default=DEFAULT_ECE_BINS,
                        help="Requested equal-frequency ECE bins (default: 5)")
    parser.add_argument("--output", type=Path, help="Save per-run metric CSV")
    parser.add_argument("--bins-output", type=Path, help="Save per-bin reliability data CSV")
    parser.add_argument("--plot-output", type=Path, help="Save one reliability diagram image")
    args = parser.parse_args()
    if args.bins < 1:
        parser.error("--bins must be a positive integer")
    if args.plot_output and (args.seed is None or args.split is None):
        parser.error("Plot requires --seed and --split to select one model and split.")

    df = read_and_validate_predictions(args.csv_file)
    if args.seed is not None:
        df = df.loc[df["seed"] == args.seed].copy()
        if df.empty:
            parser.error(f"No rows for seed={args.seed}.")
    splits = (args.split,) if args.split else DEFAULT_REPORT_SPLITS
    summary = calibration_report(df, splits=splits, n_bins=args.bins)
    print("Uncalibrated confidence calibration (T=1, 0=TD, 1=ASD):")
    cols = ["seed", "checkpoint_id", "split", "n", "nll", "brier_binary", "ece", "ece_bins_actual"]
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.output, index=False)
        print(f"Wrote {args.output}")
    if args.bins_output or args.plot_output:
        bin_data = reliability_report(df, splits=splits, n_bins=args.bins)
        if args.bins_output:
            args.bins_output.parent.mkdir(parents=True, exist_ok=True)
            bin_data.to_csv(args.bins_output, index=False)
            print(f"Wrote {args.bins_output}")
        if args.plot_output:
            one = bin_data[["seed", "checkpoint_id", "split"]].drop_duplicates()
            if len(one) != 1:
                parser.error("Multiple checkpoints for this seed; select one for plotting.")
            record = one.iloc[0]
            plot_reliability_diagram(
                bin_data, args.plot_output,
                title=f"Reliability: seed {record.seed} / {record.split} (T=1)",
            )
            print(f"Wrote {args.plot_output}")


if __name__ == "__main__":
    main()
