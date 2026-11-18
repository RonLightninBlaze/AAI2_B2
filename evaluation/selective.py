"""Task 3 Step 6: participant-level risk–coverage (selective classification).

Frozen AAI B2 contract:
    * TD=0, ASD=1; predictions use argmax([logit_td, logit_asd]).
    * Confidence is MSP = max(softmax(raw two-class logits)) at T=1.
    * Rank participants from highest MSP to lowest MSP, within a single
      (seed, checkpoint_id, evaluated split) group.
    * At k retained participants: coverage=k/N; risk=errors among top k / k.
    * Report id_test and shift_test separately. No confidence cutoff is tuned.

Risk is UNDEFINED at zero coverage: curves start at k=1, not (0,0).
For equal MSP values, ties are broken lexicographically by subject_id when
provided. This makes output stable under input-row shuffling, but intermediate
points within a confidence-tied group have no unique statistical meaning.

Optional `aurc_discrete` is the right-endpoint step integral:
    AURC_discrete = (1/N) * sum_{k=1}^N risk(k).
This convention is documented here to prevent confusion with trapezoidal AURC.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from evaluation.probabilities import softmax_two_logits
from evaluation.schema import read_and_validate_predictions, validate_predictions

SELECTIVE_SPLITS = ("id_test", "shift_test")


def risk_coverage_curve(
    y_true: Sequence[int] | np.ndarray,
    logits: Sequence[Sequence[float]] | np.ndarray,
    *,
    subject_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return one row for each retained k=1..N, for ONE model and ONE split.

    Parameters
    ----------
    y_true:
        A nonempty length-N vector of binary labels: TD=0, ASD=1.
    logits:
        An (N,2) array of finite raw logits ordered [TD, ASD].
    subject_ids:
        Optional distinct participant IDs. If supplied, equal-MSP predictions
        are ordered by ID; otherwise ties retain their original input order.

    Returns
    -------
    pd.DataFrame
        Columns: retained_k, n_total, coverage, risk, retained_errors,
        boundary_msp, boundary_correct, subject_id. The subject_id column
        identifies the participant added at that point on the curve, and is
        missing (pd.NA) when IDs were not supplied.

    Notes
    -----
    * We do not estimate a confidence threshold or choose a coverage target.
    * Classification correctness is computed from logits, not a stored CSV
      `correct` field. Probabilities are recomputed at T=1.
    * Both single-class and all-correct/all-wrong groups remain mathematically
      defined here (unlike AUROC for error detection).
    """
    try:
        y = np.asarray(y_true, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("y_true must contain only class labels 0=TD or 1=ASD.") from exc
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y_true must be a nonempty one-dimensional array.")
    if not np.isfinite(y).all() or not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only class labels 0=TD or 1=ASD.")
    y = y.astype(np.int64)

    # Reuse the authoritative numerically stable probability reconstruction.
    p = softmax_two_logits(logits)
    if len(p) != len(y):
        raise ValueError(f"Length mismatch: {len(y)} labels but {len(p)} logit rows.")
    z = np.asarray(logits, dtype=np.float64)
    predicted = np.argmax(z, axis=1).astype(np.int64)
    correct = (predicted == y)
    msp = p.max(axis=1)
    n = len(y)

    if subject_ids is None:
        # Stable means no arbitrary randomness; for ties, input order prevails.
        order = np.argsort(-msp, kind="stable")
        ids = None
    else:
        if isinstance(subject_ids, (str, bytes)):
            raise ValueError("subject_ids must be a length-N sequence, not a string.")
        ids_arr = np.asarray(subject_ids, dtype=object)
        if ids_arr.ndim != 1 or len(ids_arr) != n:
            raise ValueError(f"subject_ids must have exactly {n} elements.")
        if bool(pd.isna(ids_arr).any()):
            raise ValueError("subject_ids must not contain missing values.")
        ids = [str(x).strip() for x in ids_arr]
        if any(not x for x in ids):
            raise ValueError("subject_ids must not contain blank values.")
        if len(set(ids)) != n:
            raise ValueError("subject_ids must be unique within a model/split.")
        # np.lexsort uses the last key as the primary sort key.
        order = np.lexsort((np.asarray(ids, dtype=str), -msp))

    rank = np.arange(1, n + 1, dtype=np.int64)
    incorrect = (~correct)[order].astype(np.int64)
    cumulative_errors = np.cumsum(incorrect)
    return pd.DataFrame({
        "retained_k": rank,
        "n_total": n,
        "coverage": rank / n,
        "risk": cumulative_errors / rank,
        "retained_errors": cumulative_errors,
        "boundary_msp": msp[order],
        "boundary_correct": correct[order].astype(np.int64),
        "subject_id": ([ids[i] for i in order] if ids is not None else [pd.NA] * n),
    })


def _validated_requested_splits(splits: Sequence[str]) -> tuple[str, ...]:
    if isinstance(splits, (str, bytes)):
        raise ValueError("splits must be a sequence, e.g. ['id_test'].")
    requested = tuple(splits)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("Provide one or two distinct evaluation splits.")
    unknown = set(requested) - set(SELECTIVE_SPLITS)
    if unknown:
        raise ValueError(
            f"Risk–coverage supports only {SELECTIVE_SPLITS}; got {sorted(unknown)}."
        )
    return requested


def risk_coverage_rows(
    predictions: pd.DataFrame, *, splits: Sequence[str] = SELECTIVE_SPLITS
) -> pd.DataFrame:
    """Return every risk–coverage point for each seed/checkpoint/split.

    Validate the entire input frame BEFORE split selection. Every model run
    must contain at least one participant in each requested evaluation split.
    Never pool repeated participants across seeds or ID vs shifted datasets.
    """
    requested = _validated_requested_splits(splits)
    df = validate_predictions(predictions)
    parts = []
    for (seed, checkpoint_id), run in df.groupby(["seed", "checkpoint_id"], sort=True):
        for split in requested:
            group = run.loc[run["split"] == split]
            if group.empty:
                raise ValueError(
                    f"Missing {split!r} predictions for seed={seed}, "
                    f"checkpoint_id={checkpoint_id!r}."
                )
            curve = risk_coverage_curve(
                group["y_true"].to_numpy(),
                group[["logit_td", "logit_asd"]].to_numpy(dtype=np.float64),
                subject_ids=group["subject_id"].tolist(),
            )
            curve.insert(0, "split", split)
            curve.insert(0, "checkpoint_id", str(checkpoint_id))
            curve.insert(0, "seed", int(seed))
            parts.append(curve)
    return pd.concat(parts, ignore_index=True)


def risk_coverage_report(
    predictions: pd.DataFrame, *, splits: Sequence[str] = SELECTIVE_SPLITS
) -> pd.DataFrame:
    """Summarize risk–coverage independently per seed, checkpoint, and split.

    `full_coverage_risk` must equal the plain misclassification rate. The
    optional `aurc_discrete` is the MEAN of the N risk values and corresponds
    to the right-continuous step convention in the module docstring.
    """
    curves = risk_coverage_rows(predictions, splits=splits)
    records = []
    for (seed, checkpoint_id, split), group in curves.groupby(
        ["seed", "checkpoint_id", "split"], sort=True
    ):
        end = group.iloc[-1]
        records.append({
            "seed": int(seed),
            "checkpoint_id": str(checkpoint_id),
            "split": split,
            "n": int(end["n_total"]),
            "n_incorrect": int(end["retained_errors"]),
            "full_coverage_risk": float(end["risk"]),
            "aurc_discrete": float(group["risk"].mean()),
            "confidence_score": "msp",
            "ranking_direction": "descending",
            "aurc_convention": "right_endpoint_mean_over_k_1_to_N",
        })
    return pd.DataFrame.from_records(records)


def plot_risk_coverage(curves: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a standalone risk–coverage figure for provided per-run curves.

    Does not aggregate seeds and does not choose a rejection threshold.
    Coverage x-axis is [0,1]; the first actual data point is at 1/N because
    risk at coverage=0 is mathematically undefined.
    """
    needed = {"seed", "checkpoint_id", "split", "retained_k", "coverage", "risk"}
    if not isinstance(curves, pd.DataFrame) or curves.empty or not needed.issubset(curves.columns):
        raise ValueError(f"Expected nonempty risk–coverage DataFrame with {sorted(needed)}.")

    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.5, 5.2), constrained_layout=True)
    ax = fig.subplots()
    for (seed, checkpoint_id, split), group in curves.groupby(
        ["seed", "checkpoint_id", "split"], sort=True
    ):
        group = group.sort_values("retained_k")
        ax.plot(
            group["coverage"].to_numpy(),
            group["risk"].to_numpy(),
            marker=".",
            markersize=4,
            linewidth=1.5,
            label=f"seed {seed} / {split} / {checkpoint_id}",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Coverage (fraction of participants retained)")
    ax.set_ylabel("Risk (error rate among retained predictions)")
    ax.set_title("Risk–coverage by model and split (confidence = MSP, T = 1)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7, loc="best")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Risk–coverage at k=1..N; sort descending by MSP, per seed and test split"
    )
    parser.add_argument("csv_file", type=Path, help="Canonical prediction CSV")
    parser.add_argument("--seed", type=int, help="Select one seed after validating all rows")
    parser.add_argument("--split", choices=SELECTIVE_SPLITS,
                        help="Show one test split (default: both separately)")
    parser.add_argument("--output", type=Path, help="Optional per-run summary CSV")
    parser.add_argument("--curve-output", type=Path, help="Optional every-k risk–coverage CSV")
    parser.add_argument("--plot-output", type=Path, help="Optional PNG/SVG/PDF risk–coverage plot")
    args = parser.parse_args()

    df = read_and_validate_predictions(args.csv_file)
    if args.seed is not None:
        df = df.loc[df["seed"] == args.seed].copy()
        if df.empty:
            parser.error(f"No rows for seed={args.seed}.")

    splits = (args.split,) if args.split else SELECTIVE_SPLITS
    summary = risk_coverage_report(df, splits=splits)
    print("Risk–coverage: rank descending by MSP; retain top k; coverage=k/N; risk=errors/k")
    print("Each split and model run is evaluated separately; no threshold is fitted.")
    columns = ["seed", "checkpoint_id", "split", "n", "n_incorrect",
               "full_coverage_risk", "aurc_discrete"]
    print(summary[columns].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.output, index=False)
        print(f"Wrote {args.output}")

    if args.curve_output or args.plot_output:
        curves = risk_coverage_rows(df, splits=splits)
        if args.curve_output:
            args.curve_output.parent.mkdir(parents=True, exist_ok=True)
            curves.to_csv(args.curve_output, index=False)
            print(f"Wrote {args.curve_output}")
        if args.plot_output:
            plot_risk_coverage(curves, args.plot_output)
            print(f"Wrote {args.plot_output}")


if __name__ == "__main__":
    main()
