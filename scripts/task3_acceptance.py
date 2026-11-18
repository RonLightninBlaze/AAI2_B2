"""Acceptance runner for the frozen Task 3 SYNTHETIC fixture.

From project root:
    python -m scripts.task3_acceptance
    python -m scripts.task3_acceptance --resamples 100 --out-dir results/acceptance_smoke

This checks expected fixture values and interoperability, NOT real-data validity.
Task 6 must separately reconcile predictions against Pair A's frozen manifest.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from importlib.metadata import version, PackageNotFoundError
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from evaluation.bootstrap import bootstrap_report, seed_summary
from evaluation.calibration import calibration_report, reliability_report, plot_reliability_diagram
from evaluation.classification import classification_report
from evaluation.detection import error_detection_report, shift_detection_report
from evaluation.plots import (
    detection_curve_data, confidence_distribution_data,
    plot_detection_curve, plot_confidence_distribution,
)
from evaluation.schema import read_and_validate_predictions
from evaluation.selective import risk_coverage_report, risk_coverage_rows, plot_risk_coverage
from evaluation.temperature import (
    fit_temperatures, temperature_calibration_report,
    temperature_invariance_report,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "synthetic_predictions_v1.csv"
CONFIG = ROOT / "configs" / "evaluation_v1.yaml"


def require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise RuntimeError("TASK 3 ACCEPTANCE FAILED: " + message)


def near(actual: float, expected: float, *, message: str, tolerance: float = 1e-9) -> None:
    require(np.isfinite(actual) and abs(float(actual) - expected) <= tolerance,
            f"{message}: got {actual}, expected {expected}")


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def check_config() -> dict:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    expected = {
        ("version",): 1,
        ("class_order",): ["TD", "ASD"],
        ("classification", "positive_class"): "ASD",
        ("error_detection", "positive"): "incorrect",
        ("error_detection", "score"): "one_minus_msp",
        ("shift_detection", "positive"): "shift_test",
        ("shift_detection", "negative"): "id_test",
        ("shift_detection", "score"): "one_minus_msp",
        ("shift_detection", "subgroup_by_diagnosis"): True,
        ("calibration", "temperature_fit_split"): "calibration",
        ("calibration", "temperature_per_seed"): True,
        ("calibration", "ece_bins"): 5,
        ("calibration", "ece_strategy"): "quantile",
        ("uncertainty", "bootstrap_unit"): "participant",
        ("uncertainty", "bootstrap_resamples"): 2000,
        ("uncertainty", "bootstrap_seed"): 3102026,
    }
    for path, wanted in expected.items():
        current = config
        for key in path:
            require(isinstance(current, dict) and key in current,
                    f"Missing frozen config field {'.'.join(path)}")
            current = current[key]
        require(current == wanted, f"Frozen config differs at {'.'.join(path)}: {current!r}")
    return config


def run(out_dir: Path, n_resamples: int) -> dict:
    if n_resamples < 1:
        raise ValueError("--resamples must be positive (the frozen default is 2,000).")
    config = check_config()
    df = read_and_validate_predictions(FIXTURE)
    require(len(df) == 72 and df.subject_id.nunique() == 36,
            "Fixture must contain 72 rows and 36 unique artificial subjects")
    require(set(df.seed.unique()) == {3, 17}, "Fixture seeds must be 3 and 17")
    require(df.groupby(["seed", "split"]).size().to_dict() == {
        (seed, split): 12 for seed in (3, 17)
        for split in ("calibration", "id_test", "shift_test")
    }, "Fixture must have 12 participants per split per seed")
    out_dir.mkdir(parents=True, exist_ok=True)
    def save(name: str, frame: pd.DataFrame) -> None:
        frame.to_csv(out_dir / name, index=False, na_rep="NA")

    cls = classification_report(df)
    err = error_detection_report(df)
    shift = shift_detection_report(df)
    rc = risk_coverage_report(df)
    cal = calibration_report(df)
    fits = fit_temperatures(df)
    temp = temperature_calibration_report(df)
    inv = temperature_invariance_report(df)
    require((len(cls), len(err), len(shift), len(rc), len(cal), len(fits), len(temp), len(inv))
            == (4, 4, 6, 4, 4, 2, 4, 10), "Unexpected report shapes")
    for seed in (3, 17):
        ic = cls.loc[(cls.seed == seed) & (cls.split == "id_test")].iloc[0]
        ie = err.loc[(err.seed == seed) & (err.split == "id_test")].iloc[0]
        so = shift.loc[(shift.seed == seed) & (shift.diagnostic_group == "overall")].iloc[0]
        ir = rc.loc[(rc.seed == seed) & (rc.split == "id_test")].iloc[0]
        near(ic.balanced_accuracy, 5 / 6, message="ID balanced accuracy")
        near(ic.roc_auc, 5 / 6, message="ID diagnostic ROC-AUC")
        near(ie.error_auroc, 0.55, message="ID error AUROC")
        near(so.shift_auroc, 67 / 72, message="Overall shift AUROC")
        near(ir.full_coverage_risk, 1 / 6, message="Full-coverage error rate")
        near(ir.full_coverage_risk, ie.error_rate, message="Risk/error identity")
    require((fits.temperature > 1).all(), "This deliberately overconfident fixture should fit T>1")
    require((fits.calibration_nll_after <= fits.calibration_nll_before + 1e-8).all(),
            "Calibration NLL worsened after fitting T")
    require(inv.invariant.notna().all() and inv.invariant.eq(True).all(),
            "Binary AUROC/AP T-invariance failed")
    require(temp.fit_split.eq("calibration").all(), "Fitting leaked outside calibration")
    for name, table in (
        ("classification.csv", cls), ("error_detection.csv", err),
        ("shift_detection.csv", shift), ("risk_coverage.csv", rc),
        ("calibration.csv", cal), ("temperature_fits.csv", fits),
        ("temperature_calibration.csv", temp), ("temperature_invariance.csv", inv),
    ):
        save(name, table)

    # Participant CI and seed SD are distinct; do not concatenate seed-level rows.
    intervals = bootstrap_report(df, analysis="classification", metric="balanced_accuracy",
                                 split="id_test", n_resamples=n_resamples,
                                 bootstrap_seed=int(config["uncertainty"]["bootstrap_seed"]))
    seeds = seed_summary(intervals)
    require(len(intervals) == 2 and len(seeds) == 1, "Bootstrap run/seed summary mismatch")
    require(intervals.n_valid_resamples.eq(n_resamples).all(),
            "Fixture balanced-accuracy bootstraps should all be defined")
    near(float(seeds.iloc[0].seed_mean), 5 / 6, message="Seed mean")
    near(float(seeds.iloc[0].seed_std), 0.0, message="Fixture seed sample SD")
    save("participant_bootstrap.csv", intervals)
    save("seed_summary.csv", seeds)

    # Concrete figure and curve artifact checks, always for ONE selected model.
    one = df.loc[df.seed == 3].copy()
    curves, summary = detection_curve_data(one, analysis="shift")
    near(float(summary.iloc[0].auroc), 67 / 72, message="ROC plot metric consistency")
    save("shift_roc_pr_coordinates.csv", curves)
    plot_detection_curve(curves, summary, out_dir / "shift_roc_seed03.png", kind="roc")
    confidence = confidence_distribution_data(one, analysis="shift")
    plot_confidence_distribution(confidence, out_dir / "shift_confidence_seed03.png")
    risk_curves = risk_coverage_rows(one, splits=["id_test"])
    plot_risk_coverage(risk_curves, out_dir / "risk_coverage_seed03.png")
    reliability = reliability_report(one, splits=["id_test"])
    plot_reliability_diagram(reliability, out_dir / "reliability_seed03.png")
    for file in ("shift_roc_seed03.png", "shift_confidence_seed03.png",
                 "risk_coverage_seed03.png", "reliability_seed03.png"):
        require((out_dir / file).is_file() and (out_dir / file).stat().st_size > 1000,
                f"Missing or empty figure {file}")

    packages = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "PyYAML", "pytest"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "not installed"
    try:
        git_result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                    text=True, capture_output=True, timeout=3, check=False)
        git_commit = git_result.stdout.strip() if git_result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        git_commit = None

    summary_json = {
        "environment": {"python": platform.python_version(), "packages": packages},
        "git_commit": git_commit,
        "status": "PASS",
        "scope": "synthetic_fixture_only_not_real_ABIDE_results",
        "specification": "shared_v1.0_task3_guide_v1.0",
        "fixture_sha256": _sha256(FIXTURE),
        "config_sha256": _sha256(CONFIG),
        "participant_rows": 72,
        "unique_participants": 36,
        "seeds": [3, 17],
        "temperature_fit_split": "calibration",
        "defined_temperature_invariance_checks": 10,
        "bootstrap_resamples": n_resamples,
        "bootstrap_seed": 3102026,
        "expected_id_balanced_accuracy": 5 / 6,
        "expected_shift_auroc": 67 / 72,
        "seed_mean_balanced_accuracy": float(seeds.iloc[0].seed_mean),
        "seed_sd_balanced_accuracy": float(seeds.iloc[0].seed_std),
        "figures": ["shift_roc_seed03.png", "shift_confidence_seed03.png",
                    "risk_coverage_seed03.png", "reliability_seed03.png"],
    }
    (out_dir / "acceptance_summary.json").write_text(
        json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    return summary_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 3 synthetic fixture acceptance + audit outputs")
    parser.add_argument("--out-dir", type=Path, default=Path("results/task3_acceptance_v1"))
    parser.add_argument("--resamples", type=int, default=2000,
                        help="Bootstrap iterations; 2000 is the frozen default, lower only for smoke checks")
    args = parser.parse_args()
    summary = run(args.out_dir, args.resamples)
    print(f"PASS Task 3 synthetic acceptance — {summary['participant_rows']} prediction rows, "
          f"{len(summary['seeds'])} models, "
          f"{summary['defined_temperature_invariance_checks']} invariance checks, "
          f"{summary['bootstrap_resamples']} bootstrap resamples/model")
    print(f"Reports, figures, hashes: {args.out_dir / 'acceptance_summary.json'}")
    print("Reminder: this establishes synthetic-contract readiness, NOT real ABIDE model validity.")


if __name__ == "__main__":
    main()
