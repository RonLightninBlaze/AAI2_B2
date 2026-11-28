"""CLI entry point for the final uncertainty/OOD/calibration analysis."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from analysis.contracts import ROOT
from analysis.final_results import run
from evaluation.schema import PredictionSchemaError


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the final uncertainty/OOD/calibration analysis from frozen inputs"
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Frozen split manifest CSV")
    parser.add_argument("--release-manifest", type=Path, required=True,
                        help="Accepted Task 4 release_manifest_v1.json for this split manifest")
    parser.add_argument("--run-manifest", type=Path, required=True,
                        help="Task 5 seed/checkpoint manifest JSON or run_manifest_v1.csv")
    parser.add_argument("--predictions", type=Path, nargs="*", default=None,
                        help="Override one CSV per seed, in run-manifest order; each must match its recorded SHA-256")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "evaluation_v1.yaml")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "report")
    parser.add_argument("--run-manifest-out", type=Path,
                        default=ROOT / "experiments" / "evaluation_run_manifest_v1.json")
    parser.add_argument("--resamples", type=int, default=None,
                        help="Bootstrap resamples; default is the frozen config value (2000)")
    parser.add_argument("--allow-reduced-resamples", action="store_true",
                        help="Explicitly permit a reduced resample count for smoke checks")
    parser.add_argument("--min-seeds", type=int, default=3,
                        help="Minimum independent production seeds required")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing final-analysis outputs")
    args = parser.parse_args()
    try:
        summary = run(args)
    except (FileNotFoundError, FileExistsError, PredictionSchemaError, ValueError,
            RuntimeError, AssertionError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(
        f"{summary['status']}: {summary['runs']} runs, "
        f"{summary['participants_per_run']} evaluation participants/run, "
        f"{summary['figures']} figures, {summary['skipped_figures']} skipped figures"
    )
    print(f"Tables: {summary['out_dir']}")
    print(f"Run manifest: {summary['evaluation_manifest']}")
    print(f"Reports: {', '.join(summary['reports'])}")
    for flag in summary["protocol_flags"]:
        print(f"PROTOCOL FLAG: {flag}")


if __name__ == "__main__":
    main()
