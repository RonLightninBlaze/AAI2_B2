"""Markdown reports and evaluation run manifest."""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess
from typing import Any

import pandas as pd

from analysis.common import relative_path, sha256_file
from analysis.contracts import ROOT, TEST_SPLITS


def _markdown_frame(frame: pd.DataFrame, columns: list[str], *, max_rows: int | None = None) -> str:
    selected = frame.loc[:, [c for c in columns if c in frame.columns]]
    if max_rows is not None:
        selected = selected.head(max_rows)
    return "```text\n" + selected.to_string(
        index=False, na_rep="NA", float_format=lambda value: f"{value:.6g}"
    ) + "\n```"


def _environment() -> dict[str, Any]:
    packages = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "PyYAML", "pytest"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "not installed"
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            capture_output=True, timeout=5, check=False,
        )
        git_commit = completed.stdout.strip() if completed.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        git_commit = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "git_commit": git_commit,
    }


def write_reports(
    *,
    report_dir: Path,
    config_path: Path,
    config_hash: str,
    run_manifest_path: Path,
    run_manifest: dict[str, Any],
    entries: list[dict[str, Any]],
    manifest_path: Path,
    manifest_hash: str,
    reconciliation: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    metrics_summary: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    figures: list[Path],
    skipped_figures: list[str],
    n_resamples: int,
    bootstrap_seed: int,
) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    notes_path = report_dir / "analysis_notes_v1.md"
    interpretation_path = report_dir / "final_results_interpretation_v1.md"

    conventions = [
        ("class order", "[TD, ASD]"),
        ("diagnostic positive", "ASD (y_true=1)"),
        ("classification decision", "argmax of raw [TD, ASD] logits"),
        ("error positive and score", "incorrect; score=1-MSP on id_test primary and shift_test secondary"),
        ("shift positive and score", "shift_test vs id_test; score=1-MSP; TD/ASD checked separately"),
        ("risk-coverage", "descending raw MSP at T=1; coverage=k/N; risk=errors/k; subject_id tie-break"),
        ("NLL", "mean -log p(y_true), stable logit-space evaluation"),
        ("Brier", "mean((p_asd - y_true)^2), binary convention only"),
        ("ECE", "five equal-frequency confidence bins on MSP; quantile_confidence implementation"),
        ("temperature", "one positive T per seed/checkpoint fitted only on calibration logits"),
        ("rank invariance", "binary MSP AUROC/AP unchanged by positive T within each model"),
        ("bootstrap", f"participant rows; {n_resamples} resamples; seed {bootstrap_seed}; percentile 95% CI"),
        ("seed aggregation", "mean and sample SD (ddof=1) over independently completed seeds"),
    ]
    conventions_text = "\n".join(f"- {name}: {value}" for name, value in conventions)

    input_paths = [
        relative_path(config_path), relative_path(run_manifest_path), relative_path(manifest_path),
        reconciliation["release_manifest_path"],
    ]
    input_paths.extend(sorted({relative_path(Path(e["prediction_path"])) for e in entries}))
    flags = reconciliation["protocol_flags"]
    flags_text = "\n".join(f"- {flag}" for flag in flags) if flags else "- No protocol flags were detected from recorded metadata."

    input_lines = "\n".join(f"- {path}" for path in input_paths)
    figure_lines = "\n".join(f"- {relative_path(path)}" for path in figures)
    skip_lines = "\n".join(f"- {item}" for item in skipped_figures) if skipped_figures else "- None"
    data_release = run_manifest.get("data_release", run_manifest.get("data_release_id", "not recorded"))
    model_config = run_manifest.get("model_config_id", run_manifest.get("model_config", "not recorded"))
    release_hash = run_manifest.get("data_release_sha256", "not recorded")
    run_ids = ", ".join(
        f"seed {seed} / {checkpoint}" for seed, checkpoint in reconciliation["declared_runs"]
    )

    notes = f"""# Final analysis notes (v1)

**Scope:** {reconciliation['scope']}

This Task 6 analysis applies the frozen Task 3 evaluation protocol to the exported Task 5 logits. It validates
participant provenance against the Task 4 release manifest and split manifest, reports per-seed results before any
aggregate, and keeps calibration as a separate question from MSP rank-based detection.

## Inputs and fingerprints

- Evaluation config: `{relative_path(config_path)}` (SHA-256 `{config_hash}`)
- Split manifest: `{relative_path(manifest_path)}` (SHA-256 `{manifest_hash}`)
- Task 4 release manifest: `{reconciliation['release_manifest_path']}` (SHA-256 `{reconciliation['release_manifest_sha256']}`)
- Prediction manifest: `{relative_path(run_manifest_path)}`
- Data release identifier: `{data_release}`
- Data release hash: `{release_hash}`
- Model configuration identifier: `{model_config}`
- Runs: {run_ids}
- Recorded input files:
{input_lines}

## Reconciliation

- Total manifest participants: {reconciliation['counts']['manifest_total']}
- Manifest participants in calibration/id_test/shift_test: {reconciliation['counts']['manifest_evaluation']}
- Prediction rows: {reconciliation['counts']['prediction_rows']}
- Independent model runs: {reconciliation['counts']['runs']}
- Expected evaluation participants per run: {reconciliation['counts']['expected_evaluation_ids_per_run']}
- Counts by split and diagnosis: `{json.dumps(reconciliation['counts']['by_split_diagnosis'], sort_keys=True)}`

Every prediction row was joined one-to-one to the manifest by `subject_id`; split and diagnosis
were required to match. Each run was required to contain exactly the manifest's evaluation
participants. Complete validation rows may also be present and are excluded from evaluation.
No participant was removed for correctness, confidence, or metric value.

## Frozen score, metric, and uncertainty conventions

{conventions_text}

`configs/evaluation_v1.yaml` and `report/metric_spec_v1.md` were treated as immutable. Undefined
metrics remain `NA` with a reason from the Task 3 modules; no undefined value was replaced by a
chance-level score.

## Protocol flags

{flags_text}

## Bootstrap and seed aggregation

Participant rows were resampled within one seed/checkpoint at a time. Repeated predictions from
different training seeds were never pooled as independent participants, and calibration rows
were never bootstrapped as held-out test data. For calibrated calibration metrics, temperature was
fitted once on the original calibration split and held fixed during test-set resampling. The
per-seed estimate, participant percentile interval, and seed mean/SD are separate outputs and
answer different uncertainty questions.

The Task 6 CLI does not execute the Task 3 acceptance runner. This report makes no claim that
`python -m scripts.task3_acceptance` was run as part of this analysis; the frozen Task 3 evaluator
and configuration are consumed directly.

## Outputs

- `metrics_per_seed_v1.csv`: per-run value, denominator, positive count, status, and reason.
- `metrics_summary.csv`: seed mean/SD and defined-seed counts, never participant-pooled CIs.
- `calibration_summary.csv`: fitted temperature, calibration-fit NLL, and pre/post test metrics.
- `ood_subgroup_v1.csv`: shift detection overall and by true diagnostic class.
- `participant_bootstrap_v1.csv` and `bootstrap_summary_v1.csv`: participant CIs and seed summaries.
- `temperature_invariance_v1.csv`: per-run binary MSP rank-invariance checks.
- `figure_data_v1/`: curve coordinates and reliability bin tables behind each figure.
- `figures/`: reliability, risk-coverage, confidence, ROC, and PR diagrams.
- `evaluation_run_manifest_v1.json`: hashes, environment, counts, flags, and output fingerprints.

## Figures

{figure_lines}

## Skipped or undefined figures

{skip_lines}

## Limitations

A held-out age- or site-defined population shares the ASD/TD labels and is not a new diagnosis.
Site, age, diagnosis composition, acquisition, and recruitment differences can affect both
confidence and shift-detection rankings. Small evaluation groups make AUROC/AP and bootstrap
intervals unstable. A participant bootstrap conditional on one cohort does not establish
generalization to other sites or age ranges. Imperfect classifier accuracy means confidence is
model decision-boundary information, not a clinical certainty, diagnostic biomarker, or neural
mechanism.
"""
    notes_path.write_text(notes, encoding="utf-8")

    summary_class = metrics_summary.loc[
        metrics_summary["analysis"].eq("classification")
    ]
    summary_error = metrics_summary.loc[
        metrics_summary["analysis"].eq("error")
        & metrics_summary["metric"].isin(("error_auroc", "error_aupr"))
    ]
    summary_shift = metrics_summary.loc[
        metrics_summary["analysis"].eq("shift")
        & metrics_summary["metric"].isin(("shift_auroc", "shift_aupr"))
    ]
    summary_cal = metrics_summary.loc[
        metrics_summary["analysis"].eq("calibration")
        & metrics_summary["split"].isin(TEST_SPLITS)
    ]
    temperature_rows = tables["temperature_fits"].loc[:, [
        "seed", "checkpoint_id", "temperature", "calibration_nll_before",
        "calibration_nll_after", "fit_warning",
    ]]

    warnings = ""
    if reconciliation["scope"] == "synthetic_fixture_only_not_real_ABIDE_results":
        warnings = (
            f"\n**Result scope warning:** this run is labelled `{reconciliation['scope']}`; "
            "do not report these numbers as real ABIDE results.\n"
        )
    elif reconciliation["scope"] == "exploratory":
        warnings = (
            "\n**Result scope warning:** these are exploratory results from a NONFINAL ABIDE release; "
            "formal Task 4 acceptance is pending, so present them as exploratory rather than confirmatory production results.\n"
        )
    interpretation = f"""# Final results interpretation (v1)

**Scope:** {reconciliation['scope']}
{warnings}
This report answers four computational questions: known-population classification reliability,
whether MSP ranks model errors, whether the same score separates the shifted population,
and whether calibration changes after temperature scaling. It makes no medical or mechanistic
claim. Undefined metrics are retained as `NA` with reasons in `metrics_per_seed_v1.csv`.

## Classification

Per-seed classification metrics were computed separately on `id_test` and `shift_test`, with ASD
as the positive diagnostic class. Use the complete per-seed table below; aggregate values are the
mean and sample SD of per-seed point estimates, not a pooled participant sample.

{_markdown_frame(tables['classification'], ['seed', 'checkpoint_id', 'split', 'n', 'n_td', 'n_asd', 'balanced_accuracy', 'roc_auc', 'macro_f1', 'sensitivity', 'specificity', 'undefined_reason'])}

{_markdown_frame(summary_class, ['analysis', 'metric', 'split', 'n_seeds', 'n_defined_seeds', 'seed_mean', 'seed_std', 'undefined_reason'])}

## Error detection and selective classification

Positive cases are incorrect predictions and the ranking score is `1 - MSP`. Error detection on
`id_test` is primary; `shift_test` is a separate secondary diagnostic. Risk-coverage curves rank
raw MSP at T=1 and do not select an operating point.

{_markdown_frame(tables['error'], ['seed', 'checkpoint_id', 'split', 'n', 'n_incorrect', 'error_rate', 'error_auroc', 'error_aupr', 'correct_msp_mean', 'incorrect_msp_mean', 'undefined_reason'])}

{_markdown_frame(tables['selective'], ['seed', 'checkpoint_id', 'split', 'n', 'n_incorrect', 'full_coverage_risk', 'aurc_discrete'])}

{_markdown_frame(summary_error, ['analysis', 'metric', 'split', 'n_seeds', 'n_defined_seeds', 'seed_mean', 'seed_std', 'undefined_reason'])}

## Shifted-population detection

`id_test` is negative and the `shift_test` population is positive; score is `1 - MSP`.
The shifted participants keep the same two diagnostic classes. The TD-only and ASD-only rows
expose class-composition effects rather than defining a new detector.

{_markdown_frame(tables['shift'], ['seed', 'checkpoint_id', 'diagnostic_group', 'n_id', 'n_shift', 'shift_prevalence', 'shift_auroc', 'shift_aupr', 'id_msp_mean', 'shift_msp_mean', 'undefined_reason'])}

{_markdown_frame(summary_shift, ['analysis', 'metric', 'split', 'subgroup', 'n_seeds', 'n_defined_seeds', 'seed_mean', 'seed_std', 'undefined_reason'])}

## Calibration and temperature scaling

One positive scalar T was fitted per model seed on calibration logits only. NLL, binary Brier,
and five-bin confidence ECE were then evaluated before and after scaling on `id_test` and
`shift_test` separately. Calibration-fit NLL is an optimization diagnostic, not held-out evidence.

{_markdown_frame(temperature_rows, ['seed', 'checkpoint_id', 'temperature', 'calibration_nll_before', 'calibration_nll_after', 'fit_warning'])}

{_markdown_frame(tables['temperature'], ['seed', 'checkpoint_id', 'split', 'n', 'temperature', 'nll_before', 'nll_after', 'brier_binary_before', 'brier_binary_after', 'ece_before', 'ece_after', 'fit_warning'])}

{_markdown_frame(summary_cal, ['analysis', 'metric', 'split', 'stage', 'n_seeds', 'n_defined_seeds', 'seed_mean', 'seed_std', 'undefined_reason'])}

For a fixed binary model and positive T, MSP is monotone in the absolute logit margin, so
rank-based error and shift AUROC/AP must not be described as improved by temperature scaling. The
per-seed checks are in `temperature_invariance_v1.csv`.

## Uncertainty across seeds and participants

Seed SD reflects training-run variability. Participant bootstrap intervals in
`participant_bootstrap_v1.csv` reflect finite-cohort sampling variability for one fixed model and
one evaluated cohort. They do not include temperature-estimation uncertainty, checkpoint
selection uncertainty, training randomness, or site/age population uncertainty.

{_markdown_frame(bootstrap_summary, ['analysis', 'metric', 'split', 'diagnostic_group', 'n_seeds', 'seed_mean', 'seed_std', 'undefined_reason'])}

## Limitations

The study measures robustness of functional-connectivity classification under a predeclared
population or site shift. It does not establish an ASD diagnostic biomarker, clinical
uncertainty, or a neural mechanism. Results can be driven by sample size, class imbalance,
age/diagnosis confounding, site and scanner differences, motion, preprocessing, and imperfect
classifier accuracy. Weak or unstable results remain valid findings; no seed, participant, shift,
or score definition was changed to improve the reported numbers.
"""
    interpretation_path.write_text(interpretation, encoding="utf-8")
    return notes_path, interpretation_path


def write_run_manifest(
    path: Path,
    *,
    config_path: Path,
    config_hash: str,
    run_manifest_path: Path,
    run_manifest_hash: str,
    prediction_manifest: dict[str, Any],
    manifest_path: Path,
    manifest_hash: str,
    entries: list[dict[str, Any]],
    reconciliation: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    metrics_summary: pd.DataFrame,
    figures: list[Path],
    skipped_figures: list[str],
    report_paths: tuple[Path, Path],
    n_resamples: int,
    bootstrap_seed: int,
    status: str,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    output_files = [
        path for path in figures if path.is_file()
    ]
    output_files.extend(p for p in report_paths if p.is_file())
    output_files.extend([
        p for p in tables["paths"] if isinstance(p, Path) and p.is_file()
    ])
    output_files = sorted(set(output_files), key=relative_path)
    payload = {
        "status": status,
        "analysis": "final uncertainty, OOD, and calibration evaluation",
        "scope": reconciliation["scope"],
        "inputs": {
            "evaluation_config": {
                "path": relative_path(config_path), "sha256": config_hash,
            },
            "prediction_manifest": {
                "path": relative_path(run_manifest_path), "sha256": run_manifest_hash,
            },
            "split_manifest": {
                "path": relative_path(manifest_path), "sha256": manifest_hash,
            },
            "task4_release_manifest": {
                "path": reconciliation["release_manifest_path"],
                "sha256": reconciliation["release_manifest_sha256"],
            },
            "predictions": sorted([
                {
                    "seed": int(e["seed"]),
                    "checkpoint_id": str(e["checkpoint_id"]),
                    "path": relative_path(Path(e["prediction_path"])),
                    "sha256": sha256_file(Path(e["prediction_path"])),
                }
                for e in entries
            ], key=lambda item: (item["seed"], item["checkpoint_id"])),
        },
        "data_release": prediction_manifest.get("data_release", prediction_manifest.get("data_release_id")),
        "data_release_sha256": prediction_manifest.get("data_release_sha256"),
        "model_config": prediction_manifest.get("model_config_id", prediction_manifest.get("model_config")),
        "selection_splits": prediction_manifest.get("selection_splits"),
        "task3_acceptance_runner": "not_run_by_task6_cli",
        "counts": reconciliation["counts"],
        "protocol_flags": reconciliation["protocol_flags"],
        "bootstrap": {
            "unit": "participant",
            "resamples": int(n_resamples),
            "seed": int(bootstrap_seed),
            "confidence_level": 0.95,
        },
        "environment": _environment(),
        "metrics_summary_rows": int(len(metrics_summary)),
        "figures": [relative_path(p) for p in figures],
        "skipped_figures": skipped_figures,
        "output_sha256": {
            relative_path(p): sha256_file(p) for p in output_files
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
