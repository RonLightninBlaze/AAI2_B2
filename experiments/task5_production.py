"""Task 5: intake, pilot, validation-only selection, freeze and seed runs.

Run from the repository root. No calibration or final-test metrics are computed.
Every output package is private/local; only explicitly fabricated fixtures may
be shared. Completed seed artifacts are verified, never silently overwritten.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
import yaml

from evaluation.schema import read_and_validate_predictions
from model.checkpoint import load_checkpoint, model_from_checkpoint
from model.config import load_config, validate_config
from model.data import load_bundle, make_loader, make_synthetic_bundle, save_bundle
from model.engine import validate
from model.train import EarlyStopping, implementation_digest, resolve_device, run_export, run_training
from model.registry import build_model
from src.release_validation import validate_release, write_release_manifest

REQUIRED_EXPORTS = {"calibration", "id_test", "shift_test"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def verify_declaration(saved, current):
    recorded = {key: value for key, value in saved.items() if key not in {"created_at", "declaration_sha256"}}
    if object_hash(recorded) != saved["declaration_sha256"] or saved["declaration_sha256"] != object_hash(current):
        raise ValueError("Package is frozen to another plan/code/release; use a new output_dir")


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_plan(path):
    plan = yaml.safe_load(Path(path).read_text())
    keys = {"version", "mode", "base_config", "release_dir", "release_sha256",
            "manifest_sha256", "output_dir", "seeds", "pilot_epochs", "tuning_seed",
            "candidates", "export_splits"}
    if not isinstance(plan, dict) or set(plan) != keys or plan["version"] != 1:
        raise ValueError("Expected the exact Task 5 v1 plan schema")
    if plan["mode"] not in {"production", "exploratory", "NONFINAL"}:
        raise ValueError("mode must be production, exploratory or NONFINAL")
    seeds = plan["seeds"]
    if not isinstance(seeds, list) or not seeds or any(
            type(s) is not int or not 0 <= s < 2**32 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct nonnegative 32-bit integers")
    if plan["mode"] in {"production", "exploratory"} and len(seeds) < 3:
        raise ValueError("Full runs require at least three predeclared seeds")
    if type(plan["tuning_seed"]) is not int or not 0 <= plan["tuning_seed"] < 2**32:
        raise ValueError("Invalid tuning seed")
    if type(plan["pilot_epochs"]) is not int or plan["pilot_epochs"] not in (1, 2):
        raise ValueError("The NONFINAL pilot must use one or two epochs")
    splits = plan["export_splits"]
    if not isinstance(splits, list) or len(set(splits)) != len(splits) or not REQUIRED_EXPORTS <= set(splits):
        raise ValueError("Export must include calibration, id_test, shift_test exactly once")
    if set(splits) - (REQUIRED_EXPORTS | {"validation", "train"}):
        raise ValueError("Unknown export split")
    for key in ("release_sha256", "manifest_sha256"):
        value = plan[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"Fill {key} from the verified release before running")
    candidates = plan["candidates"]
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
        raise ValueError("Predeclare one to three validation-only candidates")
    seen = set()
    for candidate in candidates:
        if set(candidate) != {"id", "learning_rate", "weight_decay", "dropout"}:
            raise ValueError("Candidate may change only learning_rate, weight_decay and dropout")
        identifier = candidate["id"]
        if not isinstance(identifier, str) or not identifier.isidentifier() or identifier in seen:
            raise ValueError("Candidate IDs must be unique identifiers")
        seen.add(identifier)
    base = load_config(plan["base_config"])
    if base["training"]["class_weights"] is not None:
        raise ValueError("Task 5 v1 requires unweighted cross entropy")
    for candidate in candidates:
        cfg = deepcopy(base)
        cfg["training"].update({k: candidate[k] for k in ("learning_rate", "weight_decay")})
        cfg["model"]["dropout"] = candidate["dropout"]
        validate_config(cfg)
    return plan, base


def intake(plan):
    """Checks all release bytes/metadata; performs no fitting or outcome scoring."""
    release = validate_release(
        plan["release_dir"], expected_release_sha256=plan["release_sha256"],
        expected_manifest_sha256=plan["manifest_sha256"],
        require_accepted=plan["mode"] == "production")
    if plan["mode"] == "exploratory":
        if release["kind"] != "abide" or release["status"] != "NONFINAL":
            raise ValueError("Exploratory runs require a NONFINAL real ABIDE Task 4 release.")
        if release["post_qc_gate_failures"]:
            raise ValueError("Exploratory runs require passing technical post-QC gates.")
    return release


def config_for(plan, base, release, candidate, phase, seed):
    cfg = deepcopy(base)
    cfg["experiment_id"] = phase
    cfg["training"].update({k: candidate[k] for k in ("learning_rate", "weight_decay")})
    cfg["model"]["dropout"] = candidate["dropout"]
    cfg["reproducibility"]["seed"] = seed
    cfg["output"] = {"checkpoint_dir": str(Path(plan["output_dir"]) / "checkpoints"),
                     "prediction_dir": str(Path(plan["output_dir"]) / "predictions")}
    directory = Path(plan["release_dir"]).resolve()
    cfg["data"] = {"source": "npz", "release": release["release_id"],
                   "npz_path": str(directory / "connectivity.npz"),
                   "manifest_path": str(directory / "split_manifest_v1.csv"), "missing_metadata": {}}
    validate_config(cfg)
    return cfg


def verify_cpu_interface(cfg, bundle):
    """One CPU batch before optimization, regardless of the training accelerator."""
    torch.set_num_threads(cfg["runtime"]["num_threads"])
    batch = next(iter(make_loader(bundle, ["train"], min(2, cfg["training"]["batch_size"]))))
    model = build_model(cfg["model"]["name"], {"dropout": cfg["model"]["dropout"]}).eval()
    with torch.no_grad():
        logits = model(batch["x"])
    if (batch["x"].dtype != torch.float32 or batch["y"].dtype != torch.long
            or logits.shape != (len(batch["y"]), 2) or not torch.isfinite(logits).all()):
        raise ValueError("CPU interface intake failed")
    return {"device": "cpu", "input_shape": list(batch["x"].shape), "target_dtype": "int64",
            "logit_shape": list(logits.shape), "class_order": ["TD", "ASD"], "status": "passed"}


def completed_training(cfg):
    """Continue only unfinished epoch-boundary runs; reuse completed runs read-only."""
    run_dir = Path(cfg["output"]["checkpoint_dir"]) / cfg["experiment_id"] / f"seed{cfg['reproducibility']['seed']:02d}"
    last = run_dir / "last.pt"
    if last.exists():
        ckpt = load_checkpoint(last)
        if ckpt["config"] != cfg or ckpt["implementation_sha256"] != implementation_digest():
            raise ValueError("Existing run has different config or implementation; choose a new package")
        finished = (ckpt["epoch"] >= cfg["training"]["max_epochs"] or
                    ckpt["early_stopping"]["bad_epochs"] >= cfg["training"]["early_stopping_patience"])
        if finished and (run_dir / "run_manifest.json").exists():
            return {"best_checkpoint": str(run_dir / "best.pt"), "last_checkpoint": str(last),
                    "run_dir": str(run_dir), "manifest": read_json(run_dir / "run_manifest.json")}
        return run_training(cfg, resume=last)
    return run_training(cfg)


def verify_best(result, cfg, bundle):
    """Replay min_delta selection, check full stopping, then reproduce validation CE."""
    best = load_checkpoint(result["best_checkpoint"])
    last = load_checkpoint(result["last_checkpoint"])
    if best["config"] != cfg or last["config"] != cfg:
        raise ValueError("Selected checkpoint config mismatch")
    if best["data_fingerprint"] != bundle.fingerprint() or last["data_fingerprint"] != bundle.fingerprint():
        raise ValueError("Selected checkpoint data mismatch")
    if last["epoch"] < cfg["training"]["max_epochs"] and last["early_stopping"]["bad_epochs"] < 10:
        raise ValueError("Interrupted run cannot be exported as completed")
    stopper = EarlyStopping(10, 1e-4)
    if len(last["history"]) != last["epoch"]:
        raise ValueError("Last checkpoint epoch disagrees with its history")
    for epoch, row in enumerate(last["history"], 1):
        if row["epoch"] != epoch or stopper.stopped:
            raise ValueError("Invalid epoch history")
        improved = stopper.update(row["val_loss"], epoch)
        if improved != row["accepted_as_best"] or row["best_epoch"] != stopper.best_epoch:
            raise ValueError("Early-stopping history does not match the frozen rule")
    if best["epoch"] != stopper.best_epoch or best["best_val_loss"] != stopper.best_val_loss:
        raise ValueError("Export checkpoint is not the validation-selected best")
    if (last["early_stopping"] != {"best_epoch": stopper.best_epoch, "bad_epochs": stopper.bad_epochs}
            or last["best_val_loss"] != stopper.best_val_loss
            or last["history"][stopper.best_epoch - 1]["checkpoint_id"] != best["checkpoint_id"]):
        raise ValueError("Checkpoint selection state disagrees with replayed history")
    manifest = result["manifest"]
    if manifest["best_checkpoint_id"] != best["checkpoint_id"] or manifest["best_epoch"] != best["epoch"]:
        raise ValueError("Run manifest identifies a different checkpoint")
    torch.set_num_threads(cfg["runtime"]["num_threads"])
    device = resolve_device(cfg["runtime"]["device"])
    stats = validate(model_from_checkpoint(best, device),
                     make_loader(bundle, ["validation"], cfg["training"]["batch_size"]), device)
    if not np.isclose(stats["loss"], best["best_val_loss"], atol=1e-5, rtol=1e-5):
        raise ValueError("Reloaded best checkpoint does not reproduce validation loss")
    return best, stats


def verify_export(path, bundle, splits, seed, checkpoint_id):
    """Task 3 ingestion plus exact ID, split, label and checkpoint coverage."""
    frame = read_and_validate_predictions(path)
    expected = {bundle.metadata[i]["subject_id"]: (bundle.metadata[i]["split"], int(bundle.y[i]))
                for i in bundle.indices(splits)}
    if len(frame) != len(expected) or set(frame.subject_id) != set(expected):
        raise ValueError("Export coverage differs from the frozen manifest")
    if set(frame.seed) != {seed} or set(frame.checkpoint_id) != {checkpoint_id}:
        raise ValueError("Export seed/checkpoint mismatch")
    for row in frame.itertuples():
        if (row.split, row.y_true) != expected[row.subject_id]:
            raise ValueError("Export label/split differs from frozen manifest")
    return {split: int((frame.split == split).sum()) for split in splits}


def artifact_hashes(root, paths):
    return {str(Path(path).relative_to(root)): sha256(path) for path in paths}


def check_hashes(root, mapping):
    for relative, expected in mapping.items():
        if sha256(Path(root) / relative) != expected:
            raise ValueError(f"Frozen artifact changed: {relative}")


def verify_selection(root, plan, frozen, declaration_digest):
    if frozen["declaration_sha256"] != declaration_digest or frozen["seeds"] != plan["seeds"]:
        raise ValueError("Frozen seed/config selection mismatch")
    check_hashes(root, frozen["tuning_artifacts"])
    with (Path(root) / "tuning_results.csv").open() as stream:
        scores = list(csv.DictReader(stream))
    if [r["candidate"] for r in scores] != [c["id"] for c in plan["candidates"]]:
        raise ValueError("Tuning results differ from the declared candidates")
    losses = [float(row["validation_loss"]) for row in scores]
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite tuning results")
    selected = min(range(len(losses)), key=lambda index: losses[index])
    if frozen["candidate"] != plan["candidates"][selected]:
        raise ValueError("Frozen candidate is not the validation-selected configuration")


def learning_curve(result, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    last = load_checkpoint(result["last_checkpoint"])
    history = last["history"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    epochs = [row["epoch"] for row in history]
    for label, prefix in (("Train", "train"), ("Validation", "val")):
        axes[0].plot(epochs, [r[f"{prefix}_loss"] for r in history], label=label)
        axes[1].plot(epochs, [r[f"{prefix}_balanced_accuracy"] for r in history], label=label)
    for ax, ylabel in zip(axes, ("Cross-entropy", "Balanced accuracy")):
        ax.axvline(last["early_stopping"]["best_epoch"], color="gray", linestyle="--", label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.legend()
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def run_plan(path):
    plan, base = load_plan(path)
    release = intake(plan)
    root = Path(plan["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    if (root / "package_checksums.json").exists():
        verify_package(path)
        return {"output_dir": str(root), "scope": plan["mode"], "completed_seeds": plan["seeds"],
                "real_data_task5_complete": plan["mode"] in {"production", "exploratory"}}
    declaration = {"plan": plan, "base_config": base, "model_source_sha256": implementation_digest(),
                   "runner_sha256": sha256(__file__), "release_sha256": release["release_sha256"]}
    digest = object_hash(declaration)
    declaration_path = root / "predeclared_plan.json"
    if declaration_path.exists():
        verify_declaration(read_json(declaration_path), declaration)
    else:
        if any(root.iterdir()):
            raise FileExistsError("Output directory must be empty or have a matching predeclaration")
        write_json(declaration_path, {**declaration, "declaration_sha256": digest, "created_at": now()}, immutable=True)
    write_json(root / "intake_validation.json", release)
    cfg = config_for(plan, base, release, plan["candidates"][0], "pilot_NONFINAL", plan["tuning_seed"])
    bundle = load_bundle(cfg["data"])
    write_json(root / "cpu_interface_validation.json", verify_cpu_interface(cfg, bundle))
    # Pilot reads train and validation only; even its exported rows are validation-only.
    pilot_cfg = deepcopy(cfg)
    pilot_cfg["training"]["max_epochs"] = plan["pilot_epochs"]
    pilot = completed_training(pilot_cfg)
    pilot_best, _ = verify_best(pilot, pilot_cfg, bundle)
    pilot_export = root / "pilot" / "validation_NONFINAL.csv"
    if not pilot_export.exists():
        run_export(pilot["best_checkpoint"], splits=["validation"], output=pilot_export,
                   device=pilot_cfg["runtime"]["device"])
    verify_export(pilot_export, bundle, ["validation"], plan["tuning_seed"], pilot_best["checkpoint_id"])
    frozen_path = root / "frozen_selection.json"
    if frozen_path.exists():
        frozen = read_json(frozen_path)
        verify_selection(root, plan, frozen, digest)
    else:
        tuning = []
        tuning_files = []
        for candidate in plan["candidates"]:
            intake(plan)
            candidate_cfg = config_for(plan, base, release, candidate, f"tuning_{candidate['id']}", plan["tuning_seed"])
            result = completed_training(candidate_cfg)
            best, stats = verify_best(result, candidate_cfg, bundle)
            tuning.append({"candidate": candidate["id"], "validation_loss": stats["loss"],
                           "validation_balanced_accuracy": stats["balanced_accuracy"], "best_epoch": best["epoch"],
                           "checkpoint_id": best["checkpoint_id"], "config_sha256": object_hash(candidate_cfg)})
            tuning_files += [result["best_checkpoint"], str(Path(result["run_dir"]) / "run_manifest.json")]
        # Exact ties choose declaration order. No held-out result is read here.
        selected_index = min(range(len(tuning)), key=lambda i: tuning[i]["validation_loss"])
        write_csv(root / "tuning_results.csv", tuning)
        tuning_files.append(str(root / "tuning_results.csv"))
        frozen = {"created_at": now(), "declaration_sha256": digest, "mode": plan["mode"],
                  "candidate": plan["candidates"][selected_index], "seeds": plan["seeds"],
                  "selection_rule": "minimum validation cross-entropy; ties use declaration order",
                  "tuning_results": tuning, "tuning_artifacts": artifact_hashes(root, tuning_files)}
        write_json(frozen_path, frozen, immutable=True)
    verify_selection(root, plan, frozen, digest)
    frozen_hash = sha256(frozen_path)
    rows, failures = [], []
    for seed in plan["seeds"]:
        done_path = root / f"seed{seed:02d}_complete.json"
        try:
            intake(plan)
            if sha256(frozen_path) != frozen_hash:
                raise ValueError("Selection changed while production was running")
            if done_path.exists():
                done = read_json(done_path)
                if done["frozen_selection_sha256"] != frozen_hash:
                    raise ValueError("Completed seed belongs to another selection")
                check_hashes(root, done["artifacts"])
                rows.append(done["summary"])
                continue
            seed_cfg = config_for(plan, base, release, frozen["candidate"], "production", seed)
            result = completed_training(seed_cfg)
            best, stats = verify_best(result, seed_cfg, bundle)
            intake(plan)  # Fail on post-training release mutation before any held-out inference.
            prediction = root / "predictions" / f"predictions_seed{seed:02d}.csv"
            if not prediction.exists():
                run_export(result["best_checkpoint"], splits=plan["export_splits"], output=prediction,
                           device=seed_cfg["runtime"]["device"])
            else:
                # A crash may occur after export but before finalization. Recompute and compare bytes.
                recheck = root / "predictions" / f".seed{seed:02d}_recheck.csv"
                if recheck.exists():
                    recheck.unlink()
                run_export(result["best_checkpoint"], splits=plan["export_splits"], output=recheck,
                           device=seed_cfg["runtime"]["device"])
                equal = sha256(recheck) == sha256(prediction)
                recheck.unlink()
                if not equal:
                    raise ValueError("Existing export differs from selected checkpoint; refusing overwrite")
            coverage = verify_export(prediction, bundle, plan["export_splits"], seed, best["checkpoint_id"])
            log = root / "logs" / f"production_seed{seed:02d}_epochs.csv"
            log.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(result["run_dir"]) / "training_log.csv", log)
            curve = root / "figures" / f"seed{seed:02d}_learning_curve.png"
            learning_curve(result, curve)
            manifest = result["manifest"]
            row = {"seed": seed, "run_id": f"production_seed{seed:02d}", "status": "complete",
                   "scope": plan["mode"], "model_name": best["model_name"],
                   "data_release": release["release_id"], "release_sha256": release["release_sha256"],
                   "manifest_sha256": release["manifest_sha256"], "data_fingerprint": bundle.fingerprint(),
                   "config_sha256": object_hash(seed_cfg), "git_commit": best["git_commit"],
                   "environment": json.dumps(best["environment"], sort_keys=True),
                   "best_epoch": best["epoch"], "best_val_loss": stats["loss"],
                   "val_balanced_accuracy": stats["balanced_accuracy"], "parameter_count": manifest["parameter_count"],
                   "checkpoint_id": best["checkpoint_id"], "checkpoint_sha256": sha256(result["best_checkpoint"]),
                   "predictions_sha256": sha256(prediction), "stop_reason": manifest["stop_reason"],
                   "last_epoch": manifest["last_epoch"], "session_seconds": manifest["session_seconds"],
                   "peak_process_rss_bytes": manifest["peak_process_rss_bytes"],
                   "initial_weights_sha256": manifest["initialization_sha256"]}
            artifacts = [result["best_checkpoint"], result["last_checkpoint"], prediction, log, curve,
                         Path(result["run_dir"]) / "training_log.csv", Path(result["run_dir"]) / "config_resolved.yaml",
                         Path(result["run_dir"]) / "run_manifest.json"]
            write_json(done_path, {"completed_at": now(), "frozen_selection_sha256": frozen_hash,
                                  "summary": row, "coverage": coverage,
                                  "artifacts": artifact_hashes(root, artifacts)}, immutable=True)
            rows.append(row)
        except Exception as exc:
            failure = {"seed": seed, "run_id": f"production_seed{seed:02d}", "status": "failed",
                       "scope": plan["mode"], "error": f"{type(exc).__name__}: {exc}"}
            rows.append(failure)
            failures.append(failure)
            write_json(root / f"seed{seed:02d}_failure.json", {**failure, "recorded_at": now()})
        write_csv(root / "run_manifest_v1.csv", rows)
    write_csv(root / "run_manifest_v1.csv", rows)
    complete = [row for row in rows if row["status"] == "complete"]
    write_csv(root / "training_summary_v1.csv", complete)
    write_diagnostics(root, plan, frozen, complete, failures, bundle)
    if failures:
        raise RuntimeError(f"{len(failures)} seed(s) failed; see run_manifest_v1.csv. Retry the unchanged plan to resume.")
    verify_package(path)
    return {"output_dir": str(root), "scope": plan["mode"], "completed_seeds": plan["seeds"],
            "real_data_task5_complete": plan["mode"] in {"production", "exploratory"}}


def write_diagnostics(root, plan, frozen, rows, failures, bundle):
    train_indices = bundle.indices(["train"])
    counts = np.bincount(bundle.y[train_indices], minlength=2)
    majority = int(np.argmax(counts))
    val_y = bundle.y[bundle.indices(["validation"])]
    text = ["# Task 5 overfitting diagnostics", "", f"Scope: **{plan['mode']}**. Model selection reads train/validation only.",
            f"Selected candidate: `{frozen['candidate']['id']}`. No test metrics or temperature scaling computed.", "",
            f"Training-only majority baseline predicts {'TD' if majority == 0 else 'ASD'}; validation accuracy "
            f"{np.mean(val_y == majority):.4f}, balanced accuracy 0.5000.", "",
            "| Seed | Best / last epoch | Validation CE | Validation balanced accuracy | Train CE at selected epoch |",
            "| --- | --- | --- | --- | --- |"]
    for row in rows:
        result_dir = root / "checkpoints" / "production" / f"seed{row['seed']:02d}"
        best = load_checkpoint(result_dir / "best.pt")
        train_loss = best["history"][-1]["train_loss"]
        text.append(f"| {row['seed']} | {row['best_epoch']} / {row['last_epoch']} | {row['best_val_loss']:.6f} | "
                    f"{row['val_balanced_accuracy']:.4f} | {train_loss:.6f} |")
    text += ["", "Training CE uses training-mode dropout and changing weights; validation CE uses eval mode.",
             "Learning curves in `figures/` mark each selected epoch. Inspect the gap together with convergence; "
             "a synthetic fixture cannot establish clinical generalization.", "",
             f"Completed seeds: {len(rows)}; failures this invocation: {len(failures)}."]
    if len(rows) > 1:
        losses = [r["best_val_loss"] for r in rows]
        text.append(f"Validation CE mean ± sample SD: {np.mean(losses):.6f} ± {np.std(losses, ddof=1):.6f}.")
    text += [f"- Seed {failure['seed']}: {failure['error']}" for failure in failures]
    (root / "overfitting_diagnostics_v1.md").write_text("\n".join(text) + "\n")


def verify_package(path):
    plan, base = load_plan(path)
    release = intake(plan)
    root = Path(plan["output_dir"])
    package_path = root / "package_checksums.json"
    if package_path.exists():
        check_hashes(root, read_json(package_path)["artifacts"])
    declaration = read_json(root / "predeclared_plan.json")
    current = {"plan": plan, "base_config": base, "model_source_sha256": implementation_digest(),
               "runner_sha256": sha256(__file__), "release_sha256": release["release_sha256"]}
    verify_declaration(declaration, current)
    frozen = read_json(root / "frozen_selection.json")
    verify_selection(root, plan, frozen, declaration["declaration_sha256"])
    bundle = load_bundle(config_for(plan, base, release, frozen["candidate"], "production", plan["seeds"][0])["data"])
    checkpoint_ids, initializations, hashes = set(), set(), {}
    for seed in plan["seeds"]:
        done_path = root / f"seed{seed:02d}_complete.json"
        done = read_json(done_path)
        if done["frozen_selection_sha256"] != sha256(root / "frozen_selection.json"):
            raise ValueError("Seed selection checksum mismatch")
        check_hashes(root, done["artifacts"])
        row = done["summary"]
        if row["seed"] != seed or row["data_fingerprint"] != bundle.fingerprint():
            raise ValueError("Run seed/data mismatch")
        checkpoint_ids.add(row["checkpoint_id"])
        initializations.add(row["initial_weights_sha256"])
        verify_export(root / "predictions" / f"predictions_seed{seed:02d}.csv", bundle,
                      plan["export_splits"], seed, row["checkpoint_id"])
        hashes.update(done["artifacts"])
        hashes[str(done_path.relative_to(root))] = sha256(done_path)
    if len(checkpoint_ids) != len(plan["seeds"]) or len(initializations) != len(plan["seeds"]):
        raise ValueError("Seeds must have distinct checkpoints and initial weights")
    for name in ("predeclared_plan.json", "frozen_selection.json", "intake_validation.json",
                 "cpu_interface_validation.json", "run_manifest_v1.csv", "training_summary_v1.csv",
                 "overfitting_diagnostics_v1.md"):
        hashes[name] = sha256(root / name)
    hashes.update(frozen["tuning_artifacts"])
    summary = {"scope": plan["mode"], "completed_seeds": plan["seeds"], "verified_at": now(),
               "task3_ingestion": "passed for every seed", "release_sha256": release["release_sha256"],
               "artifacts": hashes, "final_test_metrics_computed": False}
    if not package_path.exists():
        write_json(package_path, summary, immutable=True)
    return summary


def make_fixture(output):
    """Fabricate a tiny learnable five-way systems fixture; never derive ABIDE claims."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    bundle = make_synthetic_bundle(seed=20261124, train_samples=32, validation_samples=64,
                                   release="NONFINAL_task5_synthetic_v1")
    for label in (0, 1):
        indices = [i for i, row in enumerate(bundle.metadata) if row["split"] == "validation" and bundle.y[i] == label]
        for position, index in enumerate(indices):
            split = ["validation", "calibration", "id_test", "shift_test"][position // 8]
            bundle.metadata[index]["split"] = split
            bundle.metadata[index]["age"] = "10.0" if split == "shift_test" else "20.0"
    release_dir = output / "release"
    save_bundle(bundle, release_dir)
    write_release_manifest(release_dir, bundle.release, kind="synthetic")
    info = validate_release(release_dir)
    plan = yaml.safe_load(Path("configs/brainnetcnn_production_v1.yaml").read_text())
    plan.update(mode="NONFINAL", release_dir=str(release_dir.resolve()),
                release_sha256=info["release_sha256"], manifest_sha256=info["manifest_sha256"],
                output_dir=str((output / "run").resolve()))
    (output / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    return str(output / "plan.yaml")


def run_pilot(path):
    """A standalone one/two-epoch real-data integration pilot, before acceptance.

    Only train and validation participate. No candidate search, held-out export,
    or production result is produced. Use a separate output directory/plan.
    """
    plan, base = load_plan(path)
    if plan["mode"] != "NONFINAL":
        raise ValueError("Standalone pilot requires an explicitly NONFINAL plan")
    release = intake(plan)
    root = Path(plan["output_dir"])
    cfg = config_for(plan, base, release, plan["candidates"][0], "pilot_NONFINAL", plan["tuning_seed"])
    cfg["training"]["max_epochs"] = plan["pilot_epochs"]
    declaration = {"plan": plan, "base_config": base, "model_source_sha256": implementation_digest(),
                   "runner_sha256": sha256(__file__), "release_sha256": release["release_sha256"]}
    root.mkdir(parents=True, exist_ok=True)
    declared = root / "pilot_declaration.json"
    if declared.exists():
        verify_declaration(read_json(declared), declaration)
    else:
        if any(root.iterdir()):
            raise FileExistsError("Pilot output directory must be empty")
        write_json(declared, {**declaration, "declaration_sha256": object_hash(declaration),
                              "created_at": now()}, immutable=True)
    report = root / "pilot_validation.json"
    if report.exists():
        saved = read_json(report)
        check_hashes(root, saved["artifacts"])
        return saved
    bundle = load_bundle(cfg["data"])
    interface = verify_cpu_interface(cfg, bundle)
    result = completed_training(cfg)
    best, stats = verify_best(result, cfg, bundle)
    prediction = root / "validation_NONFINAL.csv"
    intake(plan)
    if not prediction.exists():
        run_export(result["best_checkpoint"], splits=["validation"], output=prediction,
                   device=cfg["runtime"]["device"])
    coverage = verify_export(prediction, bundle, ["validation"], plan["tuning_seed"], best["checkpoint_id"])
    summary = {"scope": "NONFINAL_PILOT", "validation": stats, "coverage": coverage, "cpu_interface": interface,
               "splits_used_for_optimization": ["train"], "splits_used_for_selection": ["validation"],
               "final_test_metrics_computed": False,
               "artifacts": artifact_hashes(root, [declared, prediction, result["best_checkpoint"],
                                                   result["last_checkpoint"]])}
    write_json(report, summary, immutable=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("intake", "pilot", "run", "verify"):
        sub.add_parser(name).add_argument("--config", required=True)
    sub.add_parser("fixture").add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "fixture":
        print(make_fixture(args.output))
    elif args.command == "intake":
        print(json.dumps(intake(load_plan(args.config)[0]), indent=2))
    elif args.command == "run":
        print(json.dumps(run_plan(args.config), indent=2))
    elif args.command == "pilot":
        print(json.dumps(run_pilot(args.config), indent=2))
    else:
        result = verify_package(args.config)
        print(json.dumps({k: v for k, v in result.items() if k != "artifacts"}, indent=2))


if __name__ == "__main__":
    main()
