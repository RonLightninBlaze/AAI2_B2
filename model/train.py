"""Configuration-driven train/resume/export CLI. Run from the repository root."""

import argparse
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import warnings
import numpy as np
import torch
import yaml
from .cnn import count_parameters
from .registry import MODEL_SPECS, build_model
from .config import load_config, validate_config, resume_signature
from .data import load_bundle, make_loader, save_bundle
from .engine import train_one_epoch, validate
from .checkpoint import (SCHEMA_VERSION, save_checkpoint, load_checkpoint,
                         checkpoint_identifier, weights_digest, model_from_checkpoint)
from .reproducibility import seed_everything, capture_rng_state, restore_rng_state
from .export import export_predictions


class EarlyStopping:
    """Accept loss < previous accepted best - min_delta; ties are not improvements."""
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.best_val_loss, self.best_epoch, self.bad_epochs = float("inf"), 0, 0

    def update(self, loss, epoch):
        if not np.isfinite(loss):
            raise ValueError("Non-finite validation loss")
        improved = loss < self.best_val_loss - self.min_delta
        if improved:
            self.best_val_loss, self.best_epoch, self.bad_epochs = float(loss), epoch, 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def stopped(self):
        return self.bad_epochs >= self.patience


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device cpu or install a CUDA build")
    if name not in ("cpu", "cuda"):
        raise ValueError("Device must be cpu, cuda, or auto")
    return torch.device(name)


def implementation_digest():
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def environment_info(device):
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                             text=True, timeout=5).strip()
        git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"],
                                                stderr=subprocess.DEVNULL, text=True, timeout=5).strip())
    except (OSError, subprocess.SubprocessError):
        git_commit, git_dirty = None, None
    return {"python": sys.version, "pytorch": str(torch.__version__), "numpy": np.__version__,
            "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "device": str(device), "cuda_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "num_threads": torch.get_num_threads(), "git_commit": git_commit, "git_dirty": git_dirty,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled()}


def peak_memory(device):
    """Process-lifetime peak RSS, not a model-only allocation estimate."""
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = int(rss if sys.platform == "darwin" else rss * 1024)
    except ImportError:
        rss_bytes = None
    return {"peak_process_rss_bytes": rss_bytes,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}


def _json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _history(path, history):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def run_training(config, *, bundle=None, resume=None, stop_after_epochs=None):
    """Return best/last checkpoint paths; resume only at a completed epoch boundary.

    bundle can be supplied by Pair A's adapter directly, with no change to cnn.py.
    stop_after_epochs simulates an orderly interruption; it does not change the
    configured total budget or the selection policy.
    """
    config = deepcopy(config)
    validate_config(config)
    if stop_after_epochs is not None and (not isinstance(stop_after_epochs, int) or stop_after_epochs < 1):
        raise ValueError("stop_after_epochs must be a positive integer")
    runtime, t = config["runtime"], config["training"]
    device = resolve_device(runtime["device"])
    torch.set_num_threads(runtime["num_threads"])
    seed = config["reproducibility"]["seed"]
    seed_everything(seed)
    bundle = load_bundle(config["data"]) if bundle is None else bundle
    if bundle.release != config["data"]["release"]:
        raise ValueError("Bundle release disagrees with data.release")
    fingerprint = bundle.fingerprint()
    train_indices, val_indices = bundle.indices(["train"]), bundle.indices(["validation"])
    train_counts = np.bincount(bundle.y[train_indices], minlength=2)
    if min(train_counts) == 0 or len(np.unique(bundle.y[val_indices])) != 2:
        raise ValueError("Both classes are required in train and validation")
    class_weights = (len(train_indices) / (2 * train_counts)).tolist() if t["class_weights"] == "balanced" else None
    generator = torch.Generator().manual_seed(seed)
    kwargs = dict(batch_size=t["batch_size"], num_workers=runtime["num_workers"], pin_memory=device.type == "cuda")
    train_loader = make_loader(bundle, ["train"], shuffle=True, generator=generator, **kwargs)
    val_loader = make_loader(bundle, ["validation"], **kwargs)
    model_name = config["model"]["name"]
    model = build_model(model_name, {"dropout": config["model"]["dropout"]}).to(device)
    parameter_count = count_parameters(model)
    initialization_sha256 = weights_digest(model.state_dict())
    config_sha256 = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    print(f"model={model_name} parameters={parameter_count} seed={seed} device={device}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    stopper = EarlyStopping(t["early_stopping_patience"], t["early_stopping_min_delta"])
    env, source_digest = environment_info(device), implementation_digest()
    run_dir = Path(config["output"]["checkpoint_dir"]) / config["experiment_id"] / f"seed{seed:02d}"
    best_path, last_path = run_dir / "best.pt", run_dir / "last.pt"
    history, best_snapshot, start_epoch = [], None, 1
    resumed_from = None
    if resume:
        ckpt = load_checkpoint(resume)
        if resume_signature(config) != resume_signature(ckpt["config"]):
            raise ValueError("Resume config changes the experiment; only output/runtime/epoch budget may change")
        if t["max_epochs"] < ckpt["config"]["training"]["max_epochs"]:
            raise ValueError("Resume may extend, but not shorten, the configured total epoch budget")
        if fingerprint != ckpt["data_fingerprint"]:
            raise ValueError("Resume data fingerprint changed; do not resplit or replace data")
        if source_digest != ckpt["implementation_sha256"]:
            raise ValueError("Model implementation changed since checkpoint; use a versioned new experiment")
        if run_dir.exists() and any(run_dir.iterdir()):
            # In-place continuation is only from this directory's latest state.
            if Path(resume).resolve() != last_path.resolve():
                raise FileExistsError("Resume into an empty output directory or use its own last.pt")
        if any(ckpt["environment"].get(k) != env.get(k) for k in ("pytorch", "device", "num_threads")):
            warnings.warn("Environment changed on resume; bitwise continuation is not guaranteed.")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        stopper.best_val_loss = ckpt["best_val_loss"]
        stopper.best_epoch = ckpt["early_stopping"]["best_epoch"]
        stopper.bad_epochs = ckpt["early_stopping"]["bad_epochs"]
        history = deepcopy(ckpt["history"])
        best_snapshot = deepcopy(ckpt.get("best_snapshot", ckpt))
        if best_snapshot["epoch"] != stopper.best_epoch:
            raise ValueError("Missing or inconsistent saved best checkpoint")
        start_epoch = ckpt["epoch"] + 1
        resumed_from = ckpt["checkpoint_id"]
        restore_rng_state(ckpt["rng_state"], generator, device)
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Existing run {run_dir}; choose a new --run-id or resume its last.pt")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    if resume:
        save_checkpoint(best_path, best_snapshot)
        save_checkpoint(last_path, ckpt)
        _history(run_dir / "training_log.csv", history)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started, completed = time.perf_counter(), 0
    for epoch in range(start_epoch, t["max_epochs"] + 1):
        if stopper.stopped:
            break
        train_stats = train_one_epoch(model, train_loader, optimizer, device, class_weights)
        val_stats = validate(model, val_loader, device)
        improved = stopper.update(val_stats["loss"], epoch)
        identifier = checkpoint_identifier(model.state_dict(), seed, epoch, model_name)
        history.append({"epoch": epoch, "train_loss": train_stats["loss"],
                        "train_balanced_accuracy": train_stats.get("balanced_accuracy"),
                        "train_accuracy": train_stats["accuracy"], "val_loss": val_stats["loss"],
                        "val_balanced_accuracy": val_stats["balanced_accuracy"],
                        "val_accuracy": val_stats["accuracy"],
                        "learning_rate": optimizer.param_groups[0]["lr"], "seed": seed,
                        "checkpoint_id": identifier, "accepted_as_best": improved,
                        "best_epoch": stopper.best_epoch, "bad_epochs": stopper.bad_epochs})
        state = {
            "schema_version": SCHEMA_VERSION, "model_name": model_name,
            "model_config": {"dropout": config["model"]["dropout"]},
            "model_state_dict": deepcopy(model.state_dict()),
            "optimizer_state_dict": deepcopy(optimizer.state_dict()), "scheduler_state_dict": None,
            "epoch": epoch, "best_val_loss": stopper.best_val_loss, "seed": seed,
            "class_order": ["TD", "ASD"], "data_release": bundle.release,
            "git_commit": env["git_commit"], "config": deepcopy(config), "checkpoint_id": identifier,
            "weights_sha256": weights_digest(model.state_dict()), "rng_state": capture_rng_state(generator),
            "early_stopping": {"bad_epochs": stopper.bad_epochs, "best_epoch": stopper.best_epoch},
            "data_fingerprint": fingerprint, "history": deepcopy(history), "environment": env,
            "implementation_sha256": source_digest, "resolved_class_weights": class_weights,
            "config_sha256": config_sha256, "initialization_sha256": initialization_sha256,
        }
        if improved:
            best_snapshot = deepcopy(state)
            save_checkpoint(best_path, state)
        state["best_snapshot"] = best_snapshot
        save_checkpoint(last_path, state)
        _history(run_dir / "training_log.csv", history)
        print(f"epoch={epoch:03d} train_loss={train_stats['loss']:.6f} val_loss={val_stats['loss']:.6f} "
              f"val_bal_acc={val_stats['balanced_accuracy']:.4f} best={improved}", flush=True)
        completed += 1
        if stop_after_epochs is not None and completed >= stop_after_epochs:
            break
    if not history:
        raise RuntimeError("No completed epoch/checkpoint")
    reason = ("early_stopping" if stopper.stopped else "max_epochs" if history[-1]["epoch"] >= t["max_epochs"] else "interrupted_after_epoch")
    manifest = {"experiment_id": config["experiment_id"], "model_name": model_name,
                "model_config_version": MODEL_SPECS[model_name]["config_version"],
                "config_sha256": config_sha256, "initialization_sha256": initialization_sha256,
                "data_release": bundle.release, "data_fingerprint": fingerprint,
                "seed": seed, "parameter_count": parameter_count,
                "parameter_bytes_float32": parameter_count * 4,
                "optimizer_parameter_gradient_bytes_estimate": parameter_count * 4 * 4,
                "train_count": len(train_indices), "validation_count": len(val_indices),
                "resolved_class_weights": class_weights, "best_epoch": stopper.best_epoch,
                "best_val_loss": stopper.best_val_loss, "best_checkpoint_id": best_snapshot["checkpoint_id"],
                "last_checkpoint_id": history[-1]["checkpoint_id"], "last_epoch": history[-1]["epoch"],
                "stop_reason": reason, "resumed_from": resumed_from,
                "session_seconds": time.perf_counter() - started, "environment": env,
                "implementation_sha256": source_digest, **peak_memory(device)}
    _json(run_dir / "run_manifest.json", manifest)
    return {"best_checkpoint": str(best_path), "last_checkpoint": str(last_path),
            "run_dir": str(run_dir), "manifest": manifest}


def run_export(checkpoint_path, *, config=None, splits=("validation",), device="cpu", output=None):
    ckpt = load_checkpoint(checkpoint_path)
    cfg = deepcopy(ckpt["config"]) if config is None else deepcopy(config)
    validate_config(cfg)
    if cfg["model"] != ckpt["config"]["model"]:
        raise ValueError("Export config disagrees with checkpoint model")
    bundle = load_bundle(cfg["data"])
    if bundle.fingerprint() != ckpt["data_fingerprint"]:
        raise ValueError("Export must use the exact frozen data release recorded in the checkpoint")
    device = resolve_device(device)
    torch.set_num_threads(cfg["runtime"]["num_threads"])
    model = model_from_checkpoint(ckpt, device)
    loader = make_loader(bundle, list(splits), cfg["training"]["batch_size"],
                         num_workers=cfg["runtime"]["num_workers"], pin_memory=device.type == "cuda")
    expected = [bundle.metadata[i]["subject_id"] for i in bundle.indices(list(splits))]
    if output is None:
        output = Path(cfg["output"]["prediction_dir"]) / cfg["experiment_id"] / f"predictions_seed{ckpt['seed']:02d}.csv"
    rows = export_predictions(model, loader, device, output, seed=ckpt["seed"],
                              checkpoint_id=ckpt["checkpoint_id"], expected_subject_ids=expected)
    print(f"Exported {len(rows)} participants from {ckpt['checkpoint_id']} to {output}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train", help="Train or resume at an epoch boundary")
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    train_parser.add_argument("--run-id")
    train_parser.add_argument("--seed", type=int)
    train_parser.add_argument("--resume")
    train_parser.add_argument("--stop-after-epochs", type=int)
    export_parser = sub.add_parser("export", help="Export raw logits from one explicit checkpoint")
    export_parser.add_argument("--checkpoint", required=True)
    export_parser.add_argument("--config", help="Optional relocated data paths; data bytes/IDs must match")
    export_parser.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda"))
    export_parser.add_argument("--splits", nargs="+", default=["validation"])
    export_parser.add_argument("--output")
    fixture_parser = sub.add_parser("fixture", help="Write synthetic NPZ and manifest for an adapter demonstration")
    fixture_parser.add_argument("--config", default="experiments/synthetic_smoke_v1.yaml")
    fixture_parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "train":
        cfg = load_config(args.config)
        if args.device is not None:
            cfg["runtime"]["device"] = args.device
        if args.run_id is not None:
            cfg["experiment_id"] = args.run_id
        if args.seed is not None:
            cfg["reproducibility"]["seed"] = args.seed
        result = run_training(cfg, resume=args.resume, stop_after_epochs=args.stop_after_epochs)
        print(json.dumps(result, indent=2))
    elif args.command == "export":
        cfg = load_config(args.config) if args.config else None
        run_export(args.checkpoint, config=cfg, splits=args.splits, device=args.device, output=args.output)
    else:
        cfg = load_config(args.config)
        if cfg["data"]["source"] != "synthetic":
            raise ValueError("The fixture command only generates synthetic data")
        save_bundle(load_bundle(cfg["data"]), args.output)


if __name__ == "__main__":
    main()
