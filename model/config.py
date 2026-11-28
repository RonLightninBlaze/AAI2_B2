"""YAML inheritance plus validation of the frozen v1 tuning envelope."""

from copy import deepcopy
from pathlib import Path
import math
import re
import yaml
from .registry import MODEL_SPECS


def _merge(base, extra):
    out = deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def load_config(path, _seen=None):
    path = Path(path).resolve()
    seen = set() if _seen is None else set(_seen)
    if path in seen:
        raise ValueError("Config inheritance cycle")
    seen.add(path)
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Config must be a mapping")
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _merge(load_config(path.parent / parent, seen), cfg)
    validate_config(cfg)
    return cfg


def _keys(section, required, optional=()):
    if not isinstance(section, dict):
        raise ValueError("Every config section must be a mapping")
    missing, unknown = set(required) - section.keys(), section.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"Config keys: missing={sorted(missing)}, unknown={sorted(unknown)}")


def _number(value, low, high, name, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{name} must be within [{low}, {high}]")


def validate_config(cfg):
    _keys(cfg, ("experiment_id", "model", "training", "reproducibility", "output", "data", "runtime"))
    if not isinstance(cfg["experiment_id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", cfg["experiment_id"]):
        raise ValueError("experiment_id must be a simple filename-safe identifier")
    _keys(cfg["model"], ("name", "dropout"))
    if cfg["model"]["name"] not in MODEL_SPECS:
        raise ValueError(f"Only versioned architectures {sorted(MODEL_SPECS)} are supported")
    _number(cfg["model"]["dropout"], .20, .50, "dropout")
    t = cfg["training"]
    _keys(t, ("optimizer", "learning_rate", "weight_decay", "batch_size", "max_epochs",
              "early_stopping_patience", "early_stopping_min_delta", "monitor", "class_weights"))
    if t["optimizer"] != "AdamW" or t["monitor"] != "val_loss":
        raise ValueError("v1 requires AdamW and validation-loss selection")
    _number(t["learning_rate"], 3e-4, 3e-3, "learning_rate")
    _number(t["weight_decay"], 1e-5, 1e-3, "weight_decay")
    if t["batch_size"] not in (16, 32, 64) or isinstance(t["batch_size"], bool):
        raise ValueError("batch_size must be 16, 32, or 64")
    _number(t["max_epochs"], 1, 100, "max_epochs", integer=True)
    if t["early_stopping_patience"] != 10 or t["early_stopping_min_delta"] != 1e-4:
        raise ValueError("v1 freezes early-stopping patience=10 and min_delta=1e-4")
    if t["class_weights"] is not None and t["class_weights"] != "balanced":
        raise ValueError("class_weights must be null or balanced (computed on train only)")
    _keys(cfg["reproducibility"], ("seed",))
    _number(cfg["reproducibility"]["seed"], 0, 2**32 - 1, "seed", integer=True)
    _keys(cfg["output"], ("checkpoint_dir", "prediction_dir"))
    for value in cfg["output"].values():
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Output directories must be nonempty strings")
    d = cfg["data"]
    _keys(d, ("source", "release"), ("synthetic", "npz_path", "manifest_path", "missing_metadata"))
    if not isinstance(d["release"], str) or not d["release"].strip():
        raise ValueError("data.release is required")
    if d["source"] == "synthetic":
        _keys(d.get("synthetic"), ("seed", "train_samples", "validation_samples", "signal", "noise_std"))
        _number(d["synthetic"]["seed"], 0, 2**32 - 1, "fixture seed", integer=True)
    elif d["source"] == "npz":
        if not all(isinstance(d.get(k), str) and d[k].strip() for k in ("npz_path", "manifest_path")):
            raise ValueError("npz data requires npz_path and manifest_path")
    else:
        raise ValueError("data.source must be synthetic or npz")
    if not isinstance(d.get("missing_metadata", {}), dict):
        raise ValueError("missing_metadata must map field names to explanations")
    r = cfg["runtime"]
    _keys(r, ("device", "num_workers", "num_threads"))
    if r["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("runtime.device must be auto, cpu, or cuda")
    _number(r["num_workers"], 0, 32, "num_workers", integer=True)
    _number(r["num_threads"], 1, 64, "num_threads", integer=True)


def resume_signature(cfg):
    """Only outputs, runtime placement, and an extended epoch budget may change."""
    out = deepcopy(cfg)
    out.pop("output")
    out.pop("runtime")
    out["training"].pop("max_epochs")
    return out
