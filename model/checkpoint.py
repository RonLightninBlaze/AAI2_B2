"""Schema-v1, weights-only-loadable project checkpoints; atomic writes."""

from pathlib import Path
import hashlib
import os
import tempfile
import torch
from .registry import MODEL_SPECS, build_model

SCHEMA_VERSION = 1
REQUIRED_KEYS = {
    "schema_version", "model_name", "model_config", "model_state_dict",
    "optimizer_state_dict", "scheduler_state_dict", "epoch", "best_val_loss",
    "seed", "class_order", "data_release", "git_commit", "config",
    "checkpoint_id", "weights_sha256", "rng_state", "early_stopping",
    "data_fingerprint", "history", "environment", "implementation_sha256",
}


def weights_digest(state):
    h = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(tensor.dtype).encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def checkpoint_identifier(state, seed, epoch, model_name="ConnectivityCNN_v1"):
    if model_name not in MODEL_SPECS:
        raise ValueError("Unsupported checkpoint model")
    return f"{model_name}_seed{seed:02d}_epoch{epoch:03d}_{weights_digest(state)[:12]}"


def save_checkpoint(path, checkpoint):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(checkpoint, temp)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def load_checkpoint(path):
    # Only project/trusted checkpoints. Restricted loading is not a blanket
    # guarantee that arbitrary untrusted files are safe.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or REQUIRED_KEYS - checkpoint.keys():
        raise ValueError("Incomplete project checkpoint schema")
    if checkpoint["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported checkpoint schema_version")
    if checkpoint["model_name"] not in MODEL_SPECS or checkpoint["class_order"] != ["TD", "ASD"]:
        raise ValueError("Checkpoint model or class order conflicts with project contract")
    if checkpoint["config"].get("model") != {"name": checkpoint["model_name"], **checkpoint["model_config"]}:
        raise ValueError("Checkpoint model configuration disagrees with its recorded training config")
    if checkpoint["weights_sha256"] != weights_digest(checkpoint["model_state_dict"]):
        raise ValueError("Checkpoint weights digest mismatch")
    if checkpoint["checkpoint_id"] != checkpoint_identifier(
            checkpoint["model_state_dict"], checkpoint["seed"], checkpoint["epoch"], checkpoint["model_name"]):
        raise ValueError("Checkpoint identifier does not identify these weights")
    if checkpoint["scheduler_state_dict"] is not None:
        raise ValueError("v1 uses no scheduler; a scheduler requires a versioned extension")
    return checkpoint


def model_from_checkpoint(checkpoint, device="cpu"):
    model = build_model(checkpoint["model_name"], checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval()


def load_model(path, device="cpu"):
    checkpoint = load_checkpoint(path)
    return model_from_checkpoint(checkpoint, device), checkpoint
