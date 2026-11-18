from copy import deepcopy
from pathlib import Path
import pytest
import torch
from model.config import load_config
from model.train import run_training
from model.checkpoint import load_checkpoint, model_from_checkpoint
from model.data import load_bundle


@pytest.fixture(autouse=True, scope="session")
def small_cpu_thread_count():
    torch.set_num_threads(2)


@pytest.fixture
def tiny_config(tmp_path):
    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "experiments/synthetic_smoke_v1.yaml")
    cfg["training"]["max_epochs"] = 2
    cfg["data"]["synthetic"]["train_samples"] = 4
    cfg["data"]["synthetic"]["validation_samples"] = 4
    cfg["output"]["checkpoint_dir"] = str(tmp_path / "checkpoints")
    cfg["output"]["prediction_dir"] = str(tmp_path / "predictions")
    return cfg


@pytest.fixture(scope="session")
def trained_smoke(tmp_path_factory):
    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "experiments/synthetic_smoke_v1.yaml")
    directory = tmp_path_factory.mktemp("learning")
    cfg["output"]["checkpoint_dir"] = str(directory / "checkpoints")
    cfg["output"]["prediction_dir"] = str(directory / "predictions")
    result = run_training(deepcopy(cfg))
    ckpt = load_checkpoint(result["best_checkpoint"])
    return cfg, result, ckpt, model_from_checkpoint(ckpt), load_bundle(cfg["data"])
