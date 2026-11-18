from copy import deepcopy
import numpy as np
import pytest
import torch
from model.checkpoint import load_checkpoint, load_model, save_checkpoint, REQUIRED_KEYS
from model.train import run_training
from model.data import load_bundle
from model.config import validate_config


def test_roundtrip_eval_predictions(trained_smoke, tmp_path):
    cfg, result, ckpt, original, bundle = trained_smoke
    assert not (REQUIRED_KEYS - ckpt.keys())
    path = tmp_path / "roundtrip.pt"
    save_checkpoint(path, ckpt)
    reloaded, saved = load_model(path)
    x = torch.from_numpy(bundle.X[:4])
    with torch.no_grad():
        torch.testing.assert_close(original(x), reloaded(x), rtol=0, atol=0)
    assert saved["class_order"] == ["TD","ASD"]


def test_resume_equals_uninterrupted_and_restores_best(tiny_config, tmp_path):
    cfg = tiny_config
    cfg["training"]["max_epochs"] = 3
    continuous = run_training(cfg)
    interrupted_cfg = deepcopy(cfg)
    interrupted_cfg["output"]["checkpoint_dir"] = str(tmp_path / "interrupted")
    interrupted = run_training(interrupted_cfg, stop_after_epochs=1)
    assert interrupted["manifest"]["stop_reason"] == "interrupted_after_epoch"
    resumed = run_training(interrupted_cfg, resume=interrupted["last_checkpoint"])
    left, right = load_checkpoint(continuous["last_checkpoint"]), load_checkpoint(resumed["last_checkpoint"])
    assert left["history"] == right["history"]
    assert left["early_stopping"] == right["early_stopping"]
    for name, tensor in left["model_state_dict"].items():
        torch.testing.assert_close(tensor, right["model_state_dict"][name], rtol=0, atol=0)
    assert left["optimizer_state_dict"]["param_groups"] == right["optimizer_state_dict"]["param_groups"]
    for key, state in left["optimizer_state_dict"]["state"].items():
        for name, tensor in state.items():
            torch.testing.assert_close(tensor,right["optimizer_state_dict"]["state"][key][name],rtol=0,atol=0)
    assert torch.equal(left["rng_state"]["torch_cpu"],right["rng_state"]["torch_cpu"])
    assert torch.equal(left["rng_state"]["loader_generator"],right["rng_state"]["loader_generator"])
    # A last checkpoint alone carries the historical best snapshot into a new directory.
    moved_cfg = deepcopy(cfg)
    moved_cfg["output"]["checkpoint_dir"] = str(tmp_path / "moved")
    moved = run_training(moved_cfg, resume=resumed["last_checkpoint"])
    assert load_checkpoint(moved["best_checkpoint"])["checkpoint_id"] == load_checkpoint(continuous["best_checkpoint"])["checkpoint_id"]


def test_resume_rejects_config_or_data_change(tiny_config):
    first = run_training(tiny_config, stop_after_epochs=1)
    changed = deepcopy(tiny_config)
    changed["training"]["learning_rate"] = .002
    with pytest.raises(ValueError,match="Resume config"):
        run_training(changed,resume=first["last_checkpoint"])
    bundle = load_bundle(tiny_config["data"])
    bundle.X[0,0,1,2] += 0.1
    bundle.X[0,0,2,1] += 0.1
    with pytest.raises(ValueError,match="fingerprint"):
        run_training(tiny_config,bundle=bundle,resume=first["last_checkpoint"])


def test_existing_run_is_not_overwritten(tiny_config):
    run_training(tiny_config,stop_after_epochs=1)
    with pytest.raises(FileExistsError):
        run_training(tiny_config)


def test_checkpoint_rejects_class_order_and_weight_corruption(trained_smoke,tmp_path):
    ckpt = deepcopy(trained_smoke[2])
    path = tmp_path / "bad.pt"
    ckpt["class_order"] = ["ASD","TD"]
    save_checkpoint(path,ckpt)
    with pytest.raises(ValueError,match="class order"):
        load_checkpoint(path)
    ckpt["class_order"] = ["TD","ASD"]
    ckpt["model_state_dict"]["classifier.bias"][0] += 1
    save_checkpoint(path,ckpt)
    with pytest.raises(ValueError,match="digest"):
        load_checkpoint(path)
