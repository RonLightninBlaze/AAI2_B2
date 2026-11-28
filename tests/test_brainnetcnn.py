"""BrainNetCNN topology, optimization, checkpoint, and split-isolation checks."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from model.brainnetcnn import BrainNetCNN, EdgeToEdge
from model.checkpoint import load_checkpoint, load_model, save_checkpoint
from model.cnn import ConnectivityCNN, count_parameters
from model.config import load_config, validate_config
from model.data import ConnectivityBundle, load_bundle, make_loader, save_bundle
from model.engine import train_one_epoch
from model.registry import build_model
from model.train import run_export, run_training


@pytest.fixture
def brain_config(tmp_path):
    cfg = load_config(Path(__file__).resolve().parents[1] / "experiments/synthetic_smoke_v1.yaml")
    cfg["experiment_id"] = "brainnetcnn_test"
    cfg["model"]["name"] = "BrainNetCNN_small_v1"
    cfg["training"]["max_epochs"] = 3
    cfg["data"]["synthetic"].update(train_samples=4, validation_samples=4)
    cfg["output"]["checkpoint_dir"] = str(tmp_path / "checkpoints")
    cfg["output"]["prediction_dir"] = str(tmp_path / "predictions")
    cfg["runtime"].update(device="cpu", num_threads=1)
    torch.set_num_threads(1)
    return cfg


def test_edge_to_edge_matches_explicit_weighted_sums():
    torch.manual_seed(17)
    layer = EdgeToEdge(in_channels=2, out_channels=3, n_rois=4).double()
    x = torch.randn(2, 2, 4, 4, dtype=torch.float64)
    expected = torch.zeros(2, 3, 4, 4, dtype=torch.float64)
    for sample in range(2):
        for channel in range(3):
            for row in range(4):
                for column in range(4):
                    row_sum = (x[sample, :, row, :] * layer.row.weight[channel, :, 0, :]).sum()
                    column_sum = (x[sample, :, :, column] * layer.column.weight[channel, :, :, 0]).sum()
                    expected[sample, channel, row, column] = (
                        row_sum + column_sum + layer.row.bias[channel] + layer.column.bias[channel])
    torch.testing.assert_close(layer(x), expected, rtol=1e-12, atol=1e-12)


def test_architecture_shapes_gradients_and_raw_logits():
    torch.set_num_threads(1)
    torch.manual_seed(23)
    model = BrainNetCNN()
    shapes = {}
    handles = [layer.register_forward_hook(lambda module, args, output, name=name:
                                          shapes.__setitem__(name, tuple(output.shape)))
               for name, layer in (("e2e", model.e2e), ("e2n", model.e2n), ("n2g", model.n2g))]
    x = torch.randn(2, 1, 116, 116)
    logits = model(x)
    assert shapes == {"e2e": (2, 8, 116, 116), "e2n": (2, 8, 116, 1), "n2g": (2, 16, 1, 1)}
    assert logits.shape == (2, 2) and torch.isfinite(logits).all()
    assert count_parameters(model) == 24202
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for handle in handles:
        handle.remove()
    model.eval()
    with torch.no_grad():
        before = model(x)
        torch.testing.assert_close(before, model(x), rtol=0, atol=0)
        model.classifier.bias.add_(5.)
        torch.testing.assert_close(model(x), before + 5.)  # logits, without softmax


@pytest.mark.parametrize("shape", [(2, 1, 115, 115), (2, 2, 116, 116), (2, 116, 116)])
def test_fixed_atlas_shape_is_enforced(shape):
    with pytest.raises(ValueError, match="Expected"):
        BrainNetCNN()(torch.zeros(shape))


def test_dtype_and_registry_contract(brain_config):
    with pytest.raises(TypeError, match="float32"):
        BrainNetCNN()(torch.zeros(1, 1, 116, 116, dtype=torch.float64))
    assert isinstance(build_model("ConnectivityCNN_v1", {"dropout": .3}), ConnectivityCNN)
    assert isinstance(build_model("BrainNetCNN_small_v1", {"dropout": .3}), BrainNetCNN)
    assert count_parameters(build_model("ConnectivityCNN_v1", {"dropout": .3})) == 16434
    with pytest.raises(ValueError, match="Unsupported"):
        build_model("BrainNetCNN_unknown", {"dropout": .3})
    brain_config["model"]["channels"] = 16
    with pytest.raises(ValueError, match="unknown"):
        validate_config(brain_config)


def test_learnable_fixture(brain_config):
    brain_config["training"]["max_epochs"] = 8
    brain_config["data"]["synthetic"].update(train_samples=16, validation_samples=8)
    result = run_training(brain_config)
    checkpoint = load_checkpoint(result["best_checkpoint"])
    model, _ = load_model(result["best_checkpoint"])
    bundle = load_bundle(brain_config["data"])
    indices = bundle.indices(["train"])
    with torch.no_grad():
        predictions = model(torch.from_numpy(bundle.X[indices])).argmax(1).numpy()
    assert np.mean(predictions == bundle.y[indices]) > .90
    assert checkpoint["history"][-1]["train_loss"] < .5 * checkpoint["history"][0]["train_loss"]
    assert result["manifest"]["parameter_count"] == 24202
    assert result["manifest"]["model_name"] == "BrainNetCNN_small_v1"
    assert result["manifest"]["model_config_version"] == "brainnetcnn_small_v1"
    assert len(result["manifest"]["initialization_sha256"]) == 64


def test_resume_roundtrip_and_export(brain_config, tmp_path):
    bundle = load_bundle(brain_config["data"])
    save_bundle(bundle, tmp_path / "release")
    brain_config["data"] = {"source": "npz", "release": bundle.release,
                            "npz_path": str(tmp_path / "release/connectivity.npz"),
                            "manifest_path": str(tmp_path / "release/split_manifest_v1.csv")}
    continuous = run_training(brain_config)
    cfg = deepcopy(brain_config)
    cfg["output"]["checkpoint_dir"] = str(tmp_path / "resumed")
    interrupted = run_training(cfg, stop_after_epochs=1)
    resumed = run_training(cfg, resume=interrupted["last_checkpoint"])
    left = load_checkpoint(continuous["last_checkpoint"])
    right = load_checkpoint(resumed["last_checkpoint"])
    assert left["history"] == right["history"]
    assert left["weights_sha256"] == right["weights_sha256"]
    assert left["rng_state"]["torch_cpu"].equal(right["rng_state"]["torch_cpu"])
    assert left["rng_state"]["loader_generator"].equal(right["rng_state"]["loader_generator"])
    for key, state in left["optimizer_state_dict"]["state"].items():
        for name, tensor in state.items():
            torch.testing.assert_close(tensor, right["optimizer_state_dict"]["state"][key][name], rtol=0, atol=0)
    model, checkpoint = load_model(resumed["best_checkpoint"])
    assert checkpoint["class_order"] == ["TD", "ASD"]
    assert checkpoint["checkpoint_id"].startswith("BrainNetCNN_small_v1_")
    path = tmp_path / "roundtrip.pt"
    save_checkpoint(path, checkpoint)
    restored, _ = load_model(path)
    with torch.no_grad():
        x = torch.from_numpy(bundle.X)
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)
    rows = run_export(path, splits=["validation"], output=tmp_path / "predictions.csv")
    indices = bundle.indices(["validation"])
    with torch.no_grad():
        expected_logits = model(torch.from_numpy(bundle.X[indices])).numpy()
    assert {r["subject_id"] for r in rows} == {bundle.metadata[i]["subject_id"] for i in indices}
    np.testing.assert_allclose([[r["logit_td"], r["logit_asd"]] for r in rows], expected_logits, atol=1e-7)
    assert all(r["checkpoint_id"] == checkpoint["checkpoint_id"] for r in rows)
    checkpoint["model_name"] = "ConnectivityCNN_v1"
    save_checkpoint(path, checkpoint)
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(path)


def test_holdouts_cannot_change_fitting_or_checkpoint_selection(brain_config, tmp_path):
    base = load_bundle(brain_config["data"])
    extra = [dict(base.metadata[0], subject_id=f"HELDOUT_{split}", split=split, diagnosis="TD")
             for split in ("calibration", "id_test", "shift_test")]
    bundle = ConnectivityBundle(np.concatenate([base.X, base.X[:3]]), np.concatenate([base.y, [0, 0, 0]]),
                                base.metadata + extra, base.release)
    first = run_training(brain_config, bundle=bundle)
    bundle.X[-3:] *= -7
    bundle.y[-3:] = 1
    for row in bundle.metadata[-3:]:
        row["diagnosis"] = "ASD"
    changed = deepcopy(brain_config)
    changed["output"]["checkpoint_dir"] = str(tmp_path / "changed")
    second = run_training(changed, bundle=bundle)
    a, b = load_checkpoint(first["last_checkpoint"]), load_checkpoint(second["last_checkpoint"])
    assert a["history"] == b["history"]
    assert a["weights_sha256"] == b["weights_sha256"]
    assert a["early_stopping"] == b["early_stopping"]


def test_nonfinite_gradients_fail_before_optimizer_update(brain_config, monkeypatch):
    model = BrainNetCNN()
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters())
    updates = []
    monkeypatch.setattr(optimizer, "step", lambda: updates.append(True))
    handle = model.classifier.weight.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
    loader = make_loader(load_bundle(brain_config["data"]), ["train"], 16)
    with pytest.raises(ValueError, match="Non-finite training gradients"):
        train_one_epoch(model, loader, optimizer, "cpu")
    handle.remove()
    assert not updates
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, before[key], rtol=0, atol=0)
