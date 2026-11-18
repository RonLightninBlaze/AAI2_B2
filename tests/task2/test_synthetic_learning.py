import numpy as np
import pytest
import torch
from model.data import make_synthetic_bundle, make_loader, load_bundle
from model.engine import predict_logits
from model.train import run_training


def test_fixture_structural_contract_and_seed():
    a = make_synthetic_bundle()
    b = make_synthetic_bundle()
    c = make_synthetic_bundle(seed=2027)
    assert np.array_equal(a.X, b.X)
    assert a.metadata == b.metadata
    assert a.fingerprint() == b.fingerprint() != c.fingerprint()
    assert np.array_equal(a.X, a.X.swapaxes(-1,-2))
    assert np.all(np.diagonal(a.X,axis1=-2,axis2=-1) == 0)
    assert a.X.dtype == np.float32
    train = {r["subject_id"] for r in a.metadata if r["split"] == "train"}
    val = {r["subject_id"] for r in a.metadata if r["split"] == "validation"}
    assert train.isdisjoint(val)
    def order():
        loader = make_loader(a,["train"],32,shuffle=True,generator=torch.Generator().manual_seed(42))
        return [sid for batch in loader for sid in batch["subject_id"]]
    assert order() == order()


def test_learnable_fixture_reaches_target(trained_smoke):
    cfg, result, ckpt, model, bundle = trained_smoke
    rows = predict_logits(model, make_loader(bundle,["train"],32),"cpu")
    accuracy = np.mean([int(r["logit_asd"] > r["logit_td"]) == r["y_true"] for r in rows])
    assert accuracy > .90
    history = ckpt["history"]
    assert history[-1]["train_loss"] < .5 * history[0]["train_loss"]
    assert result["manifest"]["parameter_count"] == 16434
    assert result["manifest"]["environment"]["device"] == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available on this host")
def test_cuda_training_validation_checkpoint_cycle(tiny_config):
    tiny_config["runtime"]["device"] = "cuda"
    result = run_training(tiny_config)
    assert result["manifest"]["environment"]["device"] == "cuda"


def test_cpu_cycle(tiny_config):
    result = run_training(tiny_config)
    assert result["manifest"]["last_epoch"] == 2
    assert result["manifest"]["train_count"] == 4
