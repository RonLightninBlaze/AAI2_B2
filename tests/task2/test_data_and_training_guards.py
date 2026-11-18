from copy import deepcopy
import csv
import numpy as np
import pytest
import torch
from torch import nn
from model.cnn import ConnectivityCNN
from model.config import validate_config
from model.data import make_synthetic_bundle, load_npz_bundle, save_bundle, make_loader, ConnectivityBundle
from model.engine import train_one_epoch, validate
from model.train import EarlyStopping, run_training


def test_npz_adapter_joins_by_subject_not_array_position(tmp_path):
    bundle = make_synthetic_bundle(train_samples=4,validation_samples=4)
    output = tmp_path / "fixture"
    save_bundle(bundle, output)
    ids = np.array([r["subject_id"] for r in bundle.metadata])
    np.savez(output / "connectivity.npz",X=bundle.X[::-1],y=bundle.y[::-1],subject_id=ids[::-1])
    loaded = load_npz_bundle(output / "connectivity.npz", output / "split_manifest_v1.csv",bundle.release)
    assert loaded.metadata == bundle.metadata
    assert loaded.fingerprint() == bundle.fingerprint()
    ids[1] = ids[0]
    np.savez(output / "connectivity.npz",X=bundle.X,y=bundle.y,subject_id=ids)
    with pytest.raises(ValueError,match="Duplicate"):
        load_npz_bundle(output / "connectivity.npz",output / "split_manifest_v1.csv",bundle.release)


@pytest.mark.parametrize("failure",["duplicate","split","diagnosis","finite","symmetric","diagonal","dtype"])
def test_dataset_contract_fails_loudly(failure):
    b = make_synthetic_bundle(train_samples=4,validation_samples=4)
    if failure == "duplicate": b.metadata[1]["subject_id"] = b.metadata[0]["subject_id"]
    if failure == "split": b.metadata[0]["split"] = "test"
    if failure == "diagnosis": b.metadata[0]["diagnosis"] = "ASD" if b.y[0] == 0 else "TD"
    if failure == "finite": b.X[0,0,0,1] = np.nan
    if failure == "symmetric": b.X[0,0,0,1] += 2
    if failure == "diagonal": b.X[0,0,0,0] = 1
    if failure == "dtype": b.X = b.X.astype(np.float64)
    with pytest.raises(ValueError):
        ConnectivityBundle(b.X,b.y,b.metadata,b.release)


def test_missing_metadata_requires_documentation():
    b = make_synthetic_bundle(train_samples=4,validation_samples=4)
    b.metadata[0]["age"] = ""
    with pytest.raises(ValueError,match="document"):
        ConnectivityBundle(b.X,b.y,b.metadata,b.release)
    accepted = ConnectivityBundle(b.X,b.y,b.metadata,b.release,{"age":"Not supplied by upstream fixture"})
    assert accepted.metadata[0]["age"] == ""


def test_training_and_validation_reject_other_split():
    b = make_synthetic_bundle(train_samples=4,validation_samples=4)
    model = ConnectivityCNN()
    optimizer = torch.optim.AdamW(model.parameters())
    with pytest.raises(ValueError,match="Only"):
        train_one_epoch(model,make_loader(b,["validation"],16),optimizer,"cpu")
    with pytest.raises(ValueError,match="Only"):
        validate(model,make_loader(b,["train"],16),"cpu")


def test_validation_loss_is_sample_weighted_for_unequal_batches():
    class FixedModel(nn.Module):
        def forward(self,x):
            return torch.tensor([[2.,-1.]],device=x.device).repeat(len(x),1)
    b = make_synthetic_bundle(train_samples=4,validation_samples=6)
    for i,y in zip(b.indices(["validation"]),[0,0,0,1,1,1]):
        b.y[i],b.metadata[i]["diagnosis"] = y,["TD","ASD"][y]
    loader = make_loader(b,["validation"],4)
    result = validate(FixedModel(),loader,"cpu")
    y = torch.tensor(b.y[b.indices(["validation"])],dtype=torch.long)
    expected = nn.CrossEntropyLoss()(torch.tensor([[2.,-1.]]).repeat(len(y),1),y)
    assert result["loss"] == pytest.approx(expected.item(),rel=1e-6)
    assert result["n_samples"] == 6


def test_early_stopping_min_delta_patience_and_best():
    stopper = EarlyStopping()
    assert stopper.update(1.,1)
    assert not stopper.update(.99995,2)  # improvement smaller than min_delta
    assert stopper.best_epoch == 1
    assert stopper.update(.8,3)
    for epoch in range(4,13):
        assert not stopper.update(.81,epoch)
        assert not stopper.stopped
    assert not stopper.update(.9,13)
    assert stopper.stopped and stopper.best_epoch == 3


def test_class_weights_fit_train_only(tiny_config):
    b = make_synthetic_bundle(train_samples=4,validation_samples=4)
    # Make train 3 TD / 1 ASD; validation is still balanced.
    idx = b.indices(["train"])
    for i,y in zip(idx,[0,0,0,1]):
        b.y[i],b.metadata[i]["diagnosis"] = y,["TD","ASD"][y]
    tiny_config["training"]["class_weights"] = "balanced"
    result = run_training(tiny_config,bundle=b,stop_after_epochs=1)
    assert result["manifest"]["resolved_class_weights"] == pytest.approx([2/3,2.])


def test_early_stopping_orchestrator_exports_historical_best(tiny_config,monkeypatch):
    import model.train as training
    from model.checkpoint import load_checkpoint
    tiny_config["training"]["max_epochs"] = 20
    losses = iter([.6,.4] + [.5]*10)
    def training_step(model,loader,optimizer,device,class_weights):
        # Deliberately distinct weights every epoch so selecting last fails.
        with torch.no_grad():
            model.classifier.bias.add_(.01)
        return {"loss": .7, "accuracy": .5}
    def validation_step(model,loader,device):
        return {"loss":next(losses),"accuracy":.5,"balanced_accuracy":.5}
    monkeypatch.setattr(training,"train_one_epoch",training_step)
    monkeypatch.setattr(training,"validate",validation_step)
    result = training.run_training(tiny_config)
    best,last = load_checkpoint(result["best_checkpoint"]),load_checkpoint(result["last_checkpoint"])
    assert best["epoch"] == 2 and last["epoch"] == 12
    assert result["manifest"]["stop_reason"] == "early_stopping"
    assert best["best_val_loss"] == .4
    assert not torch.equal(best["model_state_dict"]["classifier.bias"],last["model_state_dict"]["classifier.bias"])
    assert last["best_snapshot"]["checkpoint_id"] == best["checkpoint_id"]


def test_holdout_rows_do_not_affect_training_or_selection(tiny_config,tmp_path):
    from model.checkpoint import load_checkpoint
    b = make_synthetic_bundle(train_samples=4,validation_samples=4)
    extra_X = b.X[:3].copy()
    extra_rows = [dict(b.metadata[0],subject_id=f"GUARD_{split}",split=split,diagnosis="TD")
                  for split in ("calibration","id_test","shift_test")]
    combined = ConnectivityBundle(np.concatenate([b.X,extra_X]),np.concatenate([b.y,[0,0,0]]),
                                  b.metadata + extra_rows,b.release)
    left = run_training(tiny_config,bundle=combined)
    # Perturb only held-out matrices, without deriving any performance metric.
    combined.X[-3:] *= 3
    other = deepcopy(tiny_config)
    other["output"]["checkpoint_dir"] = str(tmp_path / "holdout_perturbed")
    right = run_training(other,bundle=combined)
    assert load_checkpoint(left["last_checkpoint"])["history"] == load_checkpoint(right["last_checkpoint"])["history"]


@pytest.mark.parametrize("section,key,value",[
    ("model","dropout",.6), ("training","optimizer","SGD"),
    ("training","monitor","id_test_loss"), ("training","learning_rate",.1),
    ("training","batch_size",8), ("training","early_stopping_patience",5),
    ("training","mystery",True), ("reproducibility","seed",-1),
])
def test_config_envelope_and_unknown_keys(tiny_config,section,key,value):
    tiny_config[section][key] = value
    with pytest.raises(ValueError):
        validate_config(tiny_config)
