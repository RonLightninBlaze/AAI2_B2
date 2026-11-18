import csv
import numpy as np
import pytest
import torch
from model.data import make_loader, make_synthetic_bundle
from model.cnn import ConnectivityCNN
from model.export import export_predictions, PREDICTION_COLUMNS
from model.train import run_export


def test_export_columns_ids_logit_order_and_counts(trained_smoke,tmp_path):
    cfg,result,ckpt,model,bundle = trained_smoke
    path = tmp_path / "predictions.csv"
    rows = run_export(result["best_checkpoint"],splits=["train","validation"],output=path)
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        assert set(PREDICTION_COLUMNS).issubset(reader.fieldnames)
        csv_rows = list(reader)
    assert len(rows) == len(csv_rows) == len(bundle.y)
    assert {r["subject_id"] for r in rows} == {r["subject_id"] for r in bundle.metadata}
    assert len({(r["subject_id"],r["seed"]) for r in rows}) == len(rows)
    assert {r["checkpoint_id"] for r in rows} == {ckpt["checkpoint_id"]}
    with torch.no_grad():
        raw = model(torch.from_numpy(bundle.X)).numpy()
    np.testing.assert_allclose([[r["logit_td"],r["logit_asd"]] for r in rows],raw,atol=1e-6)
    assert [r["y_true"] for r in rows] == bundle.y.tolist()
    with pytest.raises(FileExistsError):
        run_export(result["best_checkpoint"],splits=["train","validation"],output=path)


def test_export_preserves_shuffled_ids_and_rejects_duplicates(tmp_path):
    bundle = make_synthetic_bundle(train_samples=4,validation_samples=4)
    bundle.metadata[0]["subject_id"] = "00001"
    model = ConnectivityCNN().eval()
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.copy_(torch.tensor([-2.,3.]))
    loader = make_loader(bundle,["train"],16,shuffle=True,generator=torch.Generator().manual_seed(6))
    rows = export_predictions(model,loader,"cpu",tmp_path / "ok.csv",seed=42,checkpoint_id="toy_weights",
                              expected_subject_ids=[r["subject_id"] for r in bundle.metadata if r["split"] == "train"])
    assert "00001" in {r["subject_id"] for r in rows}
    assert all(r["logit_td"] == -2 and r["logit_asd"] == 3 for r in rows)
    batch = next(iter(make_loader(bundle,["train"],16)))
    batch["subject_id"][1] = batch["subject_id"][0]
    with pytest.raises(ValueError,match="Duplicate"):
        export_predictions(model,[batch],"cpu",tmp_path / "bad.csv",seed=42,checkpoint_id="toy_weights")


def test_export_rejects_missing_or_invalid_split(trained_smoke,tmp_path):
    path = trained_smoke[1]["best_checkpoint"]
    with pytest.raises(ValueError,match="canonical"):
        run_export(path,splits=["test"],output=tmp_path / "bad.csv")
    with pytest.raises(ValueError,match="empty"):
        run_export(path,splits=["calibration"],output=tmp_path / "empty.csv")
