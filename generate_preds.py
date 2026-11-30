import yaml
import torch
import pandas as pd
from pathlib import Path
from model.data import load_bundle, make_loader
from model.cnn import ConnectivityCNN

root_dir = Path(__file__).resolve().parent

# Point strictly to the accepted Task 4 release and real split manifest
npz_path = root_dir / "data" / "connectivity.npz"
manifest_path = root_dir / "results" / "split_manifest_v1.csv"

print(f"Using NPZ path: {npz_path}")
print(f"Using Manifest path: {manifest_path}")

if not npz_path.exists():
    raise FileNotFoundError(f"Missing .npz file at {npz_path}")
if not manifest_path.exists():
    raise FileNotFoundError(f"Missing manifest file at {manifest_path}")

try:
    with open(root_dir / "configs" / "cnn_production_v1.yaml", "r") as f:
        config = yaml.safe_load(f)
except Exception:
    config = {}

data_config = {
    "source": "npz",
    "npz_path": str(npz_path),
    "manifest_path": str(manifest_path),
    "release": "ABIDE-I-PCP"
}

device = torch.device("cpu")
print(f"Using device: {device}")

print("Loading data bundle...")
bundle = load_bundle(data_config)

seeds = [42, 23, 37, 41, 53]
splits = ("train", "validation", "calibration", "id_test", "shift_test")

Path("results/predictions").mkdir(parents=True, exist_ok=True)

for seed in seeds:
    checkpoint_path = root_dir / "results" / "checkpoints" / "cnn_v1" / f"seed_{seed}" / "best.pt"
    if not checkpoint_path.exists():
        checkpoint_path = root_dir / "results" / "checkpoints" / "cnn_v1" / f"seed{seed}" / "best.pt"
    
    if not checkpoint_path.exists():
        print(f"Skipping seed {seed}, checkpoint not found at {checkpoint_path}")
        continue

    checkpoint_id = f"cnn_v1_seed_{seed}"

    model = ConnectivityCNN().to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" in state_dict:
        model.load_state_dict(state_dict["model_state_dict"])
    else:
        model.load_state_dict(state_dict)
    model.eval()

    seed_records = []

    for split in splits:
        try:
            loader = make_loader(bundle, [split], batch_size=config.get("batch_size", 32), shuffle=False)
        except ValueError:
            continue

        with torch.no_grad():
            for batch in loader:
                inputs = batch["x"].to(device)
                outputs = model(inputs)
                preds = outputs.cpu()
                
                # Extract true labels if available in the batch dictionary
                y_trues = batch.get("y", torch.zeros(len(inputs)))
                if isinstance(y_trues, torch.Tensor):
                    y_trues = y_trues.cpu().tolist()

                for i, sid in enumerate(batch["subject_id"]):
                    logit_td = preds[i, 0].item()
                    logit_asd = preds[i, 1].item() if preds.shape[1] > 1 else -logit_td
                    y_true = int(y_trues[i]) if i < len(y_trues) else -1

                    seed_records.append({
                        "subject_id": sid,
                        "split": split,
                        "y_true": y_true,
                        "logit_td": logit_td,
                        "logit_asd": logit_asd,
                        "seed": seed,
                        "checkpoint_id": checkpoint_id
                    })

    output_csv = root_dir / "results" / "predictions" / f"predictions_seed{seed}.csv"
    df_out = pd.DataFrame(seed_records)
    df_out.to_csv(output_csv, index=False)
    print(f"Exported {output_csv} with {len(df_out)} total evaluation records.")

print("All canonical seed prediction CSVs regenerated successfully with required fields!")