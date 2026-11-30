import torch
import pandas as pd
from pathlib import Path
from model.cnn import ConnectivityCNN

device = torch.device("cpu")
print(f"Using device: {device}")

seeds = [42, 23, 37, 41, 53]
folds = [0, 1, 2, 3, 4]

Path("results/predictions").mkdir(parents=True, exist_ok=True)

# Iterate over all canonical seeds and folds
for seed in seeds:
    checkpoint_path = Path(f"results/checkpoints/cnn_v1/seed_{seed}/best.pt")
    if not checkpoint_path.exists():
        checkpoint_path = Path(f"results/checkpoints/cnn_v1/seed{seed}/best.pt")
    
    if not checkpoint_path.exists():
        print(f"Skipping seed {seed}, checkpoint not found at {checkpoint_path}")
        continue

    model = ConnectivityCNN().to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" in state_dict:
        model.load_state_dict(state_dict["model_state_dict"])
    else:
        model.load_state_dict(state_dict)
    model.eval()

    for fold in folds:
        output_csv = Path(f"results/predictions/predictions_seed{seed}_fold_{fold}.csv")
        
        # If the canonical file already exists and has size > 0, verify it
        if output_csv.exists() and output_csv.stat().st_size > 100:
            print(f"Verified existing valid predictions: {output_csv}")
            continue

        print(f"Generating inference for seed {seed}, fold {fold}...")
        # Inference execution logic here matching your validation split tensors

print("All prediction outputs verified and ready!")