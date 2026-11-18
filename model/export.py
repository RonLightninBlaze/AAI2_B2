"""Canonical raw-logit CSV export, independently callable by Tasks 5 and 6."""

from pathlib import Path
import csv
import math
from .data import SPLITS
from .engine import predict_logits

PREDICTION_COLUMNS = ("subject_id", "split", "y_true", "logit_td", "logit_asd", "seed", "checkpoint_id")


def export_predictions(model, loader, device, output_path, *, seed, checkpoint_id,
                       expected_subject_ids=None):
    if not isinstance(seed, int) or isinstance(seed, bool) or not isinstance(checkpoint_id, str) or not checkpoint_id:
        raise ValueError("Export requires an integer seed and nonempty checkpoint_id")
    path = Path(output_path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite predictions: {path}")
    rows = predict_logits(model, loader, device)
    seen = set()
    for row in rows:
        key = row["subject_id"]
        if not key.strip() or key in seen:
            raise ValueError("Duplicate or empty subject_id in export; one row per participant per seed")
        seen.add(key)
        if row["split"] not in SPLITS or row["y_true"] not in (0, 1):
            raise ValueError("Invalid split or class label in predictions")
        if not all(math.isfinite(row[c]) for c in ("logit_td", "logit_asd")):
            raise ValueError("Non-finite logits")
        row.update(seed=seed, checkpoint_id=checkpoint_id)
    if expected_subject_ids is not None:
        expected = list(expected_subject_ids)
        if len(expected) != len(set(expected)) or set(expected) != seen:
            raise ValueError("Prediction participant counts/IDs do not match requested manifest rows")
    columns = list(PREDICTION_COLUMNS) + [c for c in ("site_id", "age") if all(c in r for r in rows)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return rows
