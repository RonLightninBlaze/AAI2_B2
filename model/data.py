"""Adapter for the frozen participant contract; no preprocessing or resplitting."""

from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .reproducibility import seed_worker

SPLITS = ("train", "validation", "calibration", "id_test", "shift_test")
CLASS_ORDER = ["TD", "ASD"]
METADATA_FIELDS = ("subject_id", "site_id", "age", "diagnosis", "split")


@dataclass
class ConnectivityBundle:
    """X/y/metadata are explicitly aligned, one record per participant."""
    X: np.ndarray
    y: np.ndarray
    metadata: list[dict]
    release: str
    missing_metadata: dict | None = None

    def __post_init__(self):
        n = len(self.metadata)
        if self.X.dtype != np.float32 or self.X.shape != (n, 1, 116, 116):
            raise ValueError("Connectivity must be float32 [N,1,116,116] aligned to metadata")
        if self.y.shape != (n,) or self.y.dtype.kind not in "iu" or not np.isin(self.y, [0, 1]).all():
            raise ValueError("y must be an integer [N] array with 0=TD, 1=ASD")
        if n == 0 or not self.release or not isinstance(self.release, str):
            raise ValueError("A nonempty dataset and explicit data_release are required")
        ids = []
        for i, row in enumerate(self.metadata):
            if set(METADATA_FIELDS) - row.keys():
                raise ValueError(f"Metadata requires {METADATA_FIELDS}")
            sid = row["subject_id"]
            if not isinstance(sid, str) or not sid.strip():
                raise ValueError("subject_id must be a nonempty string; preserve leading zeros")
            ids.append(sid)
            if row["split"] not in SPLITS:
                raise ValueError(f"Invalid split: {row['split']!r}")
            if row["diagnosis"] != CLASS_ORDER[int(self.y[i])]:
                raise ValueError("diagnosis must be TD/ASD and agree with y; raw ABIDE codes need explicit conversion")
            for field in ("site_id", "age"):
                if row[field] is None or str(row[field]).strip() == "":
                    note = (self.missing_metadata or {}).get(field, "")
                    if not isinstance(note, str) or not note.strip():
                        raise ValueError(f"Missing {field}: document it in data.missing_metadata; no imputation")
                    row[field] = ""
            if row["age"] != "":
                try:
                    age = float(row["age"])
                except (TypeError, ValueError) as exc:
                    raise ValueError("age must be numeric or explicitly documented as missing") from exc
                if not np.isfinite(age) or age < 0:
                    raise ValueError("age must be finite and nonnegative")
        if len(set(ids)) != n:
            raise ValueError("Duplicate subject_id: every participant must occur exactly once")
        # Structural QC only; no fitted statistics or data transformations.
        if not np.isfinite(self.X).all():
            raise ValueError("Non-finite connectivity")
        if not np.allclose(self.X, self.X.swapaxes(-1, -2), atol=1e-6, rtol=0):
            raise ValueError("Connectivity must be symmetric")
        if not np.allclose(np.diagonal(self.X, axis1=-2, axis2=-1), 0, atol=1e-6, rtol=0):
            raise ValueError("Connectivity diagonal must be zero")

    def indices(self, splits):
        if not splits or len(set(splits)) != len(splits) or not set(splits).issubset(SPLITS):
            raise ValueError(f"Choose distinct canonical splits from {SPLITS}")
        for split in splits:
            if not any(r["split"] == split for r in self.metadata):
                raise ValueError(f"Requested split {split!r} is empty")
        return [i for i, row in enumerate(self.metadata) if row["split"] in splits]

    def fingerprint(self):
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.X).tobytes())
        h.update(np.asarray(self.y, dtype=np.int64).tobytes())
        h.update(json.dumps({"metadata": self.metadata, "release": self.release,
                             "missing_metadata": self.missing_metadata or {}},
                            sort_keys=True, separators=(",", ":")).encode())
        return h.hexdigest()


class ConnectivityDataset(Dataset):
    def __init__(self, bundle: ConnectivityBundle, splits):
        self.bundle = bundle
        self.indices = bundle.indices(splits)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        row = self.bundle.metadata[i]
        return {"x": torch.from_numpy(self.bundle.X[i]),
                "y": torch.tensor(int(self.bundle.y[i]), dtype=torch.long),
                "subject_id": row["subject_id"], "split": row["split"],
                "site_id": str(row["site_id"]), "age": str(row["age"])}


def make_loader(bundle, splits, batch_size, *, shuffle=False, generator=None,
                num_workers=0, pin_memory=False):
    if shuffle and list(splits) != ["train"]:
        raise ValueError("Only the training loader may shuffle")
    if generator is None:
        generator = torch.Generator().manual_seed(0)
    return DataLoader(ConnectivityDataset(bundle, splits), batch_size=batch_size,
                      shuffle=shuffle, num_workers=num_workers, generator=generator,
                      worker_init_fn=seed_worker, drop_last=False, pin_memory=pin_memory)


def make_synthetic_bundle(seed=2026, train_samples=64, validation_samples=32,
                          signal=1.5, noise_std=0.15, release="synthetic_connectivity_v1"):
    """A systems fixture, NOT valid ABIDE data or a simulated clinical cohort.

    Equal classes per split. Fixed off-diagonal block and its transpose carry
    +signal for ASD, -signal for TD. Split assignment never uses model results.
    """
    if any(not isinstance(n, int) or n < 2 or n % 2 for n in (train_samples, validation_samples)):
        raise ValueError("Synthetic split sizes must be positive even integers >=2")
    if not np.isfinite([signal, noise_std]).all() or signal <= 0 or noise_std < 0:
        raise ValueError("Synthetic signal must be positive and noise_std nonnegative")
    rng = np.random.default_rng(seed)
    matrices, labels, metadata = [], [], []
    for split, n in (("train", train_samples), ("validation", validation_samples)):
        y = np.tile(np.array([0, 1], dtype=np.int64), n // 2)
        raw = rng.normal(0, noise_std, (n, 116, 116)).astype(np.float32)
        x = (raw + raw.swapaxes(1, 2)) / np.float32(2)
        offset = ((2 * y - 1) * signal).astype(np.float32)[:, None, None]
        x[:, 8:40, 64:96] += offset
        x[:, 64:96, 8:40] += offset
        x[:, np.arange(116), np.arange(116)] = 0
        order = rng.permutation(n)
        matrices.append(x[order, None])
        labels.append(y[order])
        for i in order:
            metadata.append({"subject_id": f"SYN_{split}_{i:04d}",
                             "site_id": "SYN_SITE", "age": "20.0",
                             "diagnosis": CLASS_ORDER[int(y[i])], "split": split})
    return ConnectivityBundle(np.concatenate(matrices), np.concatenate(labels), metadata, release)

def load_npz_bundle(npz_path, manifest_path, release, missing_metadata=None):
    """Storage adapter v1: NPZ X/y/subject_id + manifest CSV, joined by ID.

    IDs must be strings, never numeric/object-pickled arrays. Manifest row order
    is authoritative for output; NPZ rows can be in any order. No new splits.
    """
    with np.load(npz_path, allow_pickle=False) as arrays:
        if not {"X", "y", "subject_id"}.issubset(arrays.files):
            raise ValueError("NPZ must contain X, y, subject_id")
        X, y, ids = arrays["X"], arrays["y"], arrays["subject_id"]
    if ids.ndim != 1 or ids.dtype.kind not in "US":
        raise ValueError("NPZ subject_id must be a 1D Unicode or byte-string array")
    ids = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in ids.tolist()]
    if len(set(ids)) != len(ids) or any(not sid.strip() for sid in ids):
        raise ValueError("Duplicate or empty NPZ subject_id")
    if X.shape[0] != len(ids) or y.shape != (len(ids),):
        raise ValueError("NPZ arrays have different participant counts")
    with Path(manifest_path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(METADATA_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest requires {METADATA_FIELDS}")
        rows = [{field: row[field] for field in METADATA_FIELDS} for row in reader]
    manifest_ids = [r["subject_id"] for r in rows]
    if len(set(manifest_ids)) != len(manifest_ids) or set(manifest_ids) != set(ids):
        raise ValueError("Manifest IDs must be unique and exactly match NPZ IDs")
    
    lookup = {sid: i for i, sid in enumerate(ids)}
    order = [lookup[sid] for sid in manifest_ids]
    X, y = X[order], y[order]
    ids = manifest_ids

    # Silent-region exclusion: drop subjects with NaNs or zero-variance rows/columns
    keep_indices = []
    dropped_ids = []
    for i in range(len(X)):
        mat = X[i, 0] if X.ndim == 4 else X[i]
        if not np.isfinite(mat).all() or np.any(np.ptp(mat, axis=1) == 0) or np.any(np.ptp(mat, axis=0) == 0):
            dropped_ids.append(ids[i])
            continue
        keep_indices.append(i)

    if dropped_ids:
        print(f"Silent-region exclusion: dropped {len(dropped_ids)} subjects: {dropped_ids}")

    X = X[keep_indices]
    y = y[keep_indices]
    rows = [rows[i] for i in keep_indices]

    return ConnectivityBundle(X, y, rows, release, missing_metadata)
#def load_npz_bundle(npz_path, manifest_path, release, missing_metadata=None):
    """Storage adapter v1: NPZ X/y/subject_id + manifest CSV, joined by ID.

    IDs must be strings, never numeric/object-pickled arrays. Manifest row order
    is authoritative for output; NPZ rows can be in any order. No new splits.
    """
    with np.load(npz_path, allow_pickle=False) as arrays:
        if not {"X", "y", "subject_id"}.issubset(arrays.files):
            raise ValueError("NPZ must contain X, y, subject_id")
        X, y, ids = arrays["X"], arrays["y"], arrays["subject_id"]
    if ids.ndim != 1 or ids.dtype.kind not in "US":
        raise ValueError("NPZ subject_id must be a 1D Unicode or byte-string array")
    ids = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in ids.tolist()]
    if len(set(ids)) != len(ids) or any(not sid.strip() for sid in ids):
        raise ValueError("Duplicate or empty NPZ subject_id")
    if X.shape[0] != len(ids) or y.shape != (len(ids),):
        raise ValueError("NPZ arrays have different participant counts")
    with Path(manifest_path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(METADATA_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest requires {METADATA_FIELDS}")
        rows = [{field: row[field] for field in METADATA_FIELDS} for row in reader]
    manifest_ids = [r["subject_id"] for r in rows]
    if len(set(manifest_ids)) != len(manifest_ids) or set(manifest_ids) != set(ids):
        raise ValueError("Manifest IDs must be unique and exactly match NPZ IDs")
    lookup = {sid: i for i, sid in enumerate(ids)}
    order = [lookup[sid] for sid in manifest_ids]
    return ConnectivityBundle(X[order], y[order], rows, release, missing_metadata)


def load_bundle(data_config):
    if data_config["source"] == "synthetic":
        return make_synthetic_bundle(**data_config["synthetic"], release=data_config["release"])
    if data_config["source"] == "npz":
        return load_npz_bundle(data_config["npz_path"], data_config["manifest_path"],
                               data_config["release"], data_config.get("missing_metadata"))
    raise ValueError("data.source must be synthetic or npz")


def save_bundle(bundle, directory):
    """Optional synthetic adapter demonstration; never overwrites a release."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory / "connectivity.npz", X=bundle.X, y=bundle.y,
                        subject_id=np.array([r["subject_id"] for r in bundle.metadata]))
    with (directory / "split_manifest_v1.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        writer.writerows(bundle.metadata)
