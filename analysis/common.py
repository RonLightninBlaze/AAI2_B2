"""Shared final-analysis path and file utilities."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from analysis.contracts import ROOT


def sha256_file(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_")
    return cleaned[:80] or "run"


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, na_rep="NA")


def run_id(seed: int, checkpoint: str) -> str:
    return f"seed{int(seed):02d}_{safe_name(checkpoint)}"


def finite(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return np.nan
    return result if np.isfinite(result) else np.nan
