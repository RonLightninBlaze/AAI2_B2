"""Task 4 release tests - run on the REAL connectivity release (Pair A).

    python -m pytest tests/test_data_release.py -v

Skipped automatically until data/processed/connectivity_release_v1 exists.
Other release folder:      RELEASE_DIR=/path/to/connectivity_release_v1 python -m pytest ...
Slow rebuild check:        RUN_REBUILD_CHECK=1 python -m pytest tests/test_data_release.py -v
(tests/test_connectivity_release.py tests the same code on tiny invented data; this file tests the real output.)
"""
import filecmp
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import preprocessing as P
from src import release_qc as Q

ROOT = Path(__file__).resolve().parents[1]
RELEASE = Path(os.environ.get("RELEASE_DIR", ROOT / "data" / "processed" / "connectivity_release_v1"))
AUDIT = ROOT / "data" / "processed" / "audit_table_v1.csv"
MANIFEST = ROOT / "results" / "release_manifest_v1.json"
CONFIG = ROOT / "configs" / "preprocess_config_v1.yaml"

pytestmark = pytest.mark.skipif(not (RELEASE / "release_info_v1.json").exists() or not AUDIT.exists(),
                                reason="no real release yet - run python -m src.preprocessing first")


def _audit():
    a = pd.read_csv(AUDIT, dtype={"subject_id": str, "site_id": str, "exclusion_reason": str})
    a["eligible_base"] = a["eligible_base"].astype(str).str.lower().eq("true")
    return a


# Every invariant from release_qc (shape, finite, symmetric, diagonal, alignment, labels, no class reversal,
# shift rule, both classes per split, counts, released-xor-excluded, zero-filled silent ROIs, exclude = keep - flagged)
_CHECKS = Q.run_checks(RELEASE, _audit()) if (RELEASE / "release_info_v1.json").exists() and AUDIT.exists() else []


@pytest.mark.parametrize("name,ok,detail", _CHECKS, ids=[c[0] for c in _CHECKS])
def test_release_invariant(name, ok, detail):
    assert ok, f"{name}: {detail}"


def test_splits_do_not_overlap():
    m = pd.read_csv(RELEASE / "keep" / "split_manifest_v1.csv", dtype={"subject_id": str})
    assert m.groupby("subject_id")["split"].nunique().max() == 1
    assert m["subject_id"].is_unique


def test_id_split_fractions_are_close_to_the_spec():
    spec = yaml.safe_load((ROOT / "configs" / "split_spec_v1.yaml").read_text())["id_split"]["fractions"]
    m = pd.read_csv(RELEASE / "keep" / "split_manifest_v1.csv")
    idm = m[m["split"] != "shift_test"]
    for diag, grp in idm.groupby("diagnosis"):
        for split, frac in spec.items():
            assert abs((grp["split"] == split).sum() - frac * len(grp)) < 1, (diag, split)


def test_config_file_matches_the_code_and_the_release():
    cfg = yaml.safe_load(CONFIG.read_text())
    info = json.loads((RELEASE / "release_info_v1.json").read_text())
    assert cfg["atlas"]["n_rois"] == P.N_ROIS == info["rois"]
    assert float(cfg["connectivity"]["clip_epsilon"]) == P.CLIP_EPSILON == info["clip_epsilon"]
    assert cfg["silent_rois"]["exclude_scope"] == info["exclude_scope"], \
        "preprocess_config_v1.yaml says a different exclude_scope than the release was built with"
    assert {int(k): v for k, v in cfg["labels"].items()} == P.LABELS


def test_release_was_built_from_the_current_inputs():
    info = json.loads((RELEASE / "release_info_v1.json").read_text())["input_sha256"]
    assert Q.sha256(AUDIT) == info["audit"], "audit table changed after the release was built"
    assert Q.sha256(ROOT / "configs" / "split_spec_v1.yaml") == info["split_spec"]
    assert Q.sha256(ROOT / "configs" / "shift_rules_v1.yaml") == info["shift_rules"]


@pytest.mark.skipif(not MANIFEST.exists(), reason="run python -m src.release_qc report first")
def test_files_match_the_release_manifest():
    man = json.loads(MANIFEST.read_text())
    for rel, meta in man["files"].items():
        assert Q.sha256(RELEASE / rel) == meta["sha256"], f"{rel} changed after the manifest was written"


def test_pair_b_loader_accepts_both_variants():
    loader = pytest.importorskip("model.data")
    for v in Q.VARIANTS:
        d = RELEASE / v
        loader.load_npz_bundle(d / "connectivity.npz", d / "split_manifest_v1.csv", release=f"{RELEASE.name}_{v}")


@pytest.mark.skipif(os.environ.get("RUN_REBUILD_CHECK") != "1", reason="set RUN_REBUILD_CHECK=1 (slow)")
def test_rebuild_gives_identical_files(tmp_path):
    info = json.loads((RELEASE / "release_info_v1.json").read_text())
    raw = Path(os.environ.get("ABIDE_DATA_DIR", ROOT / "data" / "raw"))
    out = tmp_path / RELEASE.name
    P.build_releases(AUDIT, raw, ROOT / "configs" / "split_spec_v1.yaml", ROOT / "configs" / "shift_rules_v1.yaml",
                     out, info["exclude_scope"])
    for f in Q.TOP_FILES:
        assert filecmp.cmp(RELEASE / f, out / f, shallow=False), f
    for v in Q.VARIANTS:
        for f in ("split_manifest_v1.csv", "exclusions_v1.csv"):
            assert filecmp.cmp(RELEASE / v / f, out / v / f, shallow=False), f"{v}/{f}"
        with np.load(RELEASE / v / "connectivity.npz") as a, np.load(out / v / "connectivity.npz") as b:
            for k in ("X", "y", "subject_id"):
                assert np.array_equal(a[k], b[k]), f"{v}: {k} differs after rebuild"
