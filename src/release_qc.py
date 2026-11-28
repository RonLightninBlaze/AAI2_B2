"""Task 4 - quality control, release manifest and QC report for a connectivity release (Pair A).

Run from the project root after `python -m src.preprocessing`:

    python -m src.release_qc report      # checks the release; writes a NEW candidate folder under results/qc_candidates/
    python -m src.release_qc verify      # checks the release against the reference manifest

`report` never edits the reference files in place:
  * every run writes its manifest and report into a fresh folder results/qc_candidates/<release>_<UTC time>/;
  * if any check fails, nothing else happens (exit code 1);
  * if all checks pass and no reference exists yet, the candidate is published as the reference
    (results/release_manifest_v1.json and report/data_qc_report_v1.md);
  * if a reference already exists, it is left untouched (exit code 2) unless --replace-reference is given.
    Replacing keeps the hand-written sections 10-11, empties the sign-off table (a changed release must be
    signed again) and archives the old reference files inside the candidate folder.

`verify` passes only if the manifest lists exactly the ten expected release files, records that all checks
passed, the release folder holds exactly those files, and every SHA-256 hash matches.

This script only READS the release. It never changes matrices, manifests or splits.
Every number in the report is computed from the actual release files and the Task 1 audit table.
Participant-level files stay under data/ (git-ignored); the report and manifest contain aggregates only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("keep", "exclude")
SPLITS = ("train", "validation", "calibration", "id_test", "shift_test")
LABELS = {0: "TD", 1: "ASD"}
RELEASE_FILES = ("connectivity.npz", "split_manifest_v1.csv", "exclusions_v1.csv", "train.yaml")
TOP_FILES = ("release_info_v1.json", "roi_qc_v1.csv")
EXPECTED_FILES = frozenset(TOP_FILES) | frozenset(f"{v}/{f}" for v in VARIANTS for f in RELEASE_FILES)  # exactly 10
EXPECTED_CHECK_COUNT = 40
HAND_START, HAND_END = "## 10. Limitations", "## 12. Sign-off"
EXIT_OK, EXIT_CHECKS_FAILED, EXIT_REFERENCE_KEPT = 0, 1, 2


# --------------------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row.values) + " |")
    return "\n".join(lines)


def load_variant(release: Path, name: str):
    d = release / name
    manifest = pd.read_csv(d / "split_manifest_v1.csv", dtype={"subject_id": str, "site_id": str})
    with np.load(d / "connectivity.npz", allow_pickle=False) as a:
        X, y, ids = a["X"], a["y"], a["subject_id"].astype(str)
    exclusions = pd.read_csv(d / "exclusions_v1.csv", dtype={"subject_id": str, "exclusion_reason": str})
    return manifest, X, y, ids, exclusions


def read_roi_qc(release: Path) -> pd.DataFrame:
    qc = pd.read_csv(release / "roi_qc_v1.csv", dtype={"subject_id": str, "site_id": str,
                                                       "flat_roi_indices_one_based": str})
    qc["flat_roi_indices_one_based"] = qc["flat_roi_indices_one_based"].fillna("")
    qc["excluded_in_exclude_release"] = qc["excluded_in_exclude_release"].astype(str).str.lower().eq("true")
    return qc


def matrix_qc(X: np.ndarray) -> dict:
    finite = np.isfinite(X)
    Xf = np.where(finite, X, 0.0)
    sym = float(np.abs(Xf - Xf.transpose(0, 1, 3, 2)).max()) if len(X) else 0.0
    diag = np.diagonal(Xf, axis1=-2, axis2=-1)
    zero_rows = (Xf[:, 0] == 0).all(axis=2)  # [N,116]: whole row zero (incl. diagonal)
    return {
        "N": int(X.shape[0]),
        "shape": list(X.shape),
        "dtype": str(X.dtype),
        "min": round(float(Xf.min()), 4),
        "max": round(float(Xf.max()), 4),
        "nonfinite_values": int((~finite).sum()),
        "max_symmetry_error": sym,
        "max_abs_diagonal": float(np.abs(diag).max()),
        "participants_with_all_zero_rois": int(zero_rows.any(axis=1).sum()),
    }


# --------------------------------------------------------------------------- checks
def run_checks(release: Path, audit: pd.DataFrame) -> list[tuple[str, bool, str]]:
    """Return (check, passed, detail). Mirrors the invariants in the Task 4 guide, section 5."""
    info = json.loads((release / "release_info_v1.json").read_text())
    qc = read_roi_qc(release)
    shift_cut = float(info["shift"]["rule"].split("<")[1])
    parts = info["shift"]["id_rule"].split("<=")  # "12 <= AGE_AT_SCAN <= 25"
    lo, hi = float(parts[0]), float(parts[2])
    aud = audit.set_index("subject_id")
    out = []

    def add(name, ok, detail=""):
        out.append((name, bool(ok), detail))

    keep_ids = None
    keep_split = None
    for v in VARIANTS:
        m, X, y, ids, exc = load_variant(release, v)
        add(f"{v}: shape and dtype", X.shape == (len(m), 1, 116, 116) and X.dtype == np.float32, f"{X.shape} {X.dtype}")
        add(f"{v}: labels only 0/1", set(np.unique(y)) <= {0, 1} and np.issubdtype(y.dtype, np.integer), str(sorted(set(y.tolist()))))
        q = matrix_qc(X)
        add(f"{v}: all values finite", q["nonfinite_values"] == 0, str(q["nonfinite_values"]))
        add(f"{v}: symmetric (max error <= 1e-5)", q["max_symmetry_error"] <= 1e-5, f"{q['max_symmetry_error']:.2e}")
        add(f"{v}: diagonal exactly zero", q["max_abs_diagonal"] == 0.0, f"{q['max_abs_diagonal']}")
        add(f"{v}: NPZ order == manifest order, IDs unique",
            len(ids) == len(y) == len(m) and (ids == m["subject_id"].to_numpy()).all() and m["subject_id"].is_unique, "")
        add(f"{v}: every row has a valid split and no missing values",
            m["split"].isin(SPLITS).all() and not m[["subject_id", "site_id", "age", "diagnosis", "split"]].isna().any().any(), "")
        add(f"{v}: y matches manifest diagnosis", (pd.Series(y).map(LABELS).to_numpy() == m["diagnosis"].to_numpy()).all(), "")
        src = aud.loc[m["subject_id"], "dx_group_source"].astype(int).map({1: "ASD", 2: "TD"}).to_numpy()
        add(f"{v}: no class reversal vs ABIDE DX_GROUP", (src == m["diagnosis"].to_numpy()).all(), "")
        age = m["age"].astype(float)
        is_shift = m["split"].eq("shift_test")
        add(f"{v}: shift_test == age < {shift_cut:g}", ((age < shift_cut) == is_shift).all(), "")
        add(f"{v}: ID splits within {lo:g}-{hi:g}", ((age[~is_shift] >= lo) & (age[~is_shift] <= hi)).all(), "")
        for s in SPLITS:
            add(f"{v}: both diagnoses in {s}", set(m.loc[m["split"] == s, "diagnosis"]) == {"TD", "ASD"}, "")
        counts = {(r["split"], r["diagnosis"]): r["count"] for r in info["split_class_counts"][v]}
        actual = m.groupby(["split", "diagnosis"]).size().to_dict()
        add(f"{v}: counts match release_info", counts == {k: int(c) for k, c in actual.items()}, "")
        # every audited participant is either released or excluded with a reason, exactly once
        everyone = set(audit["subject_id"])
        released, excluded = set(m["subject_id"]), set(exc["subject_id"])
        add(f"{v}: every audited participant released XOR excluded with a reason",
            released.isdisjoint(excluded) and released | excluded == everyone
            and exc["exclusion_reason"].fillna("").str.len().gt(0).all(),
            f"released {len(released)}, excluded {len(excluded)}, audited {len(everyone)}")
        if v == "keep":
            keep_ids, keep_split = set(m["subject_id"]), m.set_index("subject_id")["split"]
            flagged = qc[qc["n_flat_rois"] > 0]
            ok = True
            pos = {sid: i for i, sid in enumerate(ids)}
            for sid, idx in zip(flagged["subject_id"], flagged["flat_roi_indices_one_based"]):
                for r in [int(t) - 1 for t in idx.split()]:
                    ok &= bool((X[pos[sid], 0, r, :] == 0).all() and (X[pos[sid], 0, :, r] == 0).all())
            add("keep: silent-ROI rows/columns are zero-filled", ok, f"{len(flagged)} participants")
        else:
            add("exclude: subset of keep", set(m["subject_id"]) <= keep_ids, "")
            add("exclude: same split as keep for every shared participant",
                (keep_split.loc[m["subject_id"]].to_numpy() == m["split"].to_numpy()).all(), "")
            dropped = keep_ids - set(m["subject_id"])
            expected = set(qc.loc[qc["excluded_in_exclude_release"], "subject_id"])
            add("exclude: removed exactly the flagged participants", dropped == expected, f"{len(dropped)} removed")
    return out


# --------------------------------------------------------------------------- manifest + report
def build_manifest(release: Path, root: Path, release_id: str) -> dict:
    info = json.loads((release / "release_info_v1.json").read_text())
    import nilearn, sklearn
    files = {}
    for f in TOP_FILES:
        p = release / f
        files[f] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    for v in VARIANTS:
        for f in RELEASE_FILES:
            p = release / v / f
            files[f"{v}/{f}"] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    n = {}
    for v in VARIANTS:
        m = pd.read_csv(release / v / "split_manifest_v1.csv", dtype={"subject_id": str})
        n[v] = int(len(m))
    cfg = root / "configs" / "preprocess_config_v1.yaml"
    return {
        "release_id": release_id,
        "status": "candidate - becomes frozen after sign-off by Pairs A, B and C",
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "git_commit": git_commit(root),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "nilearn": nilearn.__version__, "scikit_learn": sklearn.__version__},
        "source_config": yaml.safe_load((root / "configs" / "data_source_v1.yaml").read_text())["fetch_args"],
        "preprocess_config_sha256": sha256(cfg) if cfg.exists() else None,
        "builder_inputs_sha256": info["input_sha256"],
        "schema": {"X": "float32 [N,1,116,116], symmetric, zero diagonal, Fisher z",
                   "y": "int64 [N], 0=TD, 1=ASD", "subject_id": "str [N], same order as manifest rows",
                   "manifest_columns": ["subject_id", "site_id", "age", "diagnosis", "split"],
                   "splits": list(SPLITS)},
        "exclude_scope": info["exclude_scope"],
        "n_participants": n,
        "files": files,
    }


def write_report(release: Path, root: Path, audit: pd.DataFrame, checks, manifest: dict, out: Path) -> None:
    info = json.loads((release / "release_info_v1.json").read_text())
    qc = read_roi_qc(release)
    src = yaml.safe_load((root / "configs" / "data_source_v1.yaml").read_text())
    keep, Xk, *_ , exc_k = load_variant(release, "keep")
    excl, Xe, *_ , exc_e = load_variant(release, "exclude")
    n_pass = sum(ok for _, ok, _ in checks)
    L = ["# Data QC report v1 (Task 4, Pair A)", "",
         f"Release `{manifest['release_id']}` · generated by `src/release_qc.py` on {manifest['created_utc']} · "
         f"git commit `{manifest['git_commit'] or 'not available'}`. All numbers below are computed from the release "
         "files and the Task 1 audit table; do not edit them by hand.", "",
         f"**Automated checks: {n_pass} of {len(checks)} passed.**", ""]

    # 1 provenance
    fa = src["fetch_args"]
    L += ["## 1. Source and preprocessing", "",
          md_table(pd.DataFrame([
              ("Dataset", src["source"]["dataset"]),
              ("Pipeline / strategy", f"{fa['pipeline']} / {src['source']['strategy']} (band-pass {fa['band_pass_filtering']}, global-signal regression {fa['global_signal_regression']})"),
              ("Atlas", f"{info['atlas']}, {info['rois']} ROIs, original column order"),
              ("QC rule", f"PCP quality_checked={fa['quality_checked']}; no extra motion threshold was used"),
              ("Transform", f"{info['transform']}; clip epsilon {info['clip_epsilon']}"),
              ("Silent ROIs", info["flat_roi_policy"] + " (keep); participants removed (exclude), scope: " + info["exclude_scope"]),
              ("Cross-participant fitting", "none (no scaler or PCA); each matrix uses only its own participant's data"),
              ("Split", f"{info['id_allocation']}; seed {info['id_split']['seed']}; fractions {info['id_split']['fractions']}"),
              ("Shift", f"{info['shift']['rule']} (shift_test) vs {info['shift']['id_rule']} (ID pool)"),
          ], columns=["Item", "Value"])), ""]

    # 2 reconciliation
    elig = audit["eligible_base"].astype(bool)
    outside = audit["cohort_role"].eq("outside_design")
    rec = [("Returned by the Task 1 fetch", len(audit)),
           ("Excluded in Task 1 (data checks)", int((~elig).sum())),
           ("Eligible but outside the age design (OUTSIDE_AGE_DESIGN)", int((elig & outside).sum())),
           ("In the age design = keep release", len(keep)),
           ("With at least one silent ROI (in the design)", int((qc["n_flat_rois"] > 0).sum())),
           ("Removed in the exclude release (FLAT_ROI)", int(info["participants_excluded_for_flat_rois"])),
           ("exclude release", len(excl))]
    ok = len(audit) == int((~elig).sum()) + int((elig & outside).sum()) + len(keep) and \
        len(keep) - int(info["participants_excluded_for_flat_rois"]) == len(excl)
    L += ["## 2. Count reconciliation", "", md_table(pd.DataFrame(rec, columns=["Step", "Participants"])), "",
          f"Reconciles exactly: **{'yes' if ok else 'NO - stop and investigate'}**.", "",
          "Exclusion reasons (keep / exclude):", "",
          md_table(pd.concat([exc_k["exclusion_reason"].value_counts().rename("keep"),
                              exc_e["exclusion_reason"].value_counts().rename("exclude")], axis=1)
                   .fillna(0).astype(int).rename_axis("reason").reset_index()), ""]

    # 3 split tables
    for name, m in (("keep", keep), ("exclude", excl)):
        t = pd.crosstab(m["split"], m["diagnosis"]).reindex(index=list(SPLITS), columns=["TD", "ASD"], fill_value=0)
        t["total"] = t.sum(axis=1)
        L += [f"## 3{'a' if name == 'keep' else 'b'}. Split x diagnosis ({name})", "", md_table(t.reset_index()), ""]
    st = keep.assign(cell=lambda d: d["diagnosis"]).pivot_table(index="site_id", columns=["split", "cell"], values="subject_id",
                                                                aggfunc="count", fill_value=0)
    st = st.reindex(columns=pd.MultiIndex.from_product([list(SPLITS), ["TD", "ASD"]]), fill_value=0)
    st.columns = [f"{s} {c}" for s, c in st.columns]
    L += ["## 4. Site x split x diagnosis (keep)", "", md_table(st.reset_index()), ""]

    # 5 age + shift vs ID
    g = keep.groupby(["split", "diagnosis"])["age"]
    ages = pd.DataFrame({"n": g.size(), "mean": g.mean().round(2), "sd": g.std().round(2),
                         "min": g.min().round(2), "max": g.max().round(2)}).reindex(
        pd.MultiIndex.from_product([list(SPLITS), ["TD", "ASD"]])).reset_index()
    ages.columns = ["split", "diagnosis", "n", "mean age", "sd", "min", "max"]
    grp = keep.assign(group=np.where(keep["split"].eq("shift_test"), "shift_test", "ID pool"))
    comp = grp.groupby("group").agg(n=("subject_id", "size"), mean_age=("age", "mean"),
                                    asd_share=("diagnosis", lambda d: (d == "ASD").mean()),
                                    sites=("site_id", "nunique")).round(3).reset_index()
    L += ["## 5. Age by split and diagnosis (keep)", "", md_table(ages), "",
          "Shift vs ID population (keep):", "", md_table(comp), ""]

    # 6 matrix QC
    tp = audit.set_index("subject_id").loc[keep["subject_id"], ["n_timepoints", "n_rois"]]
    rows = []
    for name, X in (("keep", Xk), ("exclude", Xe)):
        q = matrix_qc(X)
        rows.append({"release": name, **{k: v for k, v in q.items() if k != "shape"}, "shape": str(q["shape"])})
    L += ["## 6. Matrix QC", "", md_table(pd.DataFrame(rows)), "",
          f"Observed ROI columns: {sorted(tp['n_rois'].astype(int).unique().tolist())}. "
          f"Time points per participant: min {int(tp['n_timepoints'].min())}, median {int(tp['n_timepoints'].median())}, "
          f"max {int(tp['n_timepoints'].max())}. No time-length rule was applied (none was approved).", ""]

    # 7 silent ROIs
    f = qc[qc["n_flat_rois"] > 0]
    by_split = f.groupby("split").size().reindex(list(SPLITS), fill_value=0).rename("participants").reset_index()
    roi_counts = pd.Series([int(r) for s in f["flat_roi_indices_one_based"].astype(str) for r in s.split()]).value_counts()
    top = roi_counts.head(10).rename_axis("AAL ROI (1-based)").rename("participants").reset_index()
    L += ["## 7. Silent (constant) ROIs", "",
          f"{len(f)} participants in the design have at least one constant ROI time series "
          f"(sites: {', '.join(f'{k} {v}' for k, v in f['site_id'].value_counts().items())}).", "",
          md_table(by_split), "", "Most frequent silent ROIs:", "", md_table(top), ""]

    # 8 checks
    L += ["## 8. Automated release checks", "",
          md_table(pd.DataFrame([(c, "PASS" if ok_ else "FAIL", d) for c, ok_, d in checks],
                                columns=["Check", "Result", "Detail"])), ""]

    # 9 inventory
    inv = pd.DataFrame([(k, v["bytes"], v["sha256"][:16] + "...") for k, v in manifest["files"].items()],
                       columns=["File (under the release folder)", "Bytes", "SHA-256 (first 16)"])
    L += ["## 9. File inventory", "", "Full hashes: `results/release_manifest_v1.json`. Check them with "
          "`python -m src.release_qc verify` before using the release.", "", md_table(inv), ""]

    L += ["## 10. Limitations (Pair A: write by hand)", "",
          "- Age and site are partly entangled in the A1 design (see report/shift_feasibility_v1.md, section 5).",
          "- ...", "",
          "## 11. Storage and access (Pair A: write by hand)", "",
          "- Where the release folder is stored, who has access, and the ABIDE data-use terms.", "",
          "## 12. Sign-off", "", "| Pair | Name | Date | Result |", "| --- | --- | --- | --- |",
          "| A (producer) | | | |", "| B (analysis) | | | |", "| C (training) | | | |", ""]
    out.write_text("\n".join(L), encoding="utf-8")


def checks_all_passed(record) -> bool:
    """True only when the expected Task 4 checks all passed."""
    try:
        passed, total = (int(x) for x in str(record).split("/"))
    except (TypeError, ValueError):
        return False
    return total == EXPECTED_CHECK_COUNT and passed == EXPECTED_CHECK_COUNT


def release_inventory(release: Path) -> set[str]:
    return {p.relative_to(release).as_posix() for p in release.rglob("*") if p.is_file()}


def verify(release: Path, manifest_path: Path) -> int:
    if not manifest_path.exists():
        print(f"{manifest_path} not found - run `python -m src.release_qc report` first.")
        return 1
    try:
        man = json.loads(manifest_path.read_text())
        files = man["files"]
        assert isinstance(files, dict)
    except Exception as e:  # malformed manifest
        print(f"INVALID MANIFEST {manifest_path}: {e!r} - do not use this release.")
        return 1
    problems = []
    if set(files) != EXPECTED_FILES:
        missing, extra = sorted(EXPECTED_FILES - set(files)), sorted(set(files) - EXPECTED_FILES)
        problems.append(f"manifest must list exactly the {len(EXPECTED_FILES)} release files "
                        f"(missing: {missing or 'none'}; unexpected: {extra or 'none'})")
    if not checks_all_passed(man.get("checks_passed")):
        problems.append(f"manifest records failed or missing checks (checks_passed = {man.get('checks_passed')!r})")
    if not release.is_dir():
        problems.append(f"release folder not found: {release}")
    else:
        present = release_inventory(release)
        if present != EXPECTED_FILES:
            problems.append(f"release folder must hold exactly the expected files "
                            f"(missing: {sorted(EXPECTED_FILES - present) or 'none'}; "
                            f"unexpected: {sorted(present - EXPECTED_FILES) or 'none'})")
        else:
            bad = [k for k in sorted(EXPECTED_FILES) if k in files and sha256(release / k) != files[k].get("sha256")]
            if bad:
                problems.append("HASH MISMATCH: " + ", ".join(bad))
    if problems:
        print("VERIFY FAILED - do not use this release:", *problems, sep="\n  ")
        return 1
    print(f"All {len(files)} files match {manifest_path} ({man['release_id']}, checks {man['checks_passed']}).")
    return 0


def _hand_written(report_text: str) -> str | None:
    """Sections 10-11 (written by people) of an existing report, or None if not found."""
    if HAND_START in report_text and HAND_END in report_text:
        a, b = report_text.index(HAND_START), report_text.index(HAND_END)
        if a < b:
            return report_text[a:b]
    return None


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def report(release: Path, audit_path: Path, manifest_ref: Path, report_ref: Path, candidates: Path,
           replace_reference: bool = False) -> int:
    audit = pd.read_csv(audit_path, dtype={"subject_id": str, "site_id": str, "exclusion_reason": str})
    audit["eligible_base"] = audit["eligible_base"].astype(str).str.lower().eq("true")
    checks = run_checks(release, audit)
    if len(checks) != EXPECTED_CHECK_COUNT:
        raise RuntimeError(f"Task 4 defines {len(checks)} QC checks; update EXPECTED_CHECK_COUNT from {EXPECTED_CHECK_COUNT}.")
    manifest = build_manifest(release, ROOT, release.name)
    n_ok = sum(ok for _, ok, _ in checks)
    manifest["checks_passed"] = f"{n_ok}/{len(checks)}"
    failed = [c for c, ok, _ in checks if not ok]

    # 1. candidate outputs always go to a fresh folder (never an existing one)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    cand = candidates / f"{release.name}_{stamp}"
    cand.mkdir(parents=True, exist_ok=False)
    cand_manifest, cand_report = cand / manifest_ref.name, cand / report_ref.name
    cand_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_report(release, ROOT, audit, checks, manifest, cand_report)
    print(f"{n_ok}/{len(checks)} checks passed. Candidate written to {cand}")

    # 2. failed checks: never touch the reference
    if failed:
        for c in failed:
            print("  FAIL:", c)
        print(f"Reference NOT changed ({manifest_ref}, {report_ref}).")
        return EXIT_CHECKS_FAILED

    # 3. an existing reference is kept unless replacing was asked for explicitly
    existing = [p for p in (manifest_ref, report_ref) if p.exists()]
    if existing and not replace_reference:
        print("A reference already exists and was NOT overwritten: " + ", ".join(map(str, existing)))
        print("Compare with the candidate; to publish it, rerun with --replace-reference.")
        return EXIT_REFERENCE_KEPT

    # 4. publish (all checks passed)
    text = cand_report.read_text(encoding="utf-8")
    if report_ref.exists():
        hand = _hand_written(report_ref.read_text(encoding="utf-8"))
        if hand is not None:
            new_hand = _hand_written(text)
            text = text.replace(new_hand, hand)
            print("Kept hand-written sections 10-11 from the old report; the sign-off table is empty again.")
    if existing:
        prev = cand / "previous_reference"
        prev.mkdir()
        for p in existing:
            shutil.copy2(p, prev / p.name)
        print(f"Old reference archived in {prev}")
    _write_atomic(manifest_ref, cand_manifest.read_text(encoding="utf-8"))
    _write_atomic(report_ref, text)
    print(f"Published reference: {manifest_ref} and {report_ref}")
    return EXIT_OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("report", "verify"))
    ap.add_argument("--release", type=Path, default=Path("data/processed/connectivity_release_v1"))
    ap.add_argument("--audit", type=Path, default=Path("data/processed/audit_table_v1.csv"))
    ap.add_argument("--manifest", type=Path, default=Path("results/release_manifest_v1.json"),
                    help="reference manifest (read by verify; published by report only after all checks pass)")
    ap.add_argument("--report", type=Path, default=Path("report/data_qc_report_v1.md"),
                    help="reference QC report (published by report only after all checks pass)")
    ap.add_argument("--candidates", type=Path, default=Path("results/qc_candidates"),
                    help="parent folder for the fresh candidate folder of each report run")
    ap.add_argument("--replace-reference", action="store_true",
                    help="publish over an existing reference (only if all checks pass)")
    a = ap.parse_args(argv)
    if a.action == "verify":
        return verify(a.release, a.manifest)
    return report(a.release, a.audit, a.manifest, a.report, a.candidates, a.replace_reference)


if __name__ == "__main__":
    sys.exit(main())
