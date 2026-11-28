"""Task 1 - ABIDE I metadata audit and predeclared shift decision (Pair A).

Run from the project root:
    python -m src.audit_abide

What it does (metadata only, no model, no connectivity matrices):
  1. Fetches ABIDE I PCP (C-PAC, filt_noglobal, rois_aal, quality_checked) with Nilearn.
  2. Builds one audit row per returned participant, with explicit label remapping
     (ABIDE DX_GROUP 1=autism, 2=control  ->  project 0=TD, 1=ASD) and eligibility checks.
  3. Writes aggregate descriptive tables and an age histogram to results/.
  4. Evaluates the age-shift candidates A1, A2, A3 in order against the predeclared gate;
     if none passes, ranks held-out-site candidates with the predeclared rule.
  5. Writes configs/split_spec_v1.yaml and a draft report/shift_feasibility_v1.md.

Participant-level output goes to data/processed/ only (git-ignored, never published).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REQUIRED_PHENO_COLUMNS = ["SUB_ID", "FILE_ID", "SITE_ID", "DX_GROUP", "AGE_AT_SCAN"]
CLASS_NAMES = {0: "TD", 1: "ASD"}


# --------------------------------------------------------------------------- config
def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_data_dir(cfg: dict, root: Path) -> Path:
    env = os.environ.get("ABIDE_DATA_DIR")
    return Path(env) if env else root / cfg["data_dir_default"]


def strategy_name(fetch_args: dict) -> str:
    s = "" if fetch_args["band_pass_filtering"] else "no"
    s += "filt_"
    s += "" if fetch_args["global_signal_regression"] else "no"
    return s + "global"


# --------------------------------------------------------------------------- fetch
def fetch_abide(cfg: dict, data_dir: Path):
    """Fetch with the exact frozen arguments. Re-uses files already on disk."""
    from nilearn.datasets import fetch_abide_pcp

    args = dict(cfg["fetch_args"])
    if args.get("derivatives") != ["rois_aal"]:
        raise ValueError("derivatives must be ['rois_aal'] - otherwise Nilearn downloads full fMRI volumes")
    data = fetch_abide_pcp(data_dir=str(data_dir), verbose=1, **args)
    phen = pd.DataFrame(data.phenotypic).reset_index(drop=True).copy()
    rois = list(data.rois_aal)
    if len(rois) != len(phen):
        raise RuntimeError(f"phenotypic rows ({len(phen)}) != rois_aal files ({len(rois)})")
    return phen, rois


# --------------------------------------------------------------------------- audit table
def map_diagnosis(dx_series: pd.Series, mapping: dict) -> pd.Series:
    """Explicit remap ABIDE DX_GROUP -> project label. Unknown codes become NaN."""
    m = {int(k): int(v) for k, v in mapping.items()}
    return pd.to_numeric(dx_series, errors="coerce").map(m)


def normalize_id(x) -> str | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    try:
        return str(int(float(x)))
    except (TypeError, ValueError):
        s = str(x).strip()
        return s or None


def build_audit_table(phen: pd.DataFrame, rois: list, cfg: dict, data_dir: Path) -> pd.DataFrame:
    missing_cols = [c for c in REQUIRED_PHENO_COLUMNS if c not in phen.columns]
    if missing_cols:
        raise KeyError(f"phenotypic table is missing columns: {missing_cols}")

    rel_dir = Path("ABIDE_pcp") / cfg["fetch_args"]["pipeline"] / strategy_name(cfg["fetch_args"])
    n_expected = int(cfg["source"]["expected_n_rois"])

    t = pd.DataFrame()
    t["subject_id"] = phen["SUB_ID"].map(normalize_id)
    t["file_id"] = phen["FILE_ID"].astype(str).str.strip()
    t["site_id"] = phen["SITE_ID"].astype(str).str.strip()
    t.loc[t["site_id"].isin(["", "nan", "None"]), "site_id"] = None
    t["age"] = pd.to_numeric(phen["AGE_AT_SCAN"], errors="coerce")
    t["sex_source"] = phen["SEX"] if "SEX" in phen.columns else np.nan
    t["dx_group_source"] = pd.to_numeric(phen["DX_GROUP"], errors="coerce")
    t["diagnosis"] = map_diagnosis(phen["DX_GROUP"], cfg["labels"]["dx_to_project"])
    t["roi_path"] = [str(rel_dir / f"{fid}_rois_aal.1D") for fid in t["file_id"]]

    n_tp, n_roi, n_flat = [], [], []
    for arr in rois:
        a = np.asarray(arr, dtype=float)
        if a.ndim != 2:
            n_tp.append(np.nan); n_roi.append(np.nan); n_flat.append(np.nan)
            continue
        n_tp.append(a.shape[0]); n_roi.append(a.shape[1])
        n_flat.append(int((np.nanstd(a, axis=0) == 0).sum()))
    t["n_timepoints"] = n_tp
    t["n_rois"] = n_roi
    t["n_flat_rois"] = n_flat  # information only: NOT an exclusion rule (Task 4 / group decision)

    file_exists = [(data_dir / p).exists() for p in t["roi_path"]]
    dup = t["subject_id"].duplicated(keep=False) & t["subject_id"].notna()

    reasons = []
    for i in range(len(t)):
        r = []
        if t.at[i, "subject_id"] is None:
            r.append("MISSING_ID")
        elif dup.iat[i]:
            r.append("DUPLICATE_ID")
        if pd.isna(t.at[i, "diagnosis"]):
            r.append("INVALID_DX")
        age = t.at[i, "age"]
        if pd.isna(age) or not np.isfinite(age):
            r.append("MISSING_AGE")
        if t.at[i, "site_id"] is None:
            r.append("MISSING_SITE")
        if not file_exists[i]:
            r.append("MISSING_ROI_FILE")
        elif t.at[i, "n_rois"] != n_expected:
            r.append("BAD_ROI_SHAPE")
        reasons.append(";".join(r))
    t["exclusion_reason"] = reasons
    t["eligible_base"] = t["exclusion_reason"] == ""
    t["diagnosis"] = t["diagnosis"].astype("Int64")
    return t


# --------------------------------------------------------------------------- descriptive audit
def age_band_label(age: float, bands: list) -> str | None:
    for lo, hi in bands:
        if lo <= age < hi:
            return f"{lo:g}-{min(hi, 99):.0f}" if hi < 99 else f">{lo:.0f}"
    return None


def descriptive_tables(t: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    e = t[t["eligible_base"]].copy()
    e["class"] = e["diagnosis"].map(CLASS_NAMES)
    e["age_band"] = e["age"].map(lambda a: age_band_label(a, cfg["audit_age_bands"]))
    out = {}

    rows = [("returned_by_fetch", "all", len(t)), ("eligible", "all", len(e))]
    rows += [("eligible", c, int((e["class"] == c).sum())) for c in ["TD", "ASD"]]
    for reason, n in t.loc[~t["eligible_base"], "exclusion_reason"].value_counts().items():
        rows.append(("excluded", reason, int(n)))
    rows.append(("info_flat_roi", ">=1 flat ROI (not excluded)", int((e["n_flat_rois"] > 0).sum())))
    out["cohort_summary_v1"] = pd.DataFrame(rows, columns=["section", "group", "count"])

    out["site_by_diagnosis_v1"] = (
        pd.crosstab(e["site_id"], e["class"]).reindex(columns=["TD", "ASD"], fill_value=0)
        .assign(total=lambda d: d.sum(axis=1)).reset_index()
    )

    g = e.groupby("class")["age"]
    out["age_by_diagnosis_v1"] = pd.DataFrame({
        "n": g.size(), "mean": g.mean().round(2), "sd": g.std().round(2),
        "median": g.median().round(2), "q25": g.quantile(0.25).round(2),
        "q75": g.quantile(0.75).round(2), "min": g.min().round(2), "max": g.max().round(2),
    }).reindex(["TD", "ASD"]).reset_index()

    out["age_band_by_diagnosis_v1"] = (
        pd.crosstab(e["age_band"], e["class"]).reindex(columns=["TD", "ASD"], fill_value=0).reset_index()
    )
    out["site_age_diagnosis_counts_v1"] = (
        e.groupby(["site_id", "age_band", "class"]).size().rename("count").reset_index()
    )
    s = e.groupby("site_id")
    out["site_summary_v1"] = pd.DataFrame({
        "age_min": s["age"].min().round(2), "age_median": s["age"].median().round(2),
        "age_max": s["age"].max().round(2),
        "TD": s["class"].apply(lambda c: int((c == "TD").sum())),
        "ASD": s["class"].apply(lambda c: int((c == "ASD").sum())),
        "total": s.size(),
    }).reset_index()

    fields = ["subject_id", "site_id", "age", "diagnosis", "roi_path"]
    out["missingness_v1"] = pd.DataFrame({
        "field": fields,
        "missing": [int(t[f].isna().sum()) for f in fields],
        "of_total": len(t),
    })
    return out


def save_age_histogram(t: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = t[t["eligible_base"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(np.floor(e["age"].min()), np.ceil(e["age"].max()) + 1, 1)
    for label, name in CLASS_NAMES.items():
        ax.hist(e.loc[e["diagnosis"] == label, "age"], bins=bins, alpha=0.55, label=name)
    for cut in (12, 25):
        ax.axvline(cut, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Age at scan (years)")
    ax.set_ylabel("Participants")
    ax.set_title("Eligible ABIDE I participants by age and diagnosis")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- shift decision
def evaluate_age_candidate(e: pd.DataFrame, cand: dict, gate: dict, fractions: dict) -> dict:
    shift = e[e["age"] < cand["shift_max_age_exclusive"]]
    idp = e[(e["age"] >= cand["id_min_age"]) & (e["age"] <= cand["id_max_age"])]
    res = {"candidate": cand["name"],
           "shift_rule": f"AGE_AT_SCAN < {cand['shift_max_age_exclusive']}",
           "id_rule": f"{cand['id_min_age']} <= AGE_AT_SCAN <= {cand['id_max_age']}"}
    for lab, name in CLASS_NAMES.items():
        res[f"shift_{name}"] = int((shift["diagnosis"] == lab).sum())
        res[f"id_{name}"] = int((idp["diagnosis"] == lab).sum())
        res[f"shift_sites_{name}"] = int(shift.loc[shift["diagnosis"] == lab, "site_id"].nunique())
    overlap = sorted(set(shift["site_id"]) & set(idp["site_id"]))
    res["shift_sites"] = int(shift["site_id"].nunique())
    res["overlap_sites"] = len(overlap)
    res["overlap_site_ids"] = ",".join(overlap)
    res["shift_frac_from_overlap_sites"] = round(float(shift["site_id"].isin(overlap).mean()), 3) if len(shift) else 0.0
    res["shift_frac_ASD"] = round(float((shift["diagnosis"] == 1).mean()), 3) if len(shift) else np.nan
    res["id_frac_ASD"] = round(float((idp["diagnosis"] == 1).mean()), 3) if len(idp) else np.nan

    checks = {
        "shift_both_classes_min": min(res["shift_TD"], res["shift_ASD"]) >= gate["shift_min_per_class"],
        "id_pool_min_per_class": min(res["id_TD"], res["id_ASD"]) >= gate["id_min_per_class"],
        "shift_sites_per_class": min(res["shift_sites_TD"], res["shift_sites_ASD"]) >= gate["shift_min_sites_per_class"],
        "site_overlap": res["overlap_sites"] >= gate["min_overlapping_sites"],
    }
    res.update({f"check_{k}": v for k, v in checks.items()})
    res["passes_gate"] = all(checks.values())
    res["warn_class_below_30"] = min(res["shift_TD"], res["shift_ASD"]) < gate["shift_warn_below_per_class"]
    for split, frac in fractions.items():
        res[f"approx_{split}_TD"] = int(round(res["id_TD"] * frac))
        res[f"approx_{split}_ASD"] = int(round(res["id_ASD"] * frac))
    return res


def rank_site_candidates(e: pd.DataFrame, rules: dict) -> pd.DataFrame:
    c = pd.crosstab(e["site_id"], e["diagnosis"]).rename(columns=CLASS_NAMES)
    for name in ("TD", "ASD"):
        if name not in c.columns:
            c[name] = 0
    c = c[["TD", "ASD"]].copy()
    c["total"] = c.sum(axis=1)
    c["min_class"] = c[["TD", "ASD"]].min(axis=1)
    c["imbalance"] = ((c["TD"] - c["ASD"]).abs() / c["total"]).round(3)
    c["eligible_candidate"] = c["min_class"] >= rules["min_per_class"]
    c["preferred"] = c["min_class"] >= rules["preferred_min_per_class"]
    c = c.reset_index().rename(columns={"index": "site_id"})
    cand = c[c["eligible_candidate"]].sort_values(
        ["preferred", "total", "min_class", "imbalance", "site_id"],
        ascending=[False, False, False, True, True]).reset_index(drop=True)
    cand["rank"] = np.arange(1, len(cand) + 1)
    return cand


def decide_shift(t: pd.DataFrame, rules: dict):
    e = t[t["eligible_base"]]
    fractions = rules["id_split"]["fractions"]
    selection = rules.get("shift_selection", {})
    mode = selection.get("mode", "age_then_site")
    if mode not in {"age_then_site", "site_only"}:
        raise ValueError(f"Unsupported shift-selection mode: {mode}")
    age_results = []
    selected = None
    for cand in rules["age_shift"]["candidates"]:
        r = evaluate_age_candidate(e, cand, rules["age_shift"]["gate"], fractions)
        age_results.append(r)
        if r["passes_gate"] and mode == "age_then_site":
            selected = {"type": "age", **cand, "result": r}
            break  # first viable candidate is accepted; later ones are not tried
        if r["passes_gate"]:
            break  # keep the first passing diagnostic; site_only does not select it
    site_ranking = None
    if selected is None or mode == "site_only":
        site_ranking = rank_site_candidates(e, rules["site_shift_fallback"])
        if mode == "site_only":
            site_id = selection.get("site_id")
            requested = site_ranking.loc[site_ranking["site_id"] == site_id]
            if requested.empty:
                return pd.DataFrame(age_results), site_ranking, None
            selected = {
                "type": "site",
                "site_id": site_id,
                "selection_rule": f"explicit site holdout in shift-selection config ({site_id})",
                "result": requested.iloc[0].to_dict(),
            }
        elif len(site_ranking):
            top = site_ranking.iloc[0]
            selected = {
                "type": "site", "site_id": top["site_id"],
                "selection_rule": "predeclared fallback ranking in shift_rules_v1.yaml",
                "result": top.to_dict(),
            }
    return pd.DataFrame(age_results), site_ranking, selected


def assign_roles(t: pd.DataFrame, selected: dict | None) -> pd.Series:
    role = pd.Series("excluded", index=t.index)
    el = t["eligible_base"]
    role[el] = "outside_design"
    if selected is None:
        return role
    if selected["type"] == "age":
        role[el & (t["age"] < selected["shift_max_age_exclusive"])] = "shift_test"
        role[el & (t["age"] >= selected["id_min_age"]) & (t["age"] <= selected["id_max_age"])] = "id_pool"
    else:
        role[el & (t["site_id"] == selected["site_id"])] = "shift_test"
        role[el & (t["site_id"] != selected["site_id"])] = "id_pool"
    return role


# --------------------------------------------------------------------------- outputs
def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row.values) + " |")
    return "\n".join(lines)


def write_split_spec(path: Path, cfg: dict, rules: dict, selected: dict) -> None:
    if selected["type"] == "age":
        shift = {"type": "age", "rule": f"AGE_AT_SCAN < {selected['shift_max_age_exclusive']}",
                 "id_rule": f"{selected['id_min_age']} <= AGE_AT_SCAN <= {selected['id_max_age']}",
                 "candidate": selected["name"], "decision_basis": "metadata_only"}
    else:
        sid = selected["site_id"]
        shift = {
            "type": "site",
            "rule": f"SITE_ID == '{sid}'",
            "id_rule": f"SITE_ID != '{sid}'",
            "site_id": sid,
            "selection_rule": selected.get(
                "selection_rule", "predeclared ranking in configs/shift_rules_v1.yaml"
            ),
            "decision_basis": "metadata_only",
        }
    spec = {
        "version": 1,
        "source": {k: cfg["source"][k] for k in ("dataset", "pipeline", "strategy", "derivative", "quality_checked")},
        "labels": {"source_dx_group": {1: "ASD", 2: "TD"}, "project_labels": {0: "TD", 1: "ASD"}},
        "shift": shift,
        "id_split": rules["id_split"],
        "prohibitions": ["no_test_tuning", "no_shift_test_tuning", "no_temperature_fit_outside_calibration"],
    }
    with open(path, "w") as f:
        f.write("# Generated by src/audit_abide.py - review, then record approval in report/decision_log_v1.md\n")
        yaml.safe_dump(spec, f, sort_keys=False)


def write_memo(path: Path, tables: dict, age_df: pd.DataFrame, site_rank, selected, info: dict,
               rules: dict) -> None:
    site_only = rules.get("shift_selection", {}).get("mode") == "site_only"
    L = ["# Shift feasibility memo (v1, draft)", "",
         f"Generated by `src/audit_abide.py` on {info['run_utc']}. "
         "All numbers below come from the script; do not edit them by hand.", "",
         "## 1. Cohort", "", md_table(tables["cohort_summary_v1"]), "",
         "## 2. Age by diagnosis (eligible)", "", md_table(tables["age_by_diagnosis_v1"]), "",
         ("## 3. Age-shift diagnostic (not used to select the site holdout)" if site_only else
          "## 3. Age-shift candidates (checked in this order; first passing one is accepted)"), ""]
    show = ["candidate", "shift_rule", "id_rule", "shift_TD", "shift_ASD", "id_TD", "id_ASD",
            "shift_sites_TD", "shift_sites_ASD", "overlap_sites", "shift_frac_from_overlap_sites",
            "shift_frac_ASD", "id_frac_ASD", "passes_gate", "warn_class_below_30"]
    L += [md_table(age_df[show]), ""]
    checks = [c for c in age_df.columns if c.startswith("check_")]
    L += ["Gate checks per candidate:", "", md_table(age_df[["candidate"] + checks]), ""]
    n = 4
    if site_rank is not None:
        heading = ("## 4. Site-shift candidate ranking" if site_only else
                   "## 4. Site-shift fallback ranking (no age candidate passed)")
        L += [heading, "",
              md_table(site_rank[["rank", "site_id", "TD", "ASD", "total", "min_class", "imbalance", "preferred"]]), ""]
        n = 5
    L += [f"## {n}. Decision", ""]
    if selected is None:
        if site_only:
            site_id = rules.get("shift_selection", {}).get("site_id", "(unspecified)")
            L += [f"**STOP - configured site `{site_id}` is not an eligible held-out-site candidate.**", ""]
        else:
            L += ["**STOP - no age candidate and no site candidate passed. Escalate to the group.**", ""]
    elif selected["type"] == "age":
        r = selected["result"]
        L += [f"**Age shift accepted: candidate {selected['name']}** - shift_test = `{r['shift_rule']}`, "
              f"ID pool = `{r['id_rule']}`.", "",
              f"Overlapping sites: {r['overlap_sites']} ({r['overlap_site_ids']}); "
              f"{r['shift_frac_from_overlap_sites']:.0%} of shifted participants come from overlapping sites.", ""]
        if r["warn_class_below_30"]:
            L += ["Note: one class in shift_test has fewer than 30 participants - discuss in the memo.", ""]
        L += ["Approximate ID split sizes (60/15/10/15, before Task 4 QC):", ""]
        L += [md_table(pd.DataFrame([{"split": s, "TD": r[f"approx_{s}_TD"], "ASD": r[f"approx_{s}_ASD"]}
                                     for s in ("train", "validation", "calibration", "id_test")])), ""]
    else:
        rank = selected["result"].get("rank")
        rank_note = f"(rank {int(rank)} among eligible candidates)" if pd.notna(rank) else ""
        if site_only:
            reason = selected.get("selection_rule", "site-only selection")
            L += [f"**Site shift selected: held-out site `{selected['site_id']}`** {rank_note}. "
                  f"Selection rule: {reason}.", ""]
        else:
            L += [f"**Site shift selected: held-out site `{selected['site_id']}`** {rank_note} under the predeclared fallback ranking.", ""]
    L += [f"## {n + 1}. Known confounds (Pair A: write by hand)", "",
          "- Site: which sites contribute children vs. older participants? (see site_summary_v1.csv)",
          "- Diagnosis proportions differ between ID and shifted groups? (shift_frac_ASD vs id_frac_ASD)",
          "- Anything else noticed in the audit.", "",
          f"## {n + 2}. Rejected alternative and rationale (Pair A: write by hand)", "", "- ...", ""]
    path.write_text("\n".join(L))


def run_info(cfg: dict, n_fetched: int, n_eligible: int) -> dict:
    import nilearn, sklearn
    commit = None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=5).stdout.strip() or None
    except Exception:
        pass
    return {
        "run_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "nilearn": nilearn.__version__, "scikit_learn": sklearn.__version__,
        "fetch_args": cfg["fetch_args"], "data_dir_source": "ABIDE_DATA_DIR" if os.environ.get("ABIDE_DATA_DIR") else "default",
        "n_returned_by_fetch": n_fetched, "n_eligible": n_eligible, "git_commit": commit,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="project root (default: current folder)")
    ap.add_argument("--shift-rules", type=Path, help="optional shift-rules file for a separate split design")
    ap.add_argument("--output-root", type=Path,
                    help="write audit artifacts under this directory instead of the project root")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    output_root = Path(args.output_root).resolve() if args.output_root else root

    cfg = load_yaml(root / "configs" / "data_source_v1.yaml")
    rules = load_yaml(args.shift_rules or root / "configs" / "shift_rules_v1.yaml")
    data_dir = resolve_data_dir(cfg, root)
    for d in ("results", "report", "data/processed", "configs"):
        (output_root / d).mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Fetching ABIDE I PCP into {data_dir} ...")
    phen, rois = fetch_abide(cfg, data_dir)

    print("[2/5] Building the audit table ...")
    t = build_audit_table(phen, rois, cfg, data_dir)

    print("[3/5] Descriptive audit tables ...")
    tables = descriptive_tables(t, cfg)
    for name, df in tables.items():
        df.to_csv(output_root / "results" / f"{name}.csv", index=False)
    save_age_histogram(t, output_root / "results" / "age_histogram_by_diagnosis_v1.png")

    print("[4/5] Evaluating the predeclared shift candidates ...")
    age_df, site_rank, selected = decide_shift(t, rules)
    age_df.to_csv(output_root / "results" / "shift_candidates_v1.csv", index=False)
    if site_rank is not None:
        site_rank.to_csv(output_root / "results" / "site_candidates_v1.csv", index=False)
    t["cohort_role"] = assign_roles(t, selected)
    t.to_csv(output_root / "data" / "processed" / "audit_table_v1.csv", index=False)  # participant-level: git-ignored

    print("[5/5] Writing split spec, memo and run info ...")
    info = run_info(cfg, len(t), int(t["eligible_base"].sum()))
    info["shift_selection_mode"] = rules.get("shift_selection", {}).get("mode", "age_then_site")
    info["selected_shift"] = None if selected is None else (
        selected["name"] if selected["type"] == "age" else f"site:{selected['site_id']}")
    (output_root / "results" / "audit_run_info_v1.json").write_text(json.dumps(info, indent=2, default=str))
    write_memo(output_root / "report" / "shift_feasibility_v1.md", tables, age_df, site_rank, selected, info, rules)
    if selected is not None:
        write_split_spec(output_root / "configs" / "split_spec_v1.yaml", cfg, rules, selected)

    print(f"\nReturned by fetch: {len(t)} | eligible: {int(t['eligible_base'].sum())}")
    print(age_df[["candidate", "shift_TD", "shift_ASD", "id_TD", "id_ASD", "passes_gate"]].to_string(index=False))
    if selected is None:
        print("\nSTOP: no viable shift - escalate to the group (see report/shift_feasibility_v1.md).")
        return 2
    print(f"\nSelected shift: {info['selected_shift']}  ->  see report/shift_feasibility_v1.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
