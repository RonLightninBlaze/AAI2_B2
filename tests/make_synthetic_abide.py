"""Create a FAKE ABIDE PCP folder with the same layout Nilearn uses, for offline practice and tests.

    uv run python -m tests.make_synthetic_abide --out synthetic_abide [--few-children]

Then run the audit against it:
    ABIDE_DATA_DIR=synthetic_abide uv run python -m src.audit_abide

Nilearn finds the files already on disk and does not download anything.
The numbers are invented - never report them as results.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

QC_OK = {"qc_rater_1": "OK", "qc_anat_rater_2": "OK", "qc_func_rater_2": "OK",
         "qc_anat_rater_3": "OK", "qc_func_rater_3": "OK"}


def make(out: Path, few_children: bool = False, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # (site, n, min age, max age) - children concentrated in a few sites, as in real multi-site data
    sites = [("KIDS_A", 70, 7, 15), ("KIDS_B", 60, 8, 14), ("MIX_C", 90, 9, 30), ("MIX_D", 80, 10, 35),
             ("TEEN_E", 90, 12, 20), ("ADULT_F", 80, 18, 40), ("ADULT_G", 70, 18, 50), ("YOUNG_H", 100, 12, 26)]
    if few_children:
        sites = [(s, n, max(lo, 11.5), hi) for s, n, lo, hi in sites]
    rows, sub = [], 50001
    for site, n, lo, hi in sites:
        for _ in range(n):
            rows.append({"SUB_ID": sub, "X": 0, "subject": sub, "SITE_ID": site,
                         "FILE_ID": f"{site}_{sub:07d}", "DX_GROUP": int(rng.integers(1, 3)),
                         "AGE_AT_SCAN": round(float(rng.uniform(lo, hi)), 2), "SEX": int(rng.integers(1, 3)),
                         **QC_OK})
            sub += 1
    df = pd.DataFrame(rows)
    # rows the real fetcher drops: failed QC, no file
    df.loc[df.sample(15, random_state=seed).index, "qc_rater_1"] = "fail"
    df.loc[df.sample(5, random_state=seed + 1).index, "FILE_ID"] = "no_filename"
    # rows our audit must exclude (with an explicit reason)
    kept = df[(df["qc_rater_1"] == "OK") & (df["FILE_ID"] != "no_filename")].index
    df.loc[kept[0], "AGE_AT_SCAN"] = np.nan          # -> MISSING_AGE
    df.loc[kept[1], "DX_GROUP"] = 3                  # -> INVALID_DX
    df.loc[kept[3], "SUB_ID"] = df.loc[kept[2], "SUB_ID"]  # -> DUPLICATE_ID (both rows)
    bad_shape_file = df.loc[kept[4], "FILE_ID"]      # -> BAD_ROI_SHAPE
    flat_file = df.loc[kept[5], "FILE_ID"]           # info only: one flat ROI

    base = out / "ABIDE_pcp"
    roi_dir = base / "cpac" / "filt_noglobal"
    roi_dir.mkdir(parents=True, exist_ok=True)
    # The real CSV starts with an unnamed index column
    df.insert(0, "", range(len(df)))
    df.to_csv(base / "Phenotypic_V1_0b_preprocessed1.csv", index=False)
    for fid in df.loc[(df["qc_rater_1"] == "OK") & (df["FILE_ID"] != "no_filename"), "FILE_ID"]:
        n_roi = 115 if fid == bad_shape_file else 116
        ts = rng.standard_normal((int(rng.integers(120, 200)), n_roi))
        if fid == flat_file:
            ts[:, 7] = 0.0
        header = "#" + "\t".join(f"#{i + 1}" for i in range(n_roi))
        np.savetxt(roi_dir / f"{fid}_rois_aal.1D", ts, fmt="%.5f", delimiter="\t", header=header, comments="")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_abide")
    ap.add_argument("--few-children", action="store_true", help="make the age shift fail, to test the site fallback")
    a = ap.parse_args()
    make(Path(a.out), few_children=a.few_children)
    print(f"Fake ABIDE written to {a.out}/ABIDE_pcp")
