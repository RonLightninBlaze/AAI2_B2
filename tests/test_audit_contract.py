"""Task 1 contract tests (Task 1 guide, section 6).

    python -m pytest tests/test_audit_contract.py -v

Part 1 (unit tests) needs no data and always runs.
Part 2 checks the real audit output and is skipped until audit_abide.py has been run.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import audit_abide as A

ROOT = Path(__file__).resolve().parents[1]
RULES = yaml.safe_load(open(ROOT / "configs" / "shift_rules_v1.yaml"))
CFG = yaml.safe_load(open(ROOT / "configs" / "data_source_v1.yaml"))
AUDIT = ROOT / "data" / "processed" / "audit_table_v1.csv"


# ----------------------------------------------------------------- part 1: unit tests
def test_label_mapping_is_explicit():
    s = pd.Series([1, 2, 3, None])
    out = A.map_diagnosis(s, CFG["labels"]["dx_to_project"])
    assert out.iloc[0] == 1  # ABIDE autism -> ASD = 1
    assert out.iloc[1] == 0  # ABIDE control -> TD = 0
    assert pd.isna(out.iloc[2]) and pd.isna(out.iloc[3])  # unknown codes are never guessed


def test_subject_id_normalization():
    assert A.normalize_id(50002) == "50002"
    assert A.normalize_id(50002.0) == "50002"
    assert A.normalize_id(" 50002 ") == "50002"
    assert A.normalize_id(np.nan) is None


def _frame(ages, dx, sites):
    return pd.DataFrame({"age": ages, "diagnosis": dx, "site_id": sites, "eligible_base": True})


def test_first_passing_age_candidate_is_accepted_and_later_ones_not_tried():
    rng = np.random.default_rng(0)
    n = 600
    e = _frame(rng.uniform(7, 25, n), rng.integers(0, 2, n), rng.choice(list("ABCD"), n))
    age_df, site_rank, sel = A.decide_shift(e, RULES)
    assert sel["type"] == "age" and sel["name"] == "A1"
    assert list(age_df["candidate"]) == ["A1"]
    assert site_rank is None


def test_site_only_mode_selects_configured_nyu_even_when_age_candidate_passes(tmp_path):
    site_rules = yaml.safe_load((ROOT / "configs" / "shift_rules_site_nyu_v1.yaml").read_text())
    rows = []
    for label in (0, 1):
        rows.extend({"age": 8.0, "diagnosis": label, "site_id": "NYU", "eligible_base": True}
                    for _ in range(30))
        rows.extend({"age": 15.0, "diagnosis": label, "site_id": "NYU", "eligible_base": True}
                    for _ in range(40))
        rows.extend({"age": 8.0, "diagnosis": label, "site_id": "OTHER", "eligible_base": True}
                    for _ in range(10))
        rows.extend({"age": 15.0, "diagnosis": label, "site_id": "OTHER", "eligible_base": True}
                    for _ in range(60))

    age_df, site_rank, selected = A.decide_shift(pd.DataFrame(rows), site_rules)

    assert age_df.iloc[0]["candidate"] == "A1" and age_df.iloc[0]["passes_gate"]
    assert set(site_rank["site_id"]) == {"NYU", "OTHER"}
    assert selected["type"] == "site" and selected["site_id"] == "NYU"
    split_path = tmp_path / "split_spec_site_nyu_v1.yaml"
    A.write_split_spec(split_path, CFG, site_rules, selected)
    generated = yaml.safe_load(split_path.read_text())
    assert generated["shift"]["site_id"] == "NYU"
    assert generated["shift"]["rule"] == "SITE_ID == 'NYU'"


def test_site_fallback_when_no_age_candidate_passes():
    rng = np.random.default_rng(1)
    n = 600  # nobody younger than 15 -> every age candidate fails
    e = _frame(rng.uniform(15, 40, n), rng.integers(0, 2, n), rng.choice(["S1", "S2", "S3", "S4"], n))
    age_df, site_rank, sel = A.decide_shift(e, RULES)
    assert list(age_df["candidate"]) == ["A1", "A2", "A3"]
    assert not age_df["passes_gate"].any()
    assert sel["type"] == "site" and sel["site_id"] == site_rank.iloc[0]["site_id"]


def test_site_ranking_is_deterministic_with_alphabetical_tiebreak():
    e = _frame([30] * 120, [0] * 30 + [1] * 30 + [0] * 30 + [1] * 30, ["ZED"] * 60 + ["ALPHA"] * 60)
    rank = A.rank_site_candidates(e, RULES["site_shift_fallback"])
    assert list(rank["site_id"]) == ["ALPHA", "ZED"]  # identical counts -> alphabetical


def test_site_needs_both_classes():
    e = _frame([30] * 80, [1] * 80, ["ONLY_ASD"] * 80)
    rank = A.rank_site_candidates(e, RULES["site_shift_fallback"])
    assert len(rank) == 0


# ----------------------------------------------------------------- part 2: real audit output
needs_audit = pytest.mark.skipif(not AUDIT.exists(), reason="run src/audit_abide.py first")


@pytest.fixture(scope="module")
def audit():
    return pd.read_csv(AUDIT, dtype={"subject_id": str, "exclusion_reason": str})


@pytest.fixture(scope="module")
def spec():
    return yaml.safe_load(open(ROOT / "configs" / "split_spec_v1.yaml"))


@needs_audit
def test_every_included_participant_has_unique_id(audit):
    inc = audit[audit["eligible_base"]]
    assert inc["subject_id"].notna().all()
    assert inc["subject_id"].is_unique


@needs_audit
def test_no_duplicate_ids_after_normalization(audit):
    ids = audit["subject_id"].dropna()
    dups = ids[ids.duplicated(keep=False)]
    # duplicates may exist in the source, but every one of them must be excluded
    assert not audit.loc[audit["subject_id"].isin(dups), "eligible_base"].any()


@needs_audit
def test_diagnosis_only_0_1_and_matches_mapping(audit):
    inc = audit[audit["eligible_base"]]
    assert set(inc["diagnosis"].astype(int)) <= {0, 1}
    expected = inc["dx_group_source"].astype(int).map({2: 0, 1: 1})
    assert (expected == inc["diagnosis"].astype(int)).all()


@needs_audit
def test_age_and_site_present_for_included(audit):
    inc = audit[audit["eligible_base"]]
    assert np.isfinite(inc["age"]).all()
    assert inc["site_id"].notna().all()


@needs_audit
def test_every_included_participant_has_roi_file(audit):
    inc = audit[audit["eligible_base"]]
    assert inc["roi_path"].notna().all()
    assert (inc["n_rois"] == CFG["source"]["expected_n_rois"]).all()


@needs_audit
def test_excluded_rows_have_a_reason(audit):
    exc = audit[~audit["eligible_base"]]
    assert exc["exclusion_reason"].fillna("").str.len().gt(0).all()


@needs_audit
def test_shift_contains_both_diagnoses(audit):
    shift = audit[audit["cohort_role"] == "shift_test"]
    assert set(shift["diagnosis"].astype(int)) == {0, 1}


@needs_audit
def test_id_pool_has_both_diagnoses_and_is_large_enough(audit):
    idp = audit[audit["cohort_role"] == "id_pool"]
    counts = idp["diagnosis"].astype(int).value_counts()
    smallest_frac = min(RULES["id_split"]["fractions"].values())
    for cls in (0, 1):
        assert counts.get(cls, 0) * smallest_frac >= 5, "a split would get fewer than 5 of one class"


@needs_audit
def test_shift_and_id_rules_are_mutually_exclusive(audit, spec):
    el = audit[audit["eligible_base"]]
    s = spec["shift"]
    if s["type"] == "age":
        cut = float(s["rule"].split("<")[1])
        lo = float(s["id_rule"].split("<=")[0])
        hi = float(s["id_rule"].split("<=")[2])
        in_shift = el["age"] < cut
        in_id = (el["age"] >= lo) & (el["age"] <= hi)
    else:
        site = s["rule"].split("==")[1].strip().strip("'")
        in_shift = el["site_id"] == site
        in_id = el["site_id"] != site
    assert not (in_shift & in_id).any()
    assert (el.loc[in_shift, "cohort_role"] == "shift_test").all()
    assert (el.loc[in_id, "cohort_role"] == "id_pool").all()


@needs_audit
def test_summary_counts_match_participant_table(audit):
    summ = pd.read_csv(ROOT / "results" / "cohort_summary_v1.csv")
    get = lambda sec, grp: int(summ[(summ["section"] == sec) & (summ["group"] == grp)]["count"].iloc[0])
    inc = audit[audit["eligible_base"]]
    assert get("returned_by_fetch", "all") == len(audit)
    assert get("eligible", "all") == len(inc)
    assert get("eligible", "TD") == int((inc["diagnosis"] == 0).sum())
    assert get("eligible", "ASD") == int((inc["diagnosis"] == 1).sum())


@needs_audit
def test_memo_lists_candidates_in_order_and_selected_is_first_passing(spec):
    cands = pd.read_csv(ROOT / "results" / "shift_candidates_v1.csv")
    order = [c["name"] for c in RULES["age_shift"]["candidates"]]
    assert list(cands["candidate"]) == order[: len(cands)]
    memo = (ROOT / "report" / "shift_feasibility_v1.md").read_text()
    for c in cands["candidate"]:
        assert f"| {c} |" in memo
    if spec["shift"]["type"] == "age":
        passing = cands[cands["passes_gate"]]
        assert len(passing) == 1 and passing["candidate"].iloc[0] == cands["candidate"].iloc[-1]
        assert spec["shift"]["candidate"] == passing["candidate"].iloc[0]
    else:
        assert not cands["passes_gate"].any()
