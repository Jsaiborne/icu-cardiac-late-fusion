"""
labs.py — extracts admission-level labs (creatinine, BUN, sodium,
potassium, glucose, hemoglobin, WBC, platelet, troponin T, lactate, INR)
for the cardiac cohort and merges them onto the running checkpoint from
procedures.py.

Same design discipline as vitals.py, and for the same reasons:
  * Fixed early window (config.WINDOW_HOURS from icu_intime) via the
    shared windowing.icu_window_join_and_filter -- identical to vitals.py.
  * Implausible values dropped, not clipped -- config.LAB_PLAUSIBLE_RANGES.
  * Itemids verified against D_LABITEMS at runtime -- checks.verify_itemids,
    same mechanism as vitals.py's D_ITEMS check.
  * No imputation here. NaN + a `_available` flag per lab; median-filling
    is a fit-on-train-fold operation that belongs in split.py.

One difference from vitals.py worth knowing: LABEVENTS itemids are
generally consistent between MIMIC-III and MIMIC-IV (the hospital's core
lab system wasn't part of the CareVue/MetaVision ICU-charting split that
fractured the vitals itemids) -- see config.py's comment. Still verified
at runtime regardless; "generally true" isn't "guaranteed for your data."

Also unlike chartevents, LABEVENTS has no per-row error/quality flag in
either database, so there's no equivalent of vitals.py's MIMIC-III ERROR
filter here -- plausibility-range filtering is the only defense against
bad values for labs.

Run directly (after procedures.py has produced its checkpoint):
    python labs.py
"""

import duckdb
import pandas as pd

import config
from checks import assert_unique, assert_no_banned_columns, verify_itemids
from cohort import load_normalized, SOURCES
from windowing import icu_window_join_and_filter

INPUT_CHECKPOINT = "04_cohort_with_procedures.parquet"
OUTPUT_CHECKPOINT = "05_cohort_with_labs.parquet"

LAB_COLS = list(config.LAB_ITEMIDS["mimic4"])

LAB_EXPECTED_KEYWORDS = {
    "creatinine": ["creatinine"],
    "bun": ["urea nitrogen", "bun"],
    "sodium": ["sodium"],
    "potassium": ["potassium"],
    "glucose": ["glucose"],
    "hemoglobin": ["hemoglobin"],
    "wbc": ["white blood cell", "wbc", "leukocyte"],
    "platelet": ["platelet"],
    "troponin_t": ["troponin"],
    "lactate": ["lactate"],
    "inr": ["inr", "international normalized"],
}


# ---------------------------------------------------------------------------
# Step 1: pull in-window, plausible readings, long format
# ---------------------------------------------------------------------------
def build_labs_long(con, source):
    load_normalized(con, source, "labevents")
    lab = f"{source}_labevents"
    itemid_map = config.LAB_ITEMIDS[source]
    ranges = config.LAB_PLAUSIBLE_RANGES

    union_parts = []
    for name in LAB_COLS:
        ids_sql = ", ".join(str(i) for i in itemid_map[name])
        lo, hi = ranges[name]
        union_parts.append(f"""
            SELECT c.hadm_id, '{name}' AS lab, c.valuenum AS value
            FROM {lab} c
            {icu_window_join_and_filter(source)}
              AND c.itemid IN ({ids_sql})
              AND c.valuenum BETWEEN {lo} AND {hi}
        """)

    long_table = f"{source}_labs_long"
    con.execute(f"CREATE OR REPLACE TABLE {long_table} AS " + " UNION ALL ".join(union_parts))
    return long_table


# ---------------------------------------------------------------------------
# Step 2: pivot to one row per admission, mean + coverage count per lab
# ---------------------------------------------------------------------------
def build_labs_wide(con, source):
    long_table = build_labs_long(con, source)
    agg_exprs = ", ".join(
        f"AVG(CASE WHEN lab = '{n}' THEN value END) AS lab_mean_{n}, "
        f"COUNT(CASE WHEN lab = '{n}' THEN value END) AS lab_n_{n}"
        for n in LAB_COLS
    )
    wide_table = f"{source}_labs_wide"
    con.execute(f"""
        CREATE OR REPLACE TABLE {wide_table} AS
        SELECT hadm_id, {agg_exprs}
        FROM {long_table}
        GROUP BY hadm_id
    """)
    # As in vitals.py: admissions with zero matching labs simply don't
    # appear here yet -- reintroduced as NaN + unavailable by the LEFT
    # JOIN onto the running checkpoint in build_labs(), since that
    # checkpoint (not this table) is the source of truth for which
    # admissions exist.
    assert_unique(con, wide_table, "hadm_id")
    return wide_table


# ---------------------------------------------------------------------------
# Orchestration: merge onto the checkpoint, report coverage, checkpoint
# ---------------------------------------------------------------------------
def build_labs(checkpoint=True):
    con = duckdb.connect(str(config.DUCKDB_PATH))

    print("=== itemid verification (check this before trusting anything below) ===")
    itemids_ok = True
    for source in SOURCES:
        load_normalized(con, source, "d_labitems")
        itemids_ok = verify_itemids(
            con, source, config.LAB_ITEMIDS[source], LAB_EXPECTED_KEYWORDS, f"{source}_d_labitems"
        ) and itemids_ok

    wide_frames = []
    for source in SOURCES:
        wide_table = build_labs_wide(con, source)
        wide_df = con.execute(f"SELECT * FROM {wide_table}").df()
        wide_df["admission_key"] = source + ":" + wide_df["hadm_id"].astype(str)
        wide_frames.append(wide_df.drop(columns=["hadm_id"]))
    labs_wide = pd.concat(wide_frames, ignore_index=True)

    base = pd.read_parquet(config.CHECKPOINT_DIR / INPUT_CHECKPOINT)
    before = len(base)
    merged = base.merge(labs_wide, on="admission_key", how="left", validate="one_to_one")
    assert len(merged) == before, "labs merge changed the checkpoint's row count -- stop and investigate"
    assert merged["admission_key"].is_unique, "admission_key not unique after labs merge"

    for n in LAB_COLS:
        merged[f"lab_{n}_available"] = merged[f"lab_n_{n}"].fillna(0).gt(0).astype(int)
        merged = merged.drop(columns=[f"lab_n_{n}"])

    assert_no_banned_columns(merged)

    print("\n=== Labs coverage: fraction of admissions with >=1 real in-window reading ===")
    coverage = merged.groupby("source_db")[[f"lab_{n}_available" for n in LAB_COLS]].mean()
    print(coverage.to_string())
    if not itemids_ok:
        print(
            "\n>>> itemid verification flagged at least one mismatch above -- "
            "re-check config.LAB_ITEMIDS before trusting this coverage table. <<<"
        )

    if checkpoint:
        out_path = config.CHECKPOINT_DIR / OUTPUT_CHECKPOINT
        merged.to_parquet(out_path, index=False)
        print(f"\nWrote {len(merged)} rows to {out_path}")

    con.close()
    return merged


if __name__ == "__main__":
    df = build_labs()
    print("\n=== Summary ===")
    print("rows:", len(df), "| unique admission_key:", df["admission_key"].nunique())
    for n in LAB_COLS:
        print(f"{n:12s} mean={df[f'lab_mean_{n}'].mean():.2f} "
              f"available={df[f'lab_{n}_available'].mean():.1%}")
