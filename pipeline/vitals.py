"""
vitals.py — extracts admission-level vitals (heart rate, systolic/diastolic
BP, SpO2, temperature) for the cardiac cohort and merges them onto the
cohort spine built by cohort.py.

Design choices, and why:
  * Fixed early window (config.WINDOW_HOURS from icu_intime), not the whole
    stay -- see config.py's comment. Keeps this an early-risk task instead
    of retrospective classification.
  * Physiologically implausible readings are dropped before aggregating,
    not clipped -- see config.VITAL_PLAUSIBLE_RANGES.
  * Per-source itemids (CareVue vs MetaVision are different numbering
    schemes entirely) -- see config.VITAL_ITEMIDS -- verified against
    D_ITEMS at runtime rather than trusted blindly.
  * Deliberately NO imputation here. Missing values are left as NaN, with
    an explicit `_available` flag alongside each vital. Median-filling
    belongs in the modeling stage (split.py), fit per training fold --
    imputing here, before the train/test split even exists, would leak
    fold information across that boundary.

Run directly (after cohort.py has been run at least once):
    python vitals.py
"""

import duckdb
import pandas as pd

import config
from checks import assert_unique, assert_no_banned_columns, verify_itemids
from cohort import load_normalized, SOURCES
from windowing import icu_window_join_and_filter

VITAL_COLS = [v for v in config.VITAL_ITEMIDS["mimic4"] if v != "temp_c"]

INPUT_CHECKPOINT = "01_cohort_spine.parquet"
OUTPUT_CHECKPOINT = "02_cohort_with_vitals.parquet"

VITAL_EXPECTED_KEYWORDS = {
    "heart_rate": ["heart rate"],
    "sbp": ["systolic", "blood pressure", "bp", "art"],
    "dbp": ["diastolic", "blood pressure", "bp", "art"],
    "spo2": ["spo2", "o2 sat", "oxygen", "sat"],
    "temp_f": ["temp"],
    "temp_c": ["temp"],
}


# ---------------------------------------------------------------------------
# Step 1: pull in-window, plausible readings, long format
# ---------------------------------------------------------------------------
def build_vitals_long(con, source):
    load_normalized(con, source, "chartevents")
    chart = f"{source}_chartevents"
    itemid_map = config.VITAL_ITEMIDS[source]
    ranges = config.VITAL_PLAUSIBLE_RANGES
    error_filter = "AND (c.error IS NULL OR c.error != 1)" if source == "mimic3" else ""

    union_parts = []
    for vital in VITAL_COLS:
        ids_sql = ", ".join(str(i) for i in itemid_map[vital])
        lo, hi = ranges[vital]
        union_parts.append(f"""
            SELECT c.hadm_id, '{vital}' AS vital, c.valuenum AS value
            FROM {chart} c
            {icu_window_join_and_filter(source)}
              AND c.itemid IN ({ids_sql})
              AND c.valuenum BETWEEN {lo} AND {hi}
              {error_filter}
        """)

    # Celsius readings converted to Fahrenheit *before* the plausibility
    # check, so both thermometer types are range-checked in the same units
    # and land in the same vital_mean_temp_f column.
    if "temp_c" in itemid_map:
        ids_sql = ", ".join(str(i) for i in itemid_map["temp_c"])
        lo, hi = ranges["temp_f"]
        union_parts.append(f"""
            SELECT c.hadm_id, 'temp_f' AS vital, (c.valuenum * 9.0/5.0 + 32) AS value
            FROM {chart} c
            {icu_window_join_and_filter(source)}
              AND c.itemid IN ({ids_sql})
              AND (c.valuenum * 9.0/5.0 + 32) BETWEEN {lo} AND {hi}
              {error_filter}
        """)

    long_table = f"{source}_vitals_long"
    con.execute(f"CREATE OR REPLACE TABLE {long_table} AS " + " UNION ALL ".join(union_parts))
    return long_table


# ---------------------------------------------------------------------------
# Step 2: pivot to one row per admission, mean + coverage count per vital
# ---------------------------------------------------------------------------
def build_vitals_wide(con, source):
    long_table = build_vitals_long(con, source)
    agg_exprs = ", ".join(
        f"AVG(CASE WHEN vital = '{v}' THEN value END) AS vital_mean_{v}, "
        f"COUNT(CASE WHEN vital = '{v}' THEN value END) AS vital_n_{v}"
        for v in VITAL_COLS
    )
    wide_table = f"{source}_vitals_wide"
    con.execute(f"""
        CREATE OR REPLACE TABLE {wide_table} AS
        SELECT hadm_id, {agg_exprs}
        FROM {long_table}
        GROUP BY hadm_id
    """)
    # One row per admission that had >=1 matching reading. Admissions with
    # zero readings for every vital simply won't appear here yet -- they're
    # reintroduced (as NaN + unavailable) by the LEFT JOIN onto the full
    # spine in build_vitals(), which is the correct place for that to
    # happen since the spine, not this table, is the source of truth for
    # "which admissions exist."
    assert_unique(con, wide_table, "hadm_id")
    return wide_table


# ---------------------------------------------------------------------------
# Orchestration: merge onto the spine, report coverage, checkpoint
# ---------------------------------------------------------------------------
def build_vitals(checkpoint=True):
    con = duckdb.connect(str(config.DUCKDB_PATH))

    print("=== itemid verification (check this before trusting anything below) ===")
    itemids_ok = True
    for source in SOURCES:
        load_normalized(con, source, "d_items")
        itemids_ok = verify_itemids(
            con, source, config.VITAL_ITEMIDS[source], VITAL_EXPECTED_KEYWORDS, f"{source}_d_items"
        ) and itemids_ok

    wide_frames = []
    for source in SOURCES:
        wide_table = build_vitals_wide(con, source)
        wide_df = con.execute(f"SELECT * FROM {wide_table}").df()
        wide_df["admission_key"] = source + ":" + wide_df["hadm_id"].astype(str)
        wide_frames.append(wide_df.drop(columns=["hadm_id"]))
    vitals_wide = pd.concat(wide_frames, ignore_index=True)

    spine_path = config.CHECKPOINT_DIR / INPUT_CHECKPOINT
    spine = pd.read_parquet(spine_path)

    before = len(spine)
    merged = spine.merge(vitals_wide, on="admission_key", how="left", validate="one_to_one")
    assert len(merged) == before, "vitals merge changed the spine's row count -- stop and investigate"
    assert merged["admission_key"].is_unique, "admission_key not unique after vitals merge"

    for v in VITAL_COLS:
        merged[f"vital_{v}_available"] = merged[f"vital_n_{v}"].fillna(0).gt(0).astype(int)
        merged = merged.drop(columns=[f"vital_n_{v}"])

    assert_no_banned_columns(merged)

    print("\n=== Vitals coverage: fraction of admissions with >=1 real in-window reading ===")
    coverage = merged.groupby("source_db")[[f"vital_{v}_available" for v in VITAL_COLS]].mean()
    print(coverage.to_string())
    if not itemids_ok:
        print(
            "\n>>> itemid verification flagged at least one mismatch above -- "
            "re-check config.VITAL_ITEMIDS before trusting this coverage table. <<<"
        )

    if checkpoint:
        out_path = config.CHECKPOINT_DIR / OUTPUT_CHECKPOINT
        merged.to_parquet(out_path, index=False)
        print(f"\nWrote {len(merged)} rows to {out_path}")

    con.close()
    return merged


if __name__ == "__main__":
    df = build_vitals()
    print("\n=== Summary ===")
    print("rows:", len(df), "| unique admission_key:", df["admission_key"].nunique())
    for v in VITAL_COLS:
        print(f"{v:12s} mean={df[f'vital_mean_{v}'].mean():.1f} "
              f"available={df[f'vital_{v}_available'].mean():.1%}")
