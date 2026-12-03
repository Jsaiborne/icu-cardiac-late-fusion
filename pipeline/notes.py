"""
notes.py — aggregates clinical note text to one row per admission and
merges it onto the running checkpoint from labs.py.

IMPORTANT ASYMMETRY, read before using this as a feature: MIMIC-IV-Note
only ships discharge and radiology notes -- nursing, physician, ECG, and
echo notes simply don't exist in the public MIMIC-IV release. Discharge
summaries are excluded outright (see config.RAW_FILES's comment and
NOTE_EXCLUDED_CATEGORIES) because they're written at/after the outcome is
known, describing the whole encounter including how it ended. That leaves
radiology as the *only* genuinely available in-window note category for
mimic4. MIMIC-III's fuller NOTEEVENTS can additionally surface nursing,
physician, ECG, and echo notes within the same window.

Rather than building per-category features that would be structurally
hollow for one source, this module pools all qualifying (non-discharge,
in-window) notes into one generic notes_text / note_count regardless of
category -- so the *feature* means the same thing across sources, even
though what typically populates it differs by source. This is a real,
honest limitation of combining these two databases for a text modality,
not an oversight. Disclose it in the paper's limitations section.

Produces, per admission:
  note_count   count of qualifying (non-discharge, in-window) notes
  notes_text   chronologically-joined text of those notes, de-identification
               placeholders stripped -- raw text, NOT vectorized (same
               reasoning as diagnoses.py/procedures.py: TF-IDF fitting is
               a fit-on-train-fold operation that belongs in split.py)

Run directly (after labs.py has produced its checkpoint):
    python notes.py
"""

import re

import duckdb
import pandas as pd

import config
from checks import assert_unique, assert_no_banned_columns
from cohort import load_normalized, SOURCES, _normalized_table_name
from windowing import icu_window_join_and_filter

INPUT_CHECKPOINT = "05_cohort_with_labs.parquet"
OUTPUT_CHECKPOINT = "06_cohort_with_notes.parquet"

# mimic3's note source is NOTEEVENTS (many categories, one file). mimic4's
# is the separate MIMIC-IV-Note project's radiology.csv.gz (one category,
# already -- see config.RAW_FILES's comment on why discharge.csv.gz is
# never even listed there).
NOTE_TABLE_KEY = {"mimic3": "noteevents", "mimic4": "radiology"}


def _print_category_breakdown(con, source):
    """
    mimic3 only: show how many notes fall into each CATEGORY, and confirm
    'Discharge summary' is actually present and being excluded rather than
    assumed to be -- the same "print what you're about to trust" spirit as
    vitals.py/labs.py's itemid checks, applied here to a category filter.
    """
    if source != "mimic3":
        return
    table = _normalized_table_name(source, NOTE_TABLE_KEY[source])
    rows = con.execute(f"""
        SELECT category, COUNT(*) AS n
        FROM {table}
        GROUP BY category
        ORDER BY n DESC
    """).fetchall()
    print(f"\n--- note category breakdown: {source} (before window filtering) ---")
    for category, n in rows:
        excluded = "  <-- excluded" if category in config.NOTE_EXCLUDED_CATEGORIES else ""
        print(f"  {category:20s} {n:>8}{excluded}")


# ---------------------------------------------------------------------------
# Step 1: normalize both sources onto (hadm_id, charttime, text)
# ---------------------------------------------------------------------------
def build_notes_prepared(con, source):
    """
    Normalize both sources onto the same shape so the shared
    icu_window_join_and_filter can be reused unchanged.

    mimic3-specific: CHARTTIME is frequently null (some categories are
    charted against a calendar day rather than a precise time); COALESCE
    onto CHARTDATE as a fallback rather than dropping those rows outright.
    This trades some timing precision for coverage -- reasonable since
    notes.py's window filter is already a coarser instrument than
    vitals.py/labs.py's (text isn't a single timestamped reading), but
    worth knowing about if in-window note coverage looks lower than
    expected on real data.
    """
    load_normalized(con, source, NOTE_TABLE_KEY[source])
    raw_table = _normalized_table_name(source, NOTE_TABLE_KEY[source])

    if source == "mimic3":
        _print_category_breakdown(con, source)
        category_list = ", ".join(f"'{c}'" for c in config.NOTE_EXCLUDED_CATEGORIES)
        where_clause = f"""
            WHERE category NOT IN ({category_list})
              AND (iserror IS NULL OR iserror != 1)
        """
        charttime_expr = "COALESCE(charttime, CAST(chartdate AS TIMESTAMP))"
    else:
        # radiology.csv.gz is already a single category and carries no
        # error/void flag to filter on.
        where_clause = ""
        charttime_expr = "charttime"

    prepared_table = f"{source}_notes_prepared"
    con.execute(f"""
        CREATE OR REPLACE TABLE {prepared_table} AS
        SELECT hadm_id, {charttime_expr} AS charttime, text
        FROM {raw_table}
        {where_clause}
    """)
    return prepared_table


# ---------------------------------------------------------------------------
# Step 2: window filter, then aggregate to one row per admission
# ---------------------------------------------------------------------------
def build_notes_wide(con, source):
    prepared_table = build_notes_prepared(con, source)

    windowed_table = f"{source}_notes_windowed"
    con.execute(f"""
        CREATE OR REPLACE TABLE {windowed_table} AS
        SELECT c.hadm_id, c.charttime, c.text
        FROM {prepared_table} c
        {icu_window_join_and_filter(source)}
    """)

    wide_table = f"{source}_notes_wide"
    con.execute(f"""
        CREATE OR REPLACE TABLE {wide_table} AS
        SELECT hadm_id,
               COUNT(*) AS note_count,
               string_agg(text, chr(10) ORDER BY charttime, text) AS notes_text  -- text breaks charttime ties deterministically
        FROM {windowed_table}
        GROUP BY hadm_id
    """)
    # As in vitals.py/labs.py: admissions with zero qualifying notes simply
    # don't appear here yet -- reintroduced as note_count=0 / notes_text
    # NaN by the LEFT JOIN in build_notes(), since the running checkpoint,
    # not this table, is the source of truth for which admissions exist.
    assert_unique(con, wide_table, "hadm_id")
    return wide_table


def _strip_deid_placeholders(text):
    if pd.isna(text):
        return text
    return re.sub(config.DEID_PLACEHOLDER_PATTERN, " ", text)


# ---------------------------------------------------------------------------
# Orchestration: merge onto the checkpoint, report coverage, checkpoint
# ---------------------------------------------------------------------------
def build_notes(checkpoint=True):
    con = duckdb.connect(str(config.DUCKDB_PATH))

    wide_frames = []
    for source in SOURCES:
        wide_table = build_notes_wide(con, source)
        wide_df = con.execute(f"SELECT * FROM {wide_table}").df()
        wide_df["admission_key"] = source + ":" + wide_df["hadm_id"].astype(str)
        wide_frames.append(wide_df.drop(columns=["hadm_id"]))
    notes_wide = pd.concat(wide_frames, ignore_index=True)

    notes_wide["notes_text"] = notes_wide["notes_text"].map(_strip_deid_placeholders)

    base = pd.read_parquet(config.CHECKPOINT_DIR / INPUT_CHECKPOINT)
    before = len(base)
    merged = base.merge(notes_wide, on="admission_key", how="left", validate="one_to_one")
    assert len(merged) == before, "notes merge changed the checkpoint's row count -- stop and investigate"
    assert merged["admission_key"].is_unique, "admission_key not unique after notes merge"

    # Zero in-window notes is a legitimate, expected outcome (especially
    # for mimic4, where the only available category is radiology) -- fill
    # the count to 0, leave notes_text NaN so "no notes" and "unknown"
    # stay distinguishable, same pattern as procedures.py's zero-procedure
    # admissions.
    merged["note_count"] = merged["note_count"].fillna(0).astype(int)

    assert_no_banned_columns(merged)

    print("\n=== Notes coverage ===")
    coverage = merged.groupby("source_db").agg(
        admissions=("admission_key", "count"),
        with_notes=("note_count", lambda s: (s > 0).sum()),
        mean_note_count=("note_count", "mean"),
    )
    print(coverage.to_string())

    if checkpoint:
        out_path = config.CHECKPOINT_DIR / OUTPUT_CHECKPOINT
        merged.to_parquet(out_path, index=False)
        print(f"\nWrote {len(merged)} rows to {out_path}")

    con.close()
    return merged


if __name__ == "__main__":
    df = build_notes()
    print("\n=== Sample ===")
    print(df[["admission_key", "note_count", "notes_text"]].to_string(index=False))
