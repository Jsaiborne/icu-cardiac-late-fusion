"""
cohort.py — builds the admission-level cohort spine.

Output contract: exactly one row per admission (per hadm_id), for the
cardiac cohort, across both sources, with the correct label attached and
zero leakage columns. Every later stage (vitals.py, labs.py, diagnoses.py,
notes.py) merges *onto* this spine and must preserve that contract —
enforced here with assert_unique() after every join, not just at the end.

Run directly to build and checkpoint the spine:
    python cohort.py
"""

from pathlib import Path

import duckdb
import pandas as pd

import config
from checks import assert_unique, FlowLog
from icd_utils import icd_range_where_clause

SOURCES = ("mimic3", "mimic4")
OUTPUT_CHECKPOINT = "01_cohort_spine.parquet"


# ---------------------------------------------------------------------------
# Stage 1: load raw files into normalized (renamed) DuckDB tables
# ---------------------------------------------------------------------------
def _normalized_table_name(source, table_key):
    return f"{source}_{table_key}"


def load_normalized(con, source, table_key):
    """
    Read a raw CSV(.gz) for `source` and register it as a DuckDB table
    with columns renamed to the common internal schema from
    config.COLUMN_MAP. Columns not listed in the map are dropped — this
    is deliberate: it's the first line of defense against a leakage
    column (DEATHTIME, DOD, ...) silently riding along past this stage.
    """
    raw_path = config.DATA_ROOT / config.RAW_FILES[source][table_key]
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Expected {source}/{table_key} at {raw_path}. "
            f"Check config.DATA_ROOT / config.RAW_FILES."
        )

    # Columns that must always be treated as text, regardless of what
    # DuckDB's CSV type-sniffer guesses. This matters most for icd_code:
    # MIMIC-III's fixture (and some real ICD9 codes) can look purely
    # numeric, and read_csv_auto will happily infer BIGINT -- silently
    # dropping any leading zero and breaking substr()-based range checks.
    force_varchar = {"icd_code"}

    rename_map = config.COLUMN_MAP[source][table_key]
    select_parts = []
    for raw, internal in rename_map.items():
        if internal in force_varchar:
            select_parts.append(f'CAST("{raw}" AS VARCHAR) AS {internal}')
        else:
            select_parts.append(f'"{raw}" AS {internal}')
    select_clause = ", ".join(select_parts)

    out_table = _normalized_table_name(source, table_key)
    con.execute(f"""
        CREATE OR REPLACE TABLE {out_table} AS
        SELECT {select_clause}
        FROM read_csv_auto('{raw_path.as_posix()}', ignore_errors=True)
    """)
    return out_table


# ---------------------------------------------------------------------------
# Stage 2: cardiac cohort membership (ICD-9 390-459 / ICD-10 I00-I99)
# ---------------------------------------------------------------------------
def build_cardiac_hadm_ids(con, source):
    """
    Distinct hadm_ids with >=1 diagnosis code in the circulatory-system
    range, split explicitly by icd_version so a prefix rule for one coding
    system is never accidentally applied to the other.

    Note this is intentionally NOT deduplicated to "one diagnosis per
    admission" here, and it never gets merged directly onto the spine —
    it's only ever used as a membership filter (WHERE hadm_id IN ...).
    That distinction is exactly what the original pipeline got wrong: it
    merged the un-aggregated diagnosis table itself onto the admission
    table, fanning every admission out once per matching diagnosis code.
    Diagnosis *features* (e.g. concatenated ICD descriptions) belong in
    diagnoses.py, aggregated with groupby(hadm_id) before they ever touch
    the spine.
    """
    diag = _normalized_table_name(source, "diagnoses_icd")
    where_clause = icd_range_where_clause(
        source, config.CARDIAC_ICD9_PREFIXES, config.CARDIAC_ICD10_PREFIX
    )

    out_table = f"{source}_cardiac_hadm_ids"
    con.execute(f"""
        CREATE OR REPLACE TABLE {out_table} AS
        SELECT DISTINCT hadm_id
        FROM {diag}
        WHERE {where_clause}
    """)
    return out_table


# ---------------------------------------------------------------------------
# Stage 3: one ICU stay per admission (only used if RESTRICT_TO_ICU)
# ---------------------------------------------------------------------------
def build_first_icustay(con, source):
    """
    Collapse icustays to one row per hadm_id (earliest ICU stay by
    intime), so the later join back onto the spine can never fan rows
    out. Admissions with zero ICU stays simply won't appear here — and
    since the spine join is INNER when RESTRICT_TO_ICU is True, those
    admissions are correctly excluded from the cohort rather than kept
    with silently-imputed vitals.

    Also computes `effective_window_end` here, joining against
    admissions for hospital_expire_flag/deathtime: for an admission that
    dies within the nominal [icu_intime, icu_intime + WINDOW_HOURS)
    window, the window is truncated at deathtime instead of running the
    full WINDOW_HOURS. Without this, vitals/labs/notes charted *after*
    death (terminal-decline values, post-mortem documentation) still
    count as "in window" for any patient who happens to die quickly —
    found empirically via a diagnostic showing nursing notes in-window
    for deceased admissions frequently referenced outcome-adjacent
    language, which no amount of word-level stopwording can fully close
    since the leak is in *which notes get included*, not which words
    appear in them. deathtime itself is never selected into the spine or
    any feature column — see config.py's comment on where DEATHTIME is
    mapped, and config.BANNED_COLUMNS.
    """
    icu = _normalized_table_name(source, "icustays")
    admissions = _normalized_table_name(source, "admissions")
    out_table = f"{source}_first_icustay"
    con.execute(f"""
        CREATE OR REPLACE TABLE {out_table} AS
        SELECT
            i.subject_id, i.hadm_id, i.stay_id, i.icu_intime, i.icu_outtime,
            CASE
                WHEN a.hospital_expire_flag = 1 AND a.deathtime IS NOT NULL
                THEN LEAST(i.icu_intime + INTERVAL '{config.WINDOW_HOURS}' HOUR, a.deathtime)
                ELSE i.icu_intime + INTERVAL '{config.WINDOW_HOURS}' HOUR
            END AS effective_window_end
        FROM (
            SELECT *,
                   ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY icu_intime ASC) AS rn
            FROM {icu}
        ) i
        JOIN {admissions} a ON i.hadm_id = a.hadm_id
        WHERE i.rn = 1
    """)
    assert_unique(con, out_table, "hadm_id")
    return out_table


# ---------------------------------------------------------------------------
# Stage 4: age at admission (source-specific — see the two very different
# de-identification schemes handled below)
# ---------------------------------------------------------------------------
def _age_expression(source):
    """
    MIMIC-III: PATIENTS.DOB is present but shifted; patients whose true
    age at any admission exceeds 89 have DOB shifted so far back that the
    naive year-difference comes out around 300. Convention (used
    throughout the MIMIC-III literature) is to treat any such value as
    age 90.

    MIMIC-IV: no DOB. Age is anchor_age + (admission year - anchor_year).
    Ages 89+ are already binned to 91 in anchor_age by construction, so no
    extra clipping is needed. The year offset is safe to use even though
    the years themselves are fake, because both admittime and anchor_year
    are shifted by the *same* per-patient offset, so their difference
    still reflects real elapsed time.
    """
    if source == "mimic3":
        return """
            CASE WHEN date_diff('year', dob, admittime) > 89 THEN 90
                 ELSE date_diff('year', dob, admittime)
            END
        """
    else:
        return "anchor_age + (date_part('year', admittime) - anchor_year)"


# ---------------------------------------------------------------------------
# Stage 5: assemble the spine for one source
# ---------------------------------------------------------------------------
def build_spine_for_source(con, source, flow_log: FlowLog):
    for key in ("patients", "admissions", "diagnoses_icd"):
        load_normalized(con, source, key)
    assert_unique(con, _normalized_table_name(source, "admissions"), "hadm_id")

    build_cardiac_hadm_ids(con, source)

    icu_join_sql = ""
    icu_select_sql = "CAST(NULL AS BIGINT) AS stay_id, CAST(NULL AS TIMESTAMP) AS icu_intime, CAST(NULL AS TIMESTAMP) AS icu_outtime"
    if config.RESTRICT_TO_ICU:
        load_normalized(con, source, "icustays")
        build_first_icustay(con, source)
        icu_join_sql = f"JOIN {source}_first_icustay i ON a.hadm_id = i.hadm_id"
        icu_select_sql = "i.stay_id, i.icu_intime, i.icu_outtime"
    else:
        # LEFT join so admissions without an ICU stay are kept but flagged.
        load_normalized(con, source, "icustays")
        build_first_icustay(con, source)
        icu_join_sql = f"LEFT JOIN {source}_first_icustay i ON a.hadm_id = i.hadm_id"
        icu_select_sql = "i.stay_id, i.icu_intime, i.icu_outtime"

    admissions = _normalized_table_name(source, "admissions")
    patients = _normalized_table_name(source, "patients")
    age_expr = _age_expression(source)

    spine_table = f"{source}_spine"
    con.execute(f"""
        CREATE OR REPLACE TABLE {spine_table} AS
        SELECT
            '{source}' AS source_db,
            a.subject_id,
            a.hadm_id,
            a.admittime,
            a.dischtime,
            a.hospital_expire_flag,
            p.gender,
            {age_expr} AS age,
            {icu_select_sql}
        FROM {admissions} a
        JOIN {patients} p ON a.subject_id = p.subject_id
        {icu_join_sql}
        WHERE a.hadm_id IN (SELECT hadm_id FROM {source}_cardiac_hadm_ids)
          AND ({age_expr}) >= {config.MIN_AGE}
    """)

    assert_unique(con, spine_table, "hadm_id")
    flow_log.log(con, spine_table, "final_spine", source)
    return spine_table


# ---------------------------------------------------------------------------
# Stage 6: combine both sources into one cohort
# ---------------------------------------------------------------------------
def build_combined_spine(con, flow_log: FlowLog):
    spine_tables = [build_spine_for_source(con, s, flow_log) for s in SOURCES]

    union_sql = " UNION ALL ".join(f"SELECT * FROM {t}" for t in spine_tables)
    con.execute(f"CREATE OR REPLACE TABLE combined_spine AS {union_sql}")

    # subject_id / hadm_id ranges are disjoint across sources by
    # construction (CareVue subset guarantees no shared patients, and the
    # raw ID ranges don't numerically overlap either) — but we assert a
    # *source-qualified* key defensively rather than trust that reasoning.
    con.execute("""
        CREATE OR REPLACE TABLE combined_spine AS
        SELECT *, source_db || ':' || CAST(hadm_id AS VARCHAR) AS admission_key
        FROM combined_spine
    """)
    assert_unique(con, "combined_spine", "admission_key")
    flow_log.log(con, "combined_spine", "combined", "both")
    return "combined_spine"


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build(checkpoint=True):
    con = duckdb.connect(str(config.DUCKDB_PATH))
    flow_log = FlowLog()

    build_combined_spine(con, flow_log)

    print("\n=== Cohort flow ===")
    flow_log.print_table()

    spine_df = con.execute("SELECT * FROM combined_spine").df()

    from checks import assert_no_banned_columns
    assert_no_banned_columns(spine_df)

    if checkpoint:
        config.CHECKPOINT_DIR.mkdir(exist_ok=True, parents=True)
        out_path = config.CHECKPOINT_DIR / OUTPUT_CHECKPOINT
        spine_df.to_parquet(out_path, index=False)
        print(f"\nWrote {len(spine_df)} rows to {out_path}")

    con.close()
    return spine_df


if __name__ == "__main__":
    df = build()
    print("\n=== Combined spine summary ===")
    print("rows:", len(df))
    print("unique hadm_id:", df["hadm_id"].nunique())
    print("unique admission_key:", df["admission_key"].nunique())
    print("unique subject_id (not source-qualified — informational only):", df["subject_id"].nunique())
    print(df["source_db"].value_counts())
    print(df["hospital_expire_flag"].value_counts(normalize=True))
