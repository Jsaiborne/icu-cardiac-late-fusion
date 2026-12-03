"""
procedures.py — aggregates ICD procedure codes to one row per admission
and merges the result onto the running checkpoint from diagnoses.py.

Produces, per admission:
  procedure_count                total billed procedure codes (any system)
  cardiovascular_procedure_count  of those, how many fall in the cardiovascular
                                  range (config.CARDIAC_PROCEDURE_ICD9_PREFIXES /
                                  _ICD10_PREFIX)
  primary_procedure               long_title where seq_num == 1
  all_procedures_text             pipe-joined UNIQUE long_titles, alphabetical
                                   (so reruns are byte-identical) -- raw text,
                                   NOT vectorized (same reasoning as diagnoses.py:
                                   vectorizing is a fit-on-train step for
                                   split.py, not this module).

IMPORTANT CAVEAT, read before using cardiovascular_procedure_count as a feature:
unlike vitals.py, this module does NOT restrict to a time window. MIMIC-IV's
procedures_icd has a chartdate that could in principle support one, but
MIMIC-III's PROCEDURES_ICD carries no timestamp at all -- there is nothing
to window against. Windowing one source and not the other would make the
same feature name mean two different things depending on which database a
row came from, which is arguably worse than being consistently
whole-admission for both. Practically, this means a procedure performed
during a terminal decline (e.g. intubation or CPR shortly before death)
counts identically to one performed on admission -- the same retrospective-
signal concern flagged for full-stay vitals averaging, but here it can't be
fixed by tightening a window. If a reviewer would reasonably question this,
say so explicitly in the paper's limitations section rather than let it
pass silently.

Run directly (after diagnoses.py has produced its checkpoint):
    python procedures.py
"""

import duckdb
import pandas as pd

import config
from checks import assert_unique, assert_no_banned_columns
from cohort import load_normalized, SOURCES, _normalized_table_name
from icd_utils import icd_range_where_clause

INPUT_CHECKPOINT = "03_cohort_with_diagnoses.parquet"
OUTPUT_CHECKPOINT = "04_cohort_with_procedures.parquet"


def _print_cardiac_procedure_sample(con, joined_table, source, n=10):
    """
    The cardiac-procedure ICD ranges in config.py are less rigorously
    verified than the diagnosis ranges -- print a sample of what actually
    matched so a wrong range shows up as obviously-wrong descriptions
    instead of a silently-wrong count, the same "verify before trusting"
    spirit as vitals.py's itemid check.
    """
    sample = con.execute(f"""
        SELECT DISTINCT long_title FROM {joined_table}
        WHERE is_cardiac = 1 AND long_title IS NOT NULL
        LIMIT {n}
    """).fetchall()
    print(f"  [{source}] sample of descriptions matched as 'cardiovascular procedure' "
          f"(eyeball-check these before trusting cardiovascular_procedure_count):")
    if not sample:
        print("    (none matched -- check config.CARDIAC_PROCEDURE_ICD9_PREFIXES / _ICD10_PREFIX)")
    for (title,) in sample:
        print(f"    - {title}")


def build_procedures_wide(con, source):
    load_normalized(con, source, "procedures_icd")
    load_normalized(con, source, "d_icd_procedures")

    proc = _normalized_table_name(source, "procedures_icd")
    dict_table = _normalized_table_name(source, "d_icd_procedures")

    cardiac_where = icd_range_where_clause(
        source, config.CARDIAC_PROCEDURE_ICD9_PREFIXES, config.CARDIAC_PROCEDURE_ICD10_PREFIX,
        col_prefix="d.",
    )
    join_cond = "d.icd_code = t.icd_code"
    if source == "mimic4":
        join_cond += " AND d.icd_version = t.icd_version"
    version_select = "d.icd_version" if source == "mimic4" else str(config.MIMIC3_IMPLICIT_ICD_VERSION)

    joined = f"{source}_proc_joined"
    con.execute(f"""
        CREATE OR REPLACE TABLE {joined} AS
        SELECT d.hadm_id, d.seq_num, d.icd_code, {version_select} AS icd_version,
               t.long_title,
               CASE WHEN {cardiac_where} THEN 1 ELSE 0 END AS is_cardiac
        FROM {proc} d
        LEFT JOIN {dict_table} t ON {join_cond}
    """)
    _print_cardiac_procedure_sample(con, joined, source)

    primary_table = f"{source}_primary_proc"
    con.execute(f"""
        CREATE OR REPLACE TABLE {primary_table} AS
        SELECT hadm_id, long_title AS primary_procedure
        FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY icd_code) AS rn
            FROM {joined}
            WHERE seq_num = 1
        )
        WHERE rn = 1
    """)
    assert_unique(con, primary_table, "hadm_id")

    agg_table = f"{source}_proc_agg"
    con.execute(f"""
        CREATE OR REPLACE TABLE {agg_table} AS
        SELECT hadm_id,
               COUNT(DISTINCT icd_code) AS procedure_count,
               COUNT(DISTINCT CASE WHEN is_cardiac = 1 THEN icd_code END) AS cardiovascular_procedure_count,
               string_agg(DISTINCT long_title, '|' ORDER BY long_title) AS all_procedures_text
        FROM {joined}
        GROUP BY hadm_id
    """)
    assert_unique(con, agg_table, "hadm_id")

    wide_table = f"{source}_procedures_wide"
    con.execute(f"""
        CREATE OR REPLACE TABLE {wide_table} AS
        SELECT a.*, p.primary_procedure
        FROM {agg_table} a
        LEFT JOIN {primary_table} p ON a.hadm_id = p.hadm_id
    """)
    assert_unique(con, wide_table, "hadm_id")
    return wide_table


def build_procedures(checkpoint=True):
    con = duckdb.connect(str(config.DUCKDB_PATH))

    print("=== Cardiovascular-procedure range sanity check ===")
    wide_frames = []
    for source in SOURCES:
        wide_table = build_procedures_wide(con, source)
        wide_df = con.execute(f"SELECT * FROM {wide_table}").df()
        wide_df["admission_key"] = source + ":" + wide_df["hadm_id"].astype(str)
        wide_frames.append(wide_df.drop(columns=["hadm_id"]))
    proc_wide = pd.concat(wide_frames, ignore_index=True)

    base = pd.read_parquet(config.CHECKPOINT_DIR / INPUT_CHECKPOINT)
    before = len(base)
    merged = base.merge(proc_wide, on="admission_key", how="left", validate="one_to_one")
    assert len(merged) == before, "procedures merge changed the spine's row count -- stop and investigate"
    assert merged["admission_key"].is_unique, "admission_key not unique after procedures merge"

    # Admissions with zero billed procedures are legitimate (not every
    # cardiac admission involves a procedure) -- fill the counts to 0
    # rather than leaving NaN, but leave the text field NaN/empty as-is
    # since "no procedures" and "unknown" should stay distinguishable
    # further upstream if that ever matters.
    for col in ("procedure_count", "cardiovascular_procedure_count"):
        merged[col] = merged[col].fillna(0).astype(int)

    assert_no_banned_columns(merged)

    print("\n=== Procedure feature summary ===")
    summary = merged.groupby("source_db")[["procedure_count", "cardiovascular_procedure_count"]].agg(["mean", "max"])
    print(summary.to_string())
    n_zero_proc = (merged["procedure_count"] == 0).sum()
    print(f"\nAdmissions with zero billed procedures: {n_zero_proc} / {len(merged)}")

    if checkpoint:
        out_path = config.CHECKPOINT_DIR / OUTPUT_CHECKPOINT
        merged.to_parquet(out_path, index=False)
        print(f"\nWrote {len(merged)} rows to {out_path}")

    con.close()
    return merged


if __name__ == "__main__":
    df = build_procedures()
    print("\n=== Sample ===")
    print(df[["admission_key", "procedure_count", "cardiovascular_procedure_count",
               "primary_procedure", "all_procedures_text"]].to_string(index=False))
