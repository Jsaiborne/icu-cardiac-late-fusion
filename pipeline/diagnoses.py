"""
diagnoses.py — aggregates ICD diagnosis codes to one row per admission and
merges the result onto the running checkpoint from vitals.py.

Produces, per admission:
  diagnosis_count            total billed diagnosis codes (any system)
  cardiac_diagnosis_count    of those, how many fall in the circulatory
                             range (config.CARDIAC_ICD9_PREFIXES / _ICD10_PREFIX)
  primary_diagnosis          long_title where seq_num == 1 -- note this is
                             NOT guaranteed to be a cardiac diagnosis itself;
                             cohort membership (cohort.py) only requires
                             *some* diagnosis on the admission to be cardiac,
                             so a primary diagnosis of e.g. "sepsis" with a
                             secondary cardiac code is expected and fine.
  all_diagnoses_text         pipe-joined UNIQUE long_titles across the
                             whole admission, in alphabetical order (so
                             reruns are byte-identical) -- raw text, NOT
                             vectorized.

OUTCOME-PROXY CODES: every diagnosis row whose code is in
config.OUTCOME_PROXY_DIAGNOSIS_CODES (DNR status, encounter for palliative
care, brain death) or matches config.OUTCOME_PROXY_ICD10_LIKE_PATTERNS
(ICD-10 traumatic brain injury "with death ..." codes) is removed before anything above is computed, so those
codes reach none of the four outputs. See the comment on that config entry
for the audit numbers and for what is deliberately kept. The number of
excluded rows per code is printed each run.

TF-IDF (or any other vectorization) deliberately does not happen here.
Fitting a vocabulary is a fit-on-train operation exactly like the vitals
imputer in vitals.py -- doing it globally, before any train/test split
exists, leaks fold information across that boundary. all_diagnoses_text
is the raw material for that step; the vectorizing itself belongs in the
modeling stage (split.py), fit per training fold.

Run directly (after vitals.py has produced its checkpoint):
    python diagnoses.py
"""

import duckdb
import pandas as pd

import config
from checks import assert_unique, assert_no_banned_columns
from cohort import load_normalized, SOURCES, _normalized_table_name
from icd_utils import icd_range_where_clause

INPUT_CHECKPOINT = "02_cohort_with_vitals.parquet"
OUTPUT_CHECKPOINT = "03_cohort_with_diagnoses.parquet"


def _proxy_code_condition(source, col_prefix="d."):
    """
    SQL condition, TRUE for an outcome-proxy diagnosis row
    (config.OUTCOME_PROXY_DIAGNOSIS_CODES). Version-gated for mimic4, which
    mixes ICD-9 and ICD-10; mimic3 is implicitly ICD-9 throughout.
    """
    def code_list(version):
        return ", ".join(f"'{c}'" for c in config.OUTCOME_PROXY_DIAGNOSIS_CODES[version])

    code = f"UPPER(TRIM({col_prefix}icd_code))"
    if source == "mimic4":
        parts = [f"({col_prefix}icd_version = {v} AND {code} IN ({code_list(v)}))"
                 for v in config.OUTCOME_PROXY_DIAGNOSIS_CODES]
        parts += [f"({col_prefix}icd_version = 10 AND {code} LIKE '{p}')"
                  for p in config.OUTCOME_PROXY_ICD10_LIKE_PATTERNS]
        return " OR ".join(parts)
    return f"{code} IN ({code_list(config.MIMIC3_IMPLICIT_ICD_VERSION)})"


def _print_proxy_exclusions(con, diag_table, source, proxy_condition):
    """Print what is about to be excluded -- same "print what you trust" spirit as the itemid checks."""
    rows = con.execute(f"""
        SELECT UPPER(TRIM(d.icd_code)) AS code, COUNT(*) AS n_rows, COUNT(DISTINCT d.hadm_id) AS n_admissions
        FROM {diag_table} d
        WHERE COALESCE({proxy_condition}, FALSE)
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    print(f"  [{source}] outcome-proxy diagnosis codes excluded "
          f"(config.OUTCOME_PROXY_DIAGNOSIS_CODES; counts over the whole source table, "
          f"before cohort filtering):")
    if not rows:
        print("    (none found -- check that codes are stored without dots)")
    for code, n_rows, n_adm in rows:
        print(f"    {code:8s} {n_rows:>8} rows  {n_adm:>8} admissions")


def build_diagnoses_wide(con, source):
    load_normalized(con, source, "diagnoses_icd")
    load_normalized(con, source, "d_icd_diagnoses")

    diag = _normalized_table_name(source, "diagnoses_icd")
    dict_table = _normalized_table_name(source, "d_icd_diagnoses")

    cardiac_where = icd_range_where_clause(
        source, config.CARDIAC_ICD9_PREFIXES, config.CARDIAC_ICD10_PREFIX, col_prefix="d."
    )
    # Join descriptions on (icd_code, icd_version) for mimic4, so an
    # identical code string can't accidentally mean two different things
    # across coding systems. mimic3 has no icd_version on either side
    # (both implicitly ICD-9), so a plain icd_code join is correct there.
    join_cond = "d.icd_code = t.icd_code"
    if source == "mimic4":
        join_cond += " AND d.icd_version = t.icd_version"
    version_select = "d.icd_version" if source == "mimic4" else str(config.MIMIC3_IMPLICIT_ICD_VERSION)

    # Outcome-proxy codes are removed here, before primary diagnosis, counts
    # and text are built. COALESCE(..., FALSE): rows with a NULL icd_code are
    # not proxies and must be kept exactly as before (a bare NOT(...) would
    # evaluate to NULL for them and silently drop them too).
    proxy_condition = _proxy_code_condition(source)
    _print_proxy_exclusions(con, diag, source, proxy_condition)

    joined = f"{source}_diag_joined"
    con.execute(f"""
        CREATE OR REPLACE TABLE {joined} AS
        SELECT d.hadm_id, d.seq_num, d.icd_code, {version_select} AS icd_version,
               t.long_title,
               CASE WHEN {cardiac_where} THEN 1 ELSE 0 END AS is_cardiac
        FROM {diag} d
        LEFT JOIN {dict_table} t ON {join_cond}
        WHERE NOT COALESCE({proxy_condition}, FALSE)
    """)

    n_missing_title = con.execute(f"SELECT COUNT(*) FROM {joined} WHERE long_title IS NULL").fetchone()[0]
    if n_missing_title:
        print(f"  [{source}] {n_missing_title} diagnosis rows had no matching "
              f"long_title in the dictionary table -- check for icd_code/"
              f"icd_version join mismatches if this looks large.")

    # Primary diagnosis: seq_num == 1, deduplicated deterministically.
    # DIAGNOSES_ICD is known to occasionally contain literal duplicate
    # rows -- don't assume seq_num == 1 is already unique per admission,
    # or this is exactly the kind of merge that silently reintroduces the
    # original fan-out bug.
    primary_table = f"{source}_primary_diag"
    con.execute(f"""
        CREATE OR REPLACE TABLE {primary_table} AS
        SELECT hadm_id, long_title AS primary_diagnosis
        FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY icd_code) AS rn
            FROM {joined}
            WHERE seq_num = 1
        )
        WHERE rn = 1
    """)
    assert_unique(con, primary_table, "hadm_id")

    agg_table = f"{source}_diag_agg"
    con.execute(f"""
        CREATE OR REPLACE TABLE {agg_table} AS
        SELECT hadm_id,
               COUNT(DISTINCT icd_code) AS diagnosis_count,
               COUNT(DISTINCT CASE WHEN is_cardiac = 1 THEN icd_code END) AS cardiac_diagnosis_count,
               string_agg(DISTINCT long_title, '|' ORDER BY long_title) AS all_diagnoses_text
        FROM {joined}
        GROUP BY hadm_id
    """)
    assert_unique(con, agg_table, "hadm_id")

    wide_table = f"{source}_diagnoses_wide"
    con.execute(f"""
        CREATE OR REPLACE TABLE {wide_table} AS
        SELECT a.*, p.primary_diagnosis
        FROM {agg_table} a
        LEFT JOIN {primary_table} p ON a.hadm_id = p.hadm_id
    """)
    assert_unique(con, wide_table, "hadm_id")
    return wide_table


def build_diagnoses(checkpoint=True):
    con = duckdb.connect(str(config.DUCKDB_PATH))

    wide_frames = []
    for source in SOURCES:
        wide_table = build_diagnoses_wide(con, source)
        wide_df = con.execute(f"SELECT * FROM {wide_table}").df()
        wide_df["admission_key"] = source + ":" + wide_df["hadm_id"].astype(str)
        wide_frames.append(wide_df.drop(columns=["hadm_id"]))
    diag_wide = pd.concat(wide_frames, ignore_index=True)

    base = pd.read_parquet(config.CHECKPOINT_DIR / INPUT_CHECKPOINT)
    before = len(base)
    merged = base.merge(diag_wide, on="admission_key", how="left", validate="one_to_one")
    assert len(merged) == before, "diagnoses merge changed the spine's row count -- stop and investigate"
    assert merged["admission_key"].is_unique, "admission_key not unique after diagnoses merge"

    assert_no_banned_columns(merged)

    print("\n=== Diagnosis feature summary ===")
    summary = merged.groupby("source_db")[["diagnosis_count", "cardiac_diagnosis_count"]].agg(["mean", "max"])
    print(summary.to_string())
    n_missing_primary = merged["primary_diagnosis"].isna().sum()
    print(f"\nAdmissions with no primary_diagnosis (no seq_num==1 row found): {n_missing_primary} / {len(merged)}")

    if checkpoint:
        out_path = config.CHECKPOINT_DIR / OUTPUT_CHECKPOINT
        merged.to_parquet(out_path, index=False)
        print(f"\nWrote {len(merged)} rows to {out_path}")

    con.close()
    return merged


if __name__ == "__main__":
    df = build_diagnoses()
    print("\n=== Sample ===")
    print(df[["admission_key", "diagnosis_count", "cardiac_diagnosis_count",
               "primary_diagnosis", "all_diagnoses_text"]].to_string(index=False))
