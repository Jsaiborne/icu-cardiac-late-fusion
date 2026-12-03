"""
icd_utils.py — shared ICD-9/ICD-10 range-matching SQL, used by cohort.py
(cohort membership), diagnoses.py, and procedures.py (feature-level
flags/counts). Centralized deliberately: writing this logic three times
is exactly how a range rule silently drifts out of sync with itself when
one copy gets tweaked and the others don't.
"""


def _in_list_sql(values):
    """('35', '36', '37') -- built manually rather than via str(tuple(...))
    to sidestep Python's single-element-tuple trailing-comma gotcha,
    which produces invalid SQL for a one-value list."""
    return "(" + ", ".join(f"'{v}'" for v in values) + ")"


def icd_range_where_clause(
    source, icd9_prefixes, icd10_prefix, icd9_prefix_len=2, icd10_prefix_len=None, col_prefix=""
):
    """
    Build a SQL boolean expression matching rows whose icd_code falls in
    `icd9_prefixes` (for mimic3's implicitly-ICD9 rows, or icd_version=9
    rows in mimic4) or starts with `icd10_prefix` (icd_version=10 rows --
    mimic3 has none, so this branch is unreachable there by construction,
    not by a runtime check).

    col_prefix lets a caller qualify the column references when icd_code /
    icd_version are ambiguous in a joined query (e.g. "d." when both a
    diagnoses table and a dictionary table are in scope) -- avoids the
    fragile alternative of string-replacing table aliases into a
    pre-built clause.
    """
    if icd10_prefix_len is None:
        icd10_prefix_len = len(icd10_prefix)

    icd_code_col = f"{col_prefix}icd_code"
    icd_version_col = f"{col_prefix}icd_version"

    icd9_clause = f"substr({icd_code_col}, 1, {icd9_prefix_len}) IN {_in_list_sql(icd9_prefixes)}"

    if source == "mimic3":
        return icd9_clause

    icd10_clause = f"substr({icd_code_col}, 1, {icd10_prefix_len}) = '{icd10_prefix}'"
    return f"(({icd_version_col} = 9 AND {icd9_clause}) OR ({icd_version_col} = 10 AND {icd10_clause}))"
