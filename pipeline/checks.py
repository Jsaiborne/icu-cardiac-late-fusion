"""
checks.py — shared guardrails, used by every stage of the pipeline.

This is a minimal version scoped to what cohort.py needs. We'll expand it
(plausibility-range checks, missingness-flag validation, etc.) when we get
to vitals.py.
"""

from config import BANNED_COLUMNS


def assert_unique(con, table, key_col="hadm_id"):
    """
    Raise immediately if `table` has more than one row per `key_col`.

    This is the single check that would have caught the row-duplication
    bug in the original pipeline the moment it happened, instead of five
    notebooks later. Call it after every merge/join that is supposed to
    preserve one-row-per-admission.
    """
    total = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    distinct = con.execute(f"SELECT COUNT(DISTINCT {key_col}) FROM {table}").fetchone()[0]
    if total != distinct:
        raise AssertionError(
            f"{table}: expected one row per {key_col}, but found "
            f"{total} rows for {distinct} distinct {key_col} values "
            f"({total - distinct} duplicate rows). This is exactly the bug "
            f"that inflated the original dataset — fix the aggregation "
            f"step feeding into {table} before continuing."
        )


def assert_no_banned_columns(df):
    """Raise if any label-leakage column made it into a feature matrix."""
    present = BANNED_COLUMNS & set(df.columns)
    if present:
        raise AssertionError(f"Banned (leakage-risk) columns present: {sorted(present)}")


def verify_itemids(con, source, itemid_map, expected_keywords, dict_table):
    """
    Print the dictionary-table label (D_ITEMS for chartevents, D_LABITEMS
    for labevents) for every configured itemid, flagging any whose label
    doesn't contain an expected keyword.

    This is a soft check (it warns, it doesn't raise) because label
    wording varies enough that a keyword miss isn't necessarily wrong --
    but it makes a genuinely wrong itemid (e.g. a MetaVision id used
    against CareVue data, or a stale itemid copy-pasted from the wrong
    source) impossible to miss silently. That's exactly the failure mode
    that produced the "everything imputed" bug in the original pipeline,
    and it can resurface here in a new guise if a mapping is ever wrong.

    itemid_map: {feature_name: [itemid, ...]}
    expected_keywords: {feature_name: [substring, ...]} -- match is
        case-insensitive `any(kw in label.lower() for kw in keywords)`.
    """
    print(f"\n--- itemid check: {source} ({dict_table}) ---")
    all_ok = True
    for feature, itemids in itemid_map.items():
        for itemid in itemids:
            row = con.execute(
                f"SELECT label FROM {dict_table} WHERE itemid = ?", [itemid]
            ).fetchone()
            label = row[0] if row else None
            ok = bool(label) and any(kw in label.lower() for kw in expected_keywords[feature])
            all_ok = all_ok and ok
            flag = "" if ok else "   <-- CHECK THIS"
            print(f"  {feature:12s} itemid {itemid:>6} -> {label!r}{flag}")

    if not all_ok:
        print(
            f"  WARNING: one or more {source} itemids didn't match the expected "
            f"keywords. Verify these against {dict_table} before trusting anything "
            f"downstream -- a wrong itemid here silently reproduces the "
            f"'everything imputed' bug from the original pipeline."
        )
    return all_ok


class FlowLog:
    """
    Tiny waterfall logger: records (stage_name, n_rows, n_unique_hadm_id)
    after each cohort-filtering step, per source. Print it at the end for
    a CONSORT-style flow table you can paste straight into the paper, and
    as a live sanity check — any stage where n_rows and n_unique_hadm_id
    unexpectedly diverge is worth stopping on immediately.
    """

    def __init__(self):
        self._rows = []

    def log(self, con, table, stage, source):
        n_rows = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        n_hadm = con.execute(f"SELECT COUNT(DISTINCT hadm_id) FROM {table}").fetchone()[0]
        n_subj = con.execute(f"SELECT COUNT(DISTINCT subject_id) FROM {table}").fetchone()[0]
        self._rows.append(
            {"source": source, "stage": stage, "n_rows": n_rows,
             "n_hadm_id": n_hadm, "n_subject_id": n_subj}
        )

    def as_dataframe(self):
        import pandas as pd
        return pd.DataFrame(self._rows)

    def print_table(self):
        df = self.as_dataframe()
        print(df.to_string(index=False))
