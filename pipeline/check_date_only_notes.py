"""
check_date_only_notes.py -- how many in-window MIMIC-III notes were timestamped from
their chart date only (notes.py: COALESCE(charttime, chartdate) -> midnight)?

Midnight can only be EARLIER than a note's true time, so a note written later that
day -- including after death on the day of death -- can pass the window filter.
This measures how often that can have happened. Read-only: it changes nothing.

Run from the pipeline folder, after notes.py has run (same place as `python notes.py`):
    python check_date_only_notes.py                  # uses config.DUCKDB_PATH
    python check_date_only_notes.py path/to/file.duckdb
"""
import sys
from pathlib import Path

import duckdb

import config
from windowing import icu_window_join_and_filter


def main():
    db = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(config.DUCKDB_PATH)
    if not db.exists():
        sys.exit(f"DuckDB file not found at {db.resolve()} -- pass its path as an argument.")

    excluded = ", ".join(f"'{c}'" for c in config.NOTE_EXCLUDED_CATEGORIES)
    base = f"""
        FROM (
            SELECT n.hadm_id, n.category, a.hospital_expire_flag AS died,
                   n.charttime AS raw_charttime,
                   COALESCE(n.charttime, CAST(n.chartdate AS TIMESTAMP)) AS charttime
            FROM mimic3_noteevents n
            JOIN mimic3_admissions a ON n.hadm_id = a.hadm_id
            WHERE n.category NOT IN ({excluded}) AND (n.iserror IS NULL OR n.iserror != 1)
        ) c
        {icu_window_join_and_filter("mimic3")}
    """
    con = duckdb.connect(str(db), read_only=True)
    try:
        by_outcome = con.execute(f"""
            SELECT c.died,
                   COUNT(*) AS in_window_notes,
                   SUM(CASE WHEN c.raw_charttime IS NULL THEN 1 ELSE 0 END) AS date_only_notes,
                   COUNT(DISTINCT c.hadm_id) AS admissions_with_notes,
                   COUNT(DISTINCT CASE WHEN c.raw_charttime IS NULL THEN c.hadm_id END) AS admissions_with_date_only,
                   SUM(CASE WHEN c.raw_charttime IS NULL AND c.died = 1
                             AND w.effective_window_end < w.icu_intime + INTERVAL '{config.WINDOW_HOURS}' HOUR
                             AND CAST(c.charttime AS DATE) = CAST(w.effective_window_end AS DATE)
                        THEN 1 ELSE 0 END) AS date_only_on_death_day
            {base}
            GROUP BY c.died ORDER BY c.died
        """).df()
        by_category = con.execute(f"""
            SELECT c.category, c.died,
                   COUNT(*) AS in_window_notes,
                   SUM(CASE WHEN c.raw_charttime IS NULL THEN 1 ELSE 0 END) AS date_only_notes
            {base}
            GROUP BY c.category, c.died ORDER BY c.category, c.died
        """).df()
    except duckdb.Error as e:
        sys.exit(f"Query failed ({type(e).__name__}: {e}).\n"
                 f"The mimic3_* tables may not be in {db} -- run notes.py first, or pass the right file.")
    finally:
        con.close()

    by_outcome["date_only_share"] = (by_outcome["date_only_notes"] / by_outcome["in_window_notes"]).round(4)
    print("=" * 72)
    print("MIMIC-III in-window notes timestamped from chart date only")
    print("=" * 72)
    print("By outcome (died = 1):")
    print(by_outcome.to_string(index=False))
    print("\nBy note category:")
    print(by_category.to_string(index=False))
    print("\ndate_only_on_death_day = date-only notes of patients who died inside the window, dated on")
    print("the death day -- the ones that could have been written after death.")


if __name__ == "__main__":
    main()
