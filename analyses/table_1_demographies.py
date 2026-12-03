
"""
Table 1 demographics (age and sex by source database) -- standalone, offline.

Needs only one file from the Drive folder:
    with_clinical_bert/checkpoints/06_cohort_with_notes.parquet

Usage:
    pip install pandas pyarrow
    python table1_demographics_offline.py path/to/06_cohort_with_notes.parquet

If no path is given, the script looks for the file in ./checkpoints/ and in the
current folder. No Colab, Drive mount, GPU or config.py needed.

Applies the same cohort exclusion as the modeling notebooks (in-hospital death
within 24 h of ICU admission) and prints aggregates only -- no patient rows -- so
the printed output and the saved CSV are safe to share.
"""
import sys
from pathlib import Path

import pandas as pd

WINDOW_HOURS = 24  # = config.WINDOW_HOURS
EXPECTED = {"mimic3": (14978, 12521), "mimic4": (72555, 55774), "Combined": (87533, 68295)}
NEEDED = ["source_db", "subject_id", "admission_key", "hospital_expire_flag",
          "admittime", "icu_intime", "dischtime", "age", "gender"]


def find_checkpoint():
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).expanduser()
    for p in (Path("checkpoints") / "06_cohort_with_notes.parquet", Path("06_cohort_with_notes.parquet")):
        if p.exists():
            return p
    sys.exit("06_cohort_with_notes.parquet not found. Pass its path: "
             "python table1_demographics_offline.py path/to/06_cohort_with_notes.parquet")


def load(path):
    import pyarrow.parquet as pq
    available = pq.ParquetFile(path).schema.names
    cols = list(NEEDED)
    if "gender" not in available and "sex" in available:
        cols[cols.index("gender")] = "sex"
    missing = [c for c in cols if c not in available]
    if missing:
        # column NAMES only -- no data is printed
        sys.exit(f"Missing columns {missing}. Columns in the file: {available}")
    df = pd.read_parquet(path, columns=cols)  # reads only these columns, not the note text
    return df.rename(columns={"sex": "gender"})


def med_iqr(s):
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    return f"{med:.0f} ({q1:.0f}–{q3:.0f})"


def n_pct(n, d):
    return f"{n:,} ({100 * n / d:.1f}%)"


def summarize(adm, name):
    # One row per patient: sex is fixed per patient; age is taken at the first analyzed admission.
    first = adm.sort_values("admittime").groupby("patient_key").first()
    died = adm.groupby("patient_key")["hospital_expire_flag"].max()
    n_adm, n_pat = len(adm), len(first)
    sex = first["gender"].astype(str).str.upper().str[0]
    return {
        "Admissions analyzed": f"{n_adm:,}",
        "Patients analyzed": f"{n_pat:,}",
        "Age at admission, median (IQR) [admissions]": med_iqr(adm["age"]),
        "Age at first admission, median (IQR) [patients]": med_iqr(first["age"]),
        "Aged 90 or over [patients]": n_pct(int((first["age"] >= 90).sum()), n_pat),
        "Female [patients]": n_pct(int((sex == "F").sum()), n_pat),
        "Male [patients]": n_pct(int((sex == "M").sum()), n_pat),
        "In-hospital mortality [patients]": n_pct(int(died.sum()), n_pat),
        "Missing age / sex [admissions]": f"{int(adm['age'].isna().sum())} / {int(adm['gender'].isna().sum())}",
        "Counts match Table 1": "yes" if (n_adm, n_pat) == EXPECTED[name] else "NO -- check the checkpoint",
    }


def main():
    path = find_checkpoint()
    print(f"Reading {path}")
    c = load(path)

    # Same exclusion as the modeling notebooks: in-hospital death within WINDOW_HOURS of ICU admission.
    # Discharge time stands in for death time (they coincide for in-hospital deaths).
    hours = (pd.to_datetime(c["dischtime"]) - pd.to_datetime(c["icu_intime"])).dt.total_seconds() / 3600
    early = (c["hospital_expire_flag"] == 1) & (hours < WINDOW_HOURS)
    print(f"Excluded {int(early.sum()):,} early-death admissions (expected 2,112).")
    c = c.loc[~early].copy()
    c["admittime"] = pd.to_datetime(c["admittime"])
    c["age"] = pd.to_numeric(c["age"], errors="coerce")
    c["patient_key"] = c["source_db"].astype(str) + ":" + c["subject_id"].astype(str)

    groups = [(s, c[c["source_db"] == s]) for s in ("mimic3", "mimic4")] + [("Combined", c)]
    table = pd.DataFrame({name: summarize(g, name) for name, g in groups})
    table = table.rename(columns={"mimic3": "MIMIC-III (CareVue)", "mimic4": "MIMIC-IV"})

    pd.set_option("display.width", 200)
    print()
    print(table.to_string())
    out = Path("table1_demographics_output.csv")
    table.to_csv(out)
    print(f"\nSaved aggregates to {out.resolve()}")


if __name__ == "__main__":
    main()
