"""
export_dataset.py — writes the final engineered feature set to a single
flat CSV (checkpoints/dataset.csv), analogous to the original pipeline's
training_dataset.csv, for use with ML/DL tooling outside this repo's own
split.py harness.

READ THIS BEFORE USING THE CSV:

This file is deliberately NOT imputed, scaled, one-hot encoded, or
text-vectorized. Every one of those is a "fit on training data" step, and
doing any of them globally -- i.e. before a train/test split even exists --
is exactly the leakage this pipeline was rebuilt to eliminate (see
split.py, which fits all of it fresh inside each cross-validation fold,
never on the full dataset). If you load this CSV for a different model or
framework, you're responsible for doing the same:

  1. Split by source-qualified patient group, not by row --
     split.make_patient_groups() and split.get_folds() do this correctly
     and are importable directly; don't re-derive a train_test_split call
     from scratch, or you risk splitting one patient's admissions across
     train and test.
  2. Fit any imputer/scaler/encoder/vectorizer on the training portion
     only, then apply it (unchanged) to the held-out portion.
     split.build_preprocessor() already implements this correctly, and
     split.all_feature_columns() gives you the exact column list it
     expects -- reuse both rather than writing new preprocessing code:

         from split import build_preprocessor, all_feature_columns
         feature_cols = all_feature_columns()
         prep = build_preprocessor()
         X_train = prep.fit_transform(train_df[feature_cols], y_train)
         X_test  = prep.transform(test_df[feature_cols])

  3. Never train on all_diagnoses_text / all_procedures_text / notes_text
     as raw strings -- they need to go through TF-IDF (or similar) fit on
     the training split only, same as point 2.

Columns kept for traceability (admission_key, source_db, admittime,
icu_intime, icu_outtime, stay_id, dischtime) are identifiers/audit
metadata, not model features -- see config.NON_FEATURE_COLUMNS, which
split.py already excludes automatically. Drop them yourself if feeding
this into something that doesn't know to.

DIAGNOSIS/PROCEDURE FEATURES: controlled by config.INCLUDE_DIAGNOSIS_
PROCEDURE_FEATURES. When True (default), diagnosis_count,
cardiac_diagnosis_count, all_diagnoses_text, procedure_count,
cardiovascular_procedure_count, and all_procedures_text are included and
this writes dataset.csv. When False, those six columns are dropped
entirely from the export (not just excluded from split.py's feature list --
physically absent from the CSV, so nothing downstream can accidentally use
them) and this writes dataset_no_diag_proc.csv instead, so both versions
can exist side by side for comparison. Cohort membership is never affected
either way -- see the comment on the config flag itself for why.
primary_diagnosis/primary_procedure are left in place regardless, since
they were already excluded from split.py's feature columns (see
config.NON_FEATURE_COLUMNS) and are kept only as audit/debugging context.

Run directly:
    python export_dataset.py
"""

import pandas as pd

import config
from checks import assert_no_banned_columns

INPUT_CHECKPOINT = "06_cohort_with_notes.parquet"
OUTPUT_CSV = "dataset.csv" if config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES else "dataset_no_diag_proc.csv"


def _ordered_columns(df):
    """
    A stable, readable column order -- identifiers, target, demographics,
    then each feature group in the order it was built -- rather than
    whatever order successive merges happened to leave columns in.
    """
    id_cols = [c for c in ("admission_key", "source_db", "subject_id", "hadm_id") if c in df.columns]
    target_cols = [c for c in (config.TARGET_COLUMN,) if c in df.columns]
    demo_cols = [c for c in ("age", "gender") if c in df.columns]
    vital_cols = sorted(c for c in df.columns if c.startswith("vital_"))
    lab_cols = sorted(c for c in df.columns if c.startswith("lab_"))
    diag_cols = [c for c in ("diagnosis_count", "cardiac_diagnosis_count",
                              "primary_diagnosis", "all_diagnoses_text") if c in df.columns]
    proc_cols = [c for c in ("procedure_count", "cardiovascular_procedure_count",
                              "primary_procedure", "all_procedures_text") if c in df.columns]
    note_cols = [c for c in ("note_count", "notes_text") if c in df.columns]

    ordered = id_cols + target_cols + demo_cols + vital_cols + lab_cols + diag_cols + proc_cols + note_cols
    # Anything not explicitly grouped above (audit-only timing columns,
    # anything a future stage adds) goes last rather than being dropped --
    # visible and available, just not front-and-center.
    remaining = [c for c in df.columns if c not in ordered]
    return ordered + remaining


def build_export():
    df = pd.read_parquet(config.CHECKPOINT_DIR / INPUT_CHECKPOINT)

    assert_no_banned_columns(df)
    assert df["admission_key"].is_unique, (
        "admission_key not unique -- do not export until this is fixed, "
        "something upstream reintroduced row duplication"
    )

    mode = "INCLUDED" if config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES else "EXCLUDED"
    print(f"diagnosis/procedure features: {mode} "
          f"(config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES = {config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES})")

    if not config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES:
        drop_cols = [c for c in (config.DIAGNOSIS_PROCEDURE_NUMERIC_COLUMNS
                                  + config.DIAGNOSIS_PROCEDURE_TEXT_COLUMNS) if c in df.columns]
        df = df.drop(columns=drop_cols)
        print(f"Dropped from this export (physically absent, not just excluded from "
              f"split.py's feature list): {drop_cols}")

    df = df[_ordered_columns(df)]

    out_path = config.CHECKPOINT_DIR / OUTPUT_CSV
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows x {len(df.columns)} cols to {out_path}")
    return df


if __name__ == "__main__":
    df = build_export()
    print("\n=== Column dtypes ===")
    print(df.dtypes.value_counts().to_string())
    print("\n=== Missingness (top 10 columns by NaN fraction) ===")
    print(df.isna().mean().sort_values(ascending=False).head(10).to_string())
    print(
        "\nReminder: this CSV is unimputed/unvectorized by design -- see the "
        "module docstring before feeding it into a model."
    )
