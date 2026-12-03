"""
split.py — the actual leakage-free train/test evaluation harness.

This is where the two biggest bugs from the original pipeline get fixed
for good:

  1. EVERY GroupKFold fold gets used and its metrics reported (mean ± std
     across folds), not just next(gkf.split(...)) on the first split --
     the original pipeline computed all its headline numbers from a
     single 80/20-ish holdout despite calling it "5-fold GroupKFold
     cross-validation."

  2. EVERY fitted transformer -- median imputer, StandardScaler,
     OneHotEncoder, TfidfVectorizer -- is fit on the training fold only,
     then applied to that fold's test data. Fitting on the full dataset
     before splitting would leak fold statistics (medians, vocabulary,
     IDF weights, scaling parameters) across the train/test boundary.
     Using sklearn's Pipeline/ColumnTransformer API correctly (fit_transform
     on train, transform on test) is itself a guardrail here: it's much
     harder to accidentally leak with this API than by hand-rolling the
     fit/transform calls.

Grouping is by (source_db, subject_id), not just subject_id -- defensive
even though the CareVue subset already guarantees no real patient overlap
between mimic3 and mimic4 (see the earlier conversation on combining the
two databases). This is a PATIENT-level key, deliberately different from
admission_key (which is admission-level and used elsewhere for merge
uniqueness checks) -- conflating the two would let a patient's multiple
admissions land in different folds, which is exactly the leakage
GroupKFold exists to prevent.

Run directly (after notes.py has produced its checkpoint):
    python split.py
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import config
from checks import assert_no_banned_columns

INPUT_CHECKPOINT = "06_cohort_with_notes.parquet"

# Derived directly from config rather than imported from vitals.py/labs.py --
# those two modules derive VITAL_COLS/LAB_COLS from these exact same config
# dicts, so this isn't a second copy of any real logic, just the same
# one-line derivation done here too. The payoff: split.py (and anything
# that imports it, like a downstream modeling notebook) needs only
# config.py + checks.py + sklearn/pandas -- not duckdb or a live database
# connection, which vitals.py/labs.py pull in via cohort.py but which this
# module never actually uses.
VITAL_COLS = [v for v in config.VITAL_ITEMIDS["mimic4"] if v != "temp_c"]
LAB_COLS = list(config.LAB_ITEMIDS["mimic4"])


# ---------------------------------------------------------------------------
# Feature column bookkeeping -- reuses VITAL_COLS/LAB_COLS from vitals.py/
# labs.py rather than re-deriving the vital/lab name lists, so this stays
# correct automatically if those configs change.
# ---------------------------------------------------------------------------
def numeric_feature_columns(include_diagnosis_procedure=None):
    if include_diagnosis_procedure is None:
        include_diagnosis_procedure = config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES
    cols = (
        ["age"]
        + [f"vital_mean_{v}" for v in VITAL_COLS]
        + [f"vital_{v}_available" for v in VITAL_COLS]
        + [f"lab_mean_{n}" for n in LAB_COLS]
        + [f"lab_{n}_available" for n in LAB_COLS]
        + ["note_count"]
    )
    if include_diagnosis_procedure:
        cols = cols + list(config.DIAGNOSIS_PROCEDURE_NUMERIC_COLUMNS)
    return cols


def categorical_feature_columns():
    cols = list(config.CATEGORICAL_FEATURE_COLUMNS)
    if config.INCLUDE_SOURCE_DB_FEATURE:
        cols = cols + ["source_db"]
    return cols


def text_feature_columns(include_diagnosis_procedure=None):
    if include_diagnosis_procedure is None:
        include_diagnosis_procedure = config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES
    cols = list(config.TEXT_FEATURE_COLUMNS)
    if not include_diagnosis_procedure:
        cols = [c for c in cols if c not in config.DIAGNOSIS_PROCEDURE_TEXT_COLUMNS]
    return cols


def all_feature_columns(include_diagnosis_procedure=None):
    return (
        numeric_feature_columns(include_diagnosis_procedure)
        + categorical_feature_columns()
        + text_feature_columns(include_diagnosis_procedure)
    )


# ---------------------------------------------------------------------------
# Preprocessing -- built fresh for every fold; fit on that fold's training
# data only, then applied to its test data.
# ---------------------------------------------------------------------------
def _fillna_empty(series):
    return series.fillna("")


def build_preprocessor(include_diagnosis_procedure=None):
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = [
        ("numeric", numeric_pipeline, numeric_feature_columns(include_diagnosis_procedure)),
        ("categorical", categorical_pipeline, categorical_feature_columns()),
    ]
    for col in text_feature_columns(include_diagnosis_procedure):
        stop_words = "english"
        if col == "notes_text":
            # See config.NOTES_TFIDF_STOPWORDS's comment for why this
            # extra list applies only to notes_text.
            stop_words = list(ENGLISH_STOP_WORDS) + config.NOTES_TFIDF_STOPWORDS
        text_pipeline = Pipeline([
            # feature_names_out="one-to-one" is required here -- without it,
            # ColumnTransformer.get_feature_names_out() raises on this step
            # (fillna doesn't change the column, but sklearn doesn't infer
            # that automatically). Found by actually calling
            # get_feature_names_out() end-to-end, not from reading the code:
            # SHAP/LIME and any downstream consumer of this preprocessor
            # need real feature names, not positional indices.
            ("fillna", FunctionTransformer(_fillna_empty, feature_names_out="one-to-one")),
            ("tfidf", TfidfVectorizer(max_features=config.TFIDF_MAX_FEATURES, stop_words=stop_words)),
        ])
        # Passing `col` as a bare string (not [col]) makes ColumnTransformer
        # select it as 1D, which is what TfidfVectorizer expects.
        transformers.append((f"text_{col}", text_pipeline, col))

    return ColumnTransformer(transformers, remainder="drop")


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def make_patient_groups(df):
    """Source-qualified patient key -- see the module docstring for why
    this must be patient-level, not admission-level."""
    return df["source_db"] + ":" + df["subject_id"].astype(str)


def get_folds(df, n_splits=None):
    n_splits = n_splits or config.N_SPLITS
    groups = make_patient_groups(df)
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(df, groups=groups)), groups


def _assert_no_group_leakage(groups, train_idx, test_idx):
    """
    Defense-in-depth: confirm GroupKFold's guarantee actually held for
    this fold. This is checking our own usage (right groups array, right
    index alignment), not sklearn's implementation -- but a schema change
    that silently breaks the groups computation is exactly the kind of
    thing that should fail loudly here rather than quietly inflating
    cross-validated performance.
    """
    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])
    overlap = train_groups & test_groups
    if overlap:
        raise AssertionError(
            f"{len(overlap)} patient group(s) appear in both train and test "
            f"for this fold -- this should be impossible with GroupKFold; "
            f"check how `groups` was constructed."
        )


# ---------------------------------------------------------------------------
# Cross-validation loop
# ---------------------------------------------------------------------------
def default_model():
    """
    Deliberately simple and dependency-light -- this module's job is a
    correct evaluation harness, not a best model. Swap in anything with
    a fit / predict_proba interface via the model_fn argument to run_cv,
    e.g. RandomForestClassifier or XGBoost, without touching the
    splitting/preprocessing logic at all.
    """
    return LogisticRegression(class_weight="balanced", max_iter=2000)


def run_cv(df, model_fn=None, n_splits=None, verbose=True, include_diagnosis_procedure=None):
    model_fn = model_fn or default_model
    folds, groups = get_folds(df, n_splits)
    feature_cols = all_feature_columns(include_diagnosis_procedure)
    y_all = df[config.TARGET_COLUMN].astype(int)

    fold_rows = []
    for fold_i, (train_idx, test_idx) in enumerate(folds):
        _assert_no_group_leakage(groups, train_idx, test_idx)

        train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
        y_train, y_test = y_all.iloc[train_idx], y_all.iloc[test_idx]

        if y_train.nunique() < 2:
            # Not just "AUC undefined" like the test-fold case below -- a
            # binary classifier literally cannot be fit with only one
            # class in the training data, so this fold has to be skipped
            # entirely rather than attempted. Very unlikely at N_SPLITS=5
            # on the real, full-size cohort (dozens of positive admissions
            # spread across 5 folds), but a smaller n_splits, a heavily
            # filtered cohort, or a pilot subset can hit this -- this was
            # in fact found by running main.py with --n-splits 3 against
            # the tiny fixture data, not anticipated in advance.
            row = {
                "fold": fold_i, "n_train": len(train_idx), "n_test": len(test_idx),
                "n_train_pos": int(y_train.sum()), "n_test_pos": int(y_test.sum()),
                "roc_auc": float("nan"), "pr_auc": float("nan"),
            }
            fold_rows.append(row)
            if verbose:
                print(f"  fold {fold_i}: SKIPPED -- training fold has only one class "
                      f"({int(y_train.sum())} positive of {len(train_idx)}); "
                      f"can't fit a binary classifier on this fold at all")
            continue

        preprocessor = build_preprocessor(include_diagnosis_procedure)
        X_train = preprocessor.fit_transform(train_df[feature_cols], y_train)
        X_test = preprocessor.transform(test_df[feature_cols])

        model = model_fn()
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]

        has_both_classes = y_test.nunique() > 1
        roc_auc = roc_auc_score(y_test, y_prob) if has_both_classes else float("nan")
        pr_auc = average_precision_score(y_test, y_prob) if has_both_classes else float("nan")

        row = {
            "fold": fold_i,
            "n_train": len(train_idx), "n_test": len(test_idx),
            "n_train_pos": int(y_train.sum()), "n_test_pos": int(y_test.sum()),
            "roc_auc": roc_auc, "pr_auc": pr_auc,
        }
        fold_rows.append(row)
        if verbose:
            note = "" if has_both_classes else "  (only one class in test fold -- AUCs undefined)"
            print(f"  fold {fold_i}: n_train={len(train_idx):4d} n_test={len(test_idx):4d} "
                  f"test_pos={int(y_test.sum())}/{len(test_idx)} "
                  f"ROC-AUC={roc_auc:.3f} PR-AUC={pr_auc:.3f}{note}")

    return pd.DataFrame(fold_rows)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def main(n_splits=None, save_results_to=None, include_diagnosis_procedure=None):
    df = pd.read_parquet(config.CHECKPOINT_DIR / INPUT_CHECKPOINT)
    assert_no_banned_columns(df)

    missing = set(all_feature_columns(include_diagnosis_procedure)) - set(df.columns)
    if missing:
        raise ValueError(f"Expected feature columns missing from checkpoint: {missing}")

    resolved_mode = (
        config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES
        if include_diagnosis_procedure is None
        else include_diagnosis_procedure
    )
    print(f"=== {config.N_SPLITS if n_splits is None else n_splits}-fold GroupKFold, "
          f"grouped by (source_db, subject_id) ===")
    print(f"    diagnosis/procedure features: {'INCLUDED' if resolved_mode else 'EXCLUDED'} "
          f"({'explicit argument' if include_diagnosis_procedure is not None else 'from config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES'})")
    results = run_cv(df, n_splits=n_splits, include_diagnosis_procedure=include_diagnosis_procedure)

    print("\n=== Cross-validated results (mean ± std across ALL folds) ===")
    for metric in ("roc_auc", "pr_auc"):
        valid = results[metric].dropna()
        n_valid, n_total = len(valid), len(results)
        if n_valid == 0:
            print(f"{metric}: undefined -- no fold had both classes present in its test set")
        else:
            flag = "" if n_valid == n_total else f"  <-- only {n_valid}/{n_total} folds had both classes in test; treat this mean with real caution"
            print(f"{metric}: {valid.mean():.3f} ± {valid.std():.3f}  (from {n_valid}/{n_total} folds){flag}")

    if save_results_to is not None:
        Path(save_results_to).parent.mkdir(exist_ok=True, parents=True)
        results.to_csv(save_results_to, index=False)
        print(f"\nWrote fold-level results to {save_results_to}")

    return results


def compare_feature_sets(n_splits=None, save_results_to=None):
    """
    Runs the full CV twice on the SAME checkpoint and folds -- once with
    diagnosis/procedure features included, once with them excluded -- and
    prints both results side by side. This is the direct answer to "does
    excluding discharge-time-assigned diagnosis/procedure codes change
    performance": both runs share the exact same train/test splits (folds
    are computed once, outside the loop below), so any difference in the
    numbers reflects the feature difference alone, not a different split.

    Doubles training time versus a single run -- deliberately not the
    default behavior of main() / `python split.py`; call this explicitly
    (or pass --compare-feature-sets to main.py) when you actually want the
    comparison, not on every routine run.
    """
    df = pd.read_parquet(config.CHECKPOINT_DIR / INPUT_CHECKPOINT)
    assert_no_banned_columns(df)

    print("=" * 70)
    print("WITH diagnosis/procedure features")
    print("=" * 70)
    with_results = run_cv(df, n_splits=n_splits, include_diagnosis_procedure=True)

    print()
    print("=" * 70)
    print("WITHOUT diagnosis/procedure features")
    print("=" * 70)
    without_results = run_cv(df, n_splits=n_splits, include_diagnosis_procedure=False)

    print()
    print("=" * 70)
    print("Comparison (mean ± std across all folds)")
    print("=" * 70)
    for metric in ("roc_auc", "pr_auc"):
        for label, results in (("WITH diag/proc   ", with_results), ("WITHOUT diag/proc", without_results)):
            valid = results[metric].dropna()
            if len(valid) == 0:
                print(f"{label}  {metric}: undefined -- no fold had both classes present")
            else:
                print(f"{label}  {metric}: {valid.mean():.3f} ± {valid.std():.3f}  (from {len(valid)}/{len(results)} folds)")
        print()

    if save_results_to is not None:
        out_dir = Path(save_results_to)
        out_dir.mkdir(exist_ok=True, parents=True)
        with_results.to_csv(out_dir / "with_diag_proc.csv", index=False)
        without_results.to_csv(out_dir / "without_diag_proc.csv", index=False)
        print(f"Wrote fold-level results to {out_dir}/with_diag_proc.csv and {out_dir}/without_diag_proc.csv")

    return {"with_diag_proc": with_results, "without_diag_proc": without_results}


if __name__ == "__main__":
    main()
