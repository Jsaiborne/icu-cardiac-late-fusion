"""
config.py — single source of truth for paths, cohort definition, and schema
harmonization. Nothing else in this project should hardcode a file path, an
ICD range, or a column name mapping — change it here and every stage picks
it up.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Where things live
# ---------------------------------------------------------------------------
# Point this at wherever you downloaded the raw PhysioNet files. Override
# with an env var so the same code runs on your laptop and on a cluster
# without editing this file.
DATA_ROOT = Path(os.environ.get("MIMIC_DATA_ROOT", Path(__file__).parent / "data"))

DUCKDB_PATH = Path(os.environ.get("MIMIC_DUCKDB_PATH", Path(__file__).parent / "mimic.duckdb"))

CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"

# Raw file locations, relative to DATA_ROOT. Keys here are the *internal*
# table names used everywhere downstream — mimic3's ALL_CAPS filenames and
# mimic4's lower_snake_case filenames both get mapped onto this same set of
# keys, so every later stage (vitals.py, labs.py, ...) can loop over sources
# without caring which raw database they came from.
RAW_FILES = {
    "mimic4": {
        "patients": "mimic-iv/hosp/patients.csv.gz",
        "admissions": "mimic-iv/hosp/admissions.csv.gz",
        "diagnoses_icd": "mimic-iv/hosp/diagnoses_icd.csv.gz",
        "d_icd_diagnoses": "mimic-iv/hosp/d_icd_diagnoses.csv.gz",
        "procedures_icd": "mimic-iv/hosp/procedures_icd.csv.gz",
        "d_icd_procedures": "mimic-iv/hosp/d_icd_procedures.csv.gz",
        "labevents": "mimic-iv/hosp/labevents.csv.gz",
        "d_labitems": "mimic-iv/hosp/d_labitems.csv.gz",
        "icustays": "mimic-iv/icu/icustays.csv.gz",
        "d_items": "mimic-iv/icu/d_items.csv.gz",
        "chartevents": "mimic-iv/icu/chartevents.csv.gz",
        # From the separate MIMIC-IV-Note project (not bundled with the main
        # hosp/icu release) -- discharge.csv.gz is deliberately NOT listed
        # here at all. Discharge summaries are written at/after discharge,
        # describing the whole encounter including its outcome; the fixed
        # early window in notes.py already couldn't include them for a
        # normal-length stay, but a very short, fatal admission is exactly
        # the case where a discharge summary's timestamp *could* still fall
        # inside the window -- and exactly the case where using its content
        # would be most leaky. So it's excluded by never being loaded, not
        # by trusting the window filter alone.
        "radiology": "mimic-iv/note/radiology.csv.gz",
    },
    "mimic3": {
        "patients": "mimic-iii-carevue/PATIENTS.csv.gz",
        "admissions": "mimic-iii-carevue/ADMISSIONS.csv.gz",
        "diagnoses_icd": "mimic-iii-carevue/DIAGNOSES_ICD.csv.gz",
        "d_icd_diagnoses": "mimic-iii-carevue/D_ICD_DIAGNOSES.csv.gz",
        "procedures_icd": "mimic-iii-carevue/PROCEDURES_ICD.csv.gz",
        "d_icd_procedures": "mimic-iii-carevue/D_ICD_PROCEDURES.csv.gz",
        "labevents": "mimic-iii-carevue/LABEVENTS.csv.gz",
        "d_labitems": "mimic-iii-carevue/D_LABITEMS.csv.gz",
        "icustays": "mimic-iii-carevue/ICUSTAYS.csv.gz",
        "d_items": "mimic-iii-carevue/D_ITEMS.csv.gz",
        "chartevents": "mimic-iii-carevue/CHARTEVENTS.csv.gz",
        "noteevents": "mimic-iii-carevue/NOTEEVENTS.csv.gz",
    },
}

# ---------------------------------------------------------------------------
# Column harmonization
# ---------------------------------------------------------------------------
# MIMIC-III ships ALL_CAPS column names and an ICD9-only diagnoses table
# (ICD9_CODE, no icd_version column). MIMIC-IV ships lower_snake_case and a
# mixed ICD9/ICD10 diagnoses table (icd_code + icd_version). Every rename
# below maps a source's raw column name onto the common internal name so
# the SQL in cohort.py is written exactly once and runs against both.
#
# Only columns actually used downstream need an entry. Anything not listed
# here is dropped when the normalized view is built (deliberately — this
# doubles as the first line of defense against accidentally carrying a
# leakage column like DEATHTIME or DOD past this stage; see BANNED_COLUMNS).
COLUMN_MAP = {
    "mimic3": {
        "patients": {
            "SUBJECT_ID": "subject_id",
            "GENDER": "gender",
            "DOB": "dob",
        },
        "admissions": {
            "SUBJECT_ID": "subject_id",
            "HADM_ID": "hadm_id",
            "ADMITTIME": "admittime",
            "DISCHTIME": "dischtime",
            "HOSPITAL_EXPIRE_FLAG": "hospital_expire_flag",
            # Internal use only, for window truncation in cohort.py's
            # build_first_icustay -- NEVER selected into the spine itself
            # (the spine SELECT lists columns explicitly, it never does
            # SELECT *, so adding this here doesn't risk it leaking as a
            # feature). See windowing.py for why this exists.
            "DEATHTIME": "deathtime",
        },
        "diagnoses_icd": {
            "SUBJECT_ID": "subject_id",
            "HADM_ID": "hadm_id",
            "SEQ_NUM": "seq_num",
            "ICD9_CODE": "icd_code",
        },
        "icustays": {
            "SUBJECT_ID": "subject_id",
            "HADM_ID": "hadm_id",
            "ICUSTAY_ID": "stay_id",
            "INTIME": "icu_intime",
            "OUTTIME": "icu_outtime",
        },
        "d_items": {
            "ITEMID": "itemid",
            "LABEL": "label",
        },
        "chartevents": {
            "SUBJECT_ID": "subject_id",
            "HADM_ID": "hadm_id",
            "ITEMID": "itemid",
            "CHARTTIME": "charttime",
            "VALUENUM": "valuenum",
            # CareVue-era clinician-flagged bad readings -- MIMIC-IV has no
            # equivalent column, so this filter is mimic3-only (see vitals.py).
            "ERROR": "error",
        },
        "d_icd_diagnoses": {
            "ICD9_CODE": "icd_code",
            "LONG_TITLE": "long_title",
        },
        "procedures_icd": {
            "SUBJECT_ID": "subject_id",
            "HADM_ID": "hadm_id",
            "SEQ_NUM": "seq_num",
            "ICD9_CODE": "icd_code",
        },
        "d_icd_procedures": {
            "ICD9_CODE": "icd_code",
            "LONG_TITLE": "long_title",
        },
        "labevents": {
            "SUBJECT_ID": "subject_id",
            "HADM_ID": "hadm_id",
            "ITEMID": "itemid",
            "CHARTTIME": "charttime",
            "VALUENUM": "valuenum",
        },
        "d_labitems": {
            "ITEMID": "itemid",
            "LABEL": "label",
        },
        "noteevents": {
            "SUBJECT_ID": "subject_id",
            "HADM_ID": "hadm_id",
            "CHARTDATE": "chartdate",
            "CHARTTIME": "charttime",
            "CATEGORY": "category",
            # Flags a note as voided/superseded -- excluded in notes.py,
            # the same "clinician-flagged bad entry" pattern as
            # chartevents.ERROR.
            "ISERROR": "iserror",
            "TEXT": "text",
        },
    },
    "mimic4": {
        "patients": {
            "subject_id": "subject_id",
            "gender": "gender",
            "anchor_age": "anchor_age",
            "anchor_year": "anchor_year",
        },
        "admissions": {
            "subject_id": "subject_id",
            "hadm_id": "hadm_id",
            "admittime": "admittime",
            "dischtime": "dischtime",
            "hospital_expire_flag": "hospital_expire_flag",
            "deathtime": "deathtime",
        },
        "diagnoses_icd": {
            "subject_id": "subject_id",
            "hadm_id": "hadm_id",
            "seq_num": "seq_num",
            "icd_code": "icd_code",
            "icd_version": "icd_version",
        },
        "icustays": {
            "subject_id": "subject_id",
            "hadm_id": "hadm_id",
            "stay_id": "stay_id",
            "intime": "icu_intime",
            "outtime": "icu_outtime",
        },
        "d_items": {
            "itemid": "itemid",
            "label": "label",
        },
        "chartevents": {
            "subject_id": "subject_id",
            "hadm_id": "hadm_id",
            "itemid": "itemid",
            "charttime": "charttime",
            "valuenum": "valuenum",
        },
        "d_icd_diagnoses": {
            "icd_code": "icd_code",
            "icd_version": "icd_version",
            "long_title": "long_title",
        },
        "procedures_icd": {
            "subject_id": "subject_id",
            "hadm_id": "hadm_id",
            "seq_num": "seq_num",
            "icd_code": "icd_code",
            "icd_version": "icd_version",
        },
        "d_icd_procedures": {
            "icd_code": "icd_code",
            "icd_version": "icd_version",
            "long_title": "long_title",
        },
        "labevents": {
            "subject_id": "subject_id",
            "hadm_id": "hadm_id",
            "itemid": "itemid",
            "charttime": "charttime",
            "valuenum": "valuenum",
        },
        "d_labitems": {
            "itemid": "itemid",
            "label": "label",
        },
        "radiology": {
            "subject_id": "subject_id",
            "hadm_id": "hadm_id",
            "charttime": "charttime",
            "text": "text",
        },
    },
}

# ---------------------------------------------------------------------------
# Cohort definition
# ---------------------------------------------------------------------------
MIN_AGE = 18
RESTRICT_TO_ICU = True  # inner-join icustays instead of leaving vitals mostly imputed for ~60% of rows

# ICD-9 circulatory-system chapter is 390-459; ICD-10 equivalent is I00-I99.
CARDIAC_ICD9_PREFIXES = tuple(str(p) for p in range(39, 46))  # '39','40',...,'45'
CARDIAC_ICD10_PREFIX = "I"

# MIMIC-III only ever used ICD-9 for diagnoses (no icd_version column exists),
# so every mimic3 diagnosis row is implicitly version 9.
MIMIC3_IMPLICIT_ICD_VERSION = 9

# ICD-9-CM procedure volume's "Operations on the Cardiovascular System"
# chapter is 35-39; the ICD-10-PCS equivalent is section "0" (Medical/
# Surgical) + body system "2" (Heart and Great Vessels), i.e. codes
# starting "02". This is less rigorously verified than the diagnosis
# ranges above -- procedures.py prints a sample of matched procedure
# descriptions so you can eyeball-confirm this before trusting
# cardiovascular_procedure_count, the same "verify before trusting"
# pattern as vitals.py's itemid check. Named "cardiovascular" rather
# than "cardiac" deliberately -- eyeballing the real matched samples
# showed this range also catches peripheral/abdominal vessel procedures,
# not just the heart, so the column name says what it actually measures.
CARDIAC_PROCEDURE_ICD9_PREFIXES = ("35", "36", "37", "38", "39")
CARDIAC_PROCEDURE_ICD10_PREFIX = "02"

# Diagnosis codes EXCLUDED from every diagnosis feature (diagnosis_count,
# cardiac_diagnosis_count, primary_diagnosis, all_diagnoses_text) by
# diagnoses.py. They record a care decision or the death itself rather than
# the patient's clinical state, and are typically assigned at or after
# discharge -- near-direct proxies for the outcome. Pre-publication audit
# (89,645 admissions, 12.9% mortality): "Do not resuscitate" on 13.1% of
# admissions and 46.4% of deaths; "Encounter for palliative care" on ~8% of
# admissions with ~69% mortality; "Brain death" 97% mortality.
# Deliberately KEPT: clinical events and interventions (cardiac arrest, CPR,
# anoxic brain damage, ECMO, dialysis). They are genuine in-stay
# complications -- exactly the whole-stay information the retrospective
# setting includes by design. Codes are stored without dots, as in MIMIC.
# Cohort membership is unaffected: none of these is a circulatory code.
OUTCOME_PROXY_DIAGNOSIS_CODES = {
    9: ("V4986", "V667", "34882"),   # DNR status; encounter for palliative care; brain death
    10: ("Z66", "Z515", "G9382"),    # do not resuscitate; encounter for palliative care; brain death
}
# ICD-10 codes whose title itself states that the patient died, matched as SQL
# LIKE patterns on the 7-character code: traumatic brain injury codes S06.xx7 /
# S06.xx8 ("...with death due to brain injury / due to other cause prior to
# regaining consciousness"). Found in the post-exclusion review (~60 admissions).
OUTCOME_PROXY_ICD10_LIKE_PATTERNS = ("S06__7_", "S06__8_")

# ---------------------------------------------------------------------------
# Vitals extraction
# ---------------------------------------------------------------------------
# Fixed early window from ICU admission, not the whole stay. Averaging over
# the entire hospitalization bakes a dying patient's terminal deterioration
# into their "average" vitals, making this closer to retrospective
# classification than genuine early-risk prediction -- see the earlier
# pipeline audit. 24h is a starting point; treat it as a knob, not a given.
WINDOW_HOURS = 24

# itemids differ COMPLETELY between MIMIC-III's CareVue system (which is
# what the whole CareVue subset is) and MIMIC-IV's MetaVision system.
# Reusing one source's itemids against the other silently reproduces the
# "everything imputed" bug from the original pipeline, just for a new
# reason -- see vitals.py's verify_itemids(), which prints the D_ITEMS
# label for every id below so a wrong one is visible immediately rather
# than discovered as suspiciously-high missingness three stages later.
#
# HR's CareVue/MetaVision split (211 vs 220045) is directly confirmed by
# published MIMIC tooling docs. The BP/SpO2/temp CareVue itemids below are
# the commonly-cited ones from MIMIC-III benchmark literature, but treat
# them as "needs your own confirmation," not gospel -- that's exactly what
# verify_itemids() is for. Multiple itemids per vital (e.g. arterial-line
# BP alongside NBP-cuff BP) are pooled together, not chosen preferentially.
VITAL_ITEMIDS = {
    "mimic3": {
        "heart_rate": [211],
        "sbp": [51, 455, 6701],
        "dbp": [8368, 8441, 8555],
        "spo2": [646],
        "temp_f": [678],
        "temp_c": [676],
    },
    "mimic4": {
        "heart_rate": [220045],
        "sbp": [220050, 220179],
        "dbp": [220051, 220180],
        "spo2": [220277],
        "temp_f": [223761],
        "temp_c": [223762],
    },
}

# Readings outside these ranges are DROPPED (treated as missing), not
# clipped to the boundary -- a value this far outside physiological range
# is almost always a data-entry artifact, and clipping would still let it
# distort the mean toward the boundary. This is the direct fix for the
# 5,509 mmHg diastolic BP / 147% SpO2 outliers found in the original data.
VITAL_PLAUSIBLE_RANGES = {
    "heart_rate": (20, 300),
    "sbp": (40, 300),
    "dbp": (20, 200),
    "spo2": (50, 100),
    "temp_f": (80, 110),
}

# ---------------------------------------------------------------------------
# Labs extraction
# ---------------------------------------------------------------------------
# Unlike chartevents, LABEVENTS draws from the hospital's core laboratory
# system, not the ICU bedside-monitor vendor (CareVue/MetaVision) that
# split the vitals itemids -- so lab itemids are commonly reported as
# staying consistent between MIMIC-III and MIMIC-IV. Still written
# per-source (not shared) on the same "probably true, verify anyway"
# principle as VITAL_ITEMIDS: if labs.py's verify_itemids() check ever
# turns up a mismatch for one source, fixing it is a one-line change here,
# not a restructuring.
#
# This is a deliberately compact, clinically-recognizable panel -- general
# chemistry/hematology plus two cardiac-specific markers (troponin, and a
# heart-failure-relevant electrolyte/renal panel) -- not an exhaustive lab
# set. Expand it the same way: add the itemid, then check verify_itemids()
# prints the label you expect before trusting it.
LAB_ITEMIDS = {
    "mimic3": {
        "creatinine": [50912],
        "bun": [51006],
        "sodium": [50983],
        "potassium": [50971],
        "glucose": [50931],
        "hemoglobin": [51222],
        "wbc": [51301],
        "platelet": [51265],
        "troponin_t": [51003],
        "lactate": [50813],
        "inr": [51237],
    },
    "mimic4": {
        "creatinine": [50912],
        "bun": [51006],
        "sodium": [50983],
        "potassium": [50971],
        "glucose": [50931],
        "hemoglobin": [51222],
        "wbc": [51301],
        "platelet": [51265],
        "troponin_t": [51003],
        "lactate": [50813],
        "inr": [51237],
    },
}

# Same "drop, don't clip" principle as VITAL_PLAUSIBLE_RANGES -- a value
# this far outside range is almost always a unit error or transcription
# artifact, not a real (if extreme) patient value.
LAB_PLAUSIBLE_RANGES = {
    "creatinine": (0.1, 20),      # mg/dL
    "bun": (1, 200),               # mg/dL
    "sodium": (100, 180),          # mEq/L
    "potassium": (1.5, 10),        # mEq/L
    "glucose": (10, 1000),         # mg/dL
    "hemoglobin": (2, 20),         # g/dL
    "wbc": (0.1, 100),             # K/uL
    "platelet": (1, 1500),         # K/uL
    "troponin_t": (0, 50),         # ng/mL
    "lactate": (0.1, 30),          # mmol/L
    "inr": (0.5, 15),              # unitless
}

# ---------------------------------------------------------------------------
# Notes extraction
# ---------------------------------------------------------------------------
# Only mimic3's NOTEEVENTS has a CATEGORY column to filter on (mimic4's
# radiology.csv.gz is, definitionally, already all one category). Excluded
# here by category, in addition to the window filter -- see the comment on
# RAW_FILES["mimic4"]["radiology"] above for why both defenses matter.
NOTE_EXCLUDED_CATEGORIES = {"Discharge summary"}

# MIMIC note text contains de-identification placeholders like
# "[**Hospital1 18242**]" or "[**2151-1-1**]" -- pure anonymization
# artifacts, not clinical content. Stripping them is a deterministic
# content-hygiene step (unlike TF-IDF vocabulary fitting, it doesn't
# require fold-specific data), done here rather than in split.py so every
# consumer of notes_text gets already-cleaned text.
DEID_PLACEHOLDER_PATTERN = r"\[\*\*.*?\*\*\]"

# ---------------------------------------------------------------------------
# Modeling / split
# ---------------------------------------------------------------------------
N_SPLITS = 5
RANDOM_STATE = 42

# Whether source_db (mimic3 vs mimic4) is itself included as a model
# feature. Including it explicitly is more transparent than letting the
# model infer database identity implicitly through some other back door --
# but if it turns out to be a strong predictor, that's very likely
# era-of-medicine or coding-practice signal, not real clinical signal.
# Worth checking feature importance for explicitly rather than assuming
# either way -- a knob, not a given. Try both.
INCLUDE_SOURCE_DB_FEATURE = True

# Diagnosis and procedure codes are finalized at or after discharge and
# reflect the ENTIRE admission's course (including complications that only
# emerged later), not just what was knowable early -- a form of circularity
# inherent to EHR-coded features, flagged in the pipeline write-up's Known
# Limitations. This flag does NOT affect cohort membership: cohort.py's
# ICD-range matching (which admissions count as "cardiac" at all) reads
# diagnoses_icd directly and never goes through this flag or through
# diagnoses.py/procedures.py's feature-extraction output. diagnoses.py and
# procedures.py still run and still compute/store these columns in the
# checkpoints either way -- this flag only controls whether
# numeric_feature_columns()/text_feature_columns() in split.py (and
# therefore export_dataset.py's CSV and anything that imports those
# functions, including the modeling notebook) expose them as model
# features. Set to False to build a comparison version with them excluded;
# export_dataset.py names its output file differently in each case
# specifically so both versions can exist side by side for comparison.
INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES = True

DIAGNOSIS_PROCEDURE_NUMERIC_COLUMNS = [
    "diagnosis_count", "cardiac_diagnosis_count",
    "procedure_count", "cardiovascular_procedure_count",
]
DIAGNOSIS_PROCEDURE_TEXT_COLUMNS = ["all_diagnoses_text", "all_procedures_text"]

CATEGORICAL_FEATURE_COLUMNS = ["gender"]  # source_db appended in split.py if the flag above is set

TEXT_FEATURE_COLUMNS = ["all_diagnoses_text", "all_procedures_text", "notes_text"]
TFIDF_MAX_FEATURES = 50  # per text column, fit fresh on each fold's training data

# Applied ONLY to notes_text's TF-IDF, not the diagnosis/procedure text
# columns -- see split.py's build_preprocessor() for why: diagnosis/
# procedure text comes from ICD long_title strings (a fixed clinical
# taxonomy), where "death" can be part of a legitimate diagnosis NAME
# (e.g. "sudden cardiac death"), not a leaked outcome narration. notes_text
# is the only free-narrative text source, and it's already architecturally
# restricted to in-window radiology reports (see notes.py) -- this
# stopword list is defense-in-depth on top of that restriction, not the
# primary defense.
NOTES_TFIDF_STOPWORDS = [
    "expired", "deceased", "death", "died", "dying",
    "pronounced", "hospice", "comfort", "mortality",
    "cmo", "withdraw",
]

# Identifiers, timestamps, and audit-only text -- never fed to a model
# even though they're useful in the checkpoint for debugging. Note there
# is deliberately no length-of-stay-style feature anywhere in this
# pipeline (dischtime is excluded here for exactly that reason) -- LOS is
# a classic mortality-prediction leakage vector (a very short stay can
# mean either rapid recovery or rapid death), so don't add one without
# thinking hard about what it would actually encode.
NON_FEATURE_COLUMNS = {
    "source_db", "subject_id", "hadm_id", "admission_key",
    "admittime", "dischtime", "icu_intime", "icu_outtime", "stay_id",
    "primary_diagnosis", "primary_procedure",
}

# ---------------------------------------------------------------------------
# Label-leakage guardrail
# ---------------------------------------------------------------------------
# hospital_expire_flag is the ONLY acceptable target. Never derive a label
# from dod (all-cause, any-time mortality) — see the earlier audit finding.
TARGET_COLUMN = "hospital_expire_flag"

BANNED_COLUMNS = {
    "dod", "dod_hosp", "dod_ssn",
    "deathtime",
    "survival_days",
    "is_deceased",  # the buggy dod-derived label from the original pipeline
}
