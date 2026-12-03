# ICU cardiac mortality prediction: calibrated late fusion of structured data and clinical notes

Code for the paper *Calibrated, explainable late fusion of structured data and clinical notes for ICU cardiac
mortality prediction: development and temporal validation*.

The model predicts in-hospital mortality for adult ICU patients with a cardiovascular diagnosis, using MIMIC-III
(CareVue) and MIMIC-IV. It is a late-fusion ensemble of two branches, calibrated per branch at patient level and
blended with a learned weight:

- **Branch A:** LightGBM on tabular features and TF-IDF text.
- **Branch B:** an FT-Transformer on tabular features and ClinicalBERT embeddings of the full notes.

The ensemble is compared with tuned baselines under patient-grouped cross-validation and a locked temporal split,
and explained at three levels.

Every analysis runs in two **settings**:

| Setting | Inputs | Notebooks |
|---|---|---|
| Retrospective | everything, including discharge diagnosis and procedure codes | `*_retro.ipynb` |
| Early prediction | first 24 h of the ICU stay only, no codes | `*_early.ipynb` |

---

## 1. Data access: read this first

The data are **not** in this repository and must never be added to it.

- Everyone who runs the code needs their own **PhysioNet credentialed access**: CITI training and the signed data
  use agreement for each of these datasets.
  - [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/)
  - [MIMIC-IV-Note v2.2](https://physionet.org/content/mimic-iv-note/2.2/)
  - [MIMIC-III Clinical Database CareVue subset v1.4](https://physionet.org/content/mimic3-carevue/1.4/)
- Download the data yourself and build every derived file yourself.
  - Do not share raw files, dataset CSVs, checkpoints, embeddings, model files or prediction files with anyone.
    That includes other credentialed group members: each of these files contains patient-level data.
- Notebooks can print admission IDs (for example, in the case studies). **Clear all outputs before committing**
  (see Section 7).
- Only aggregate results (metrics, figures, summary tables) may be shared.

---

## 2. Folder layout

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── pipeline/                         # cohort and feature building; config.py lives here
│   ├── main.py                       # runs every stage in order (Section 5, step 1)
│   ├── config.py                     # paths, cohort definition, feature lists
│   ├── cohort.py, vitals.py, diagnoses.py, procedures.py, labs.py, notes.py
│   ├── export_dataset.py             # writes dataset.csv / dataset_no_diag_proc.csv
│   ├── split.py                      # quick cross-validation check of the exported features
│   └── checks.py
├── notebooks/
│   ├── 01_embeddings_clinicalbert.ipynb
│   ├── 02_baselines_retro.ipynb
│   ├── 02_baselines_early.ipynb
│   ├── 03_ensemble_xai_retro.ipynb
│   ├── 03_ensemble_xai_early.ipynb
│   └── extra/
│       └── cells_C2_C3_chunked_notes__ENSEMBLE_notebook.py   # full notes vs truncation (Section 4.2)
├── analyses/
│   └── table1_demographics.py        # Table 1 age and sex rows (CPU, offline)
└── results/                          # aggregate outputs only (figures, summary tables)
```

The notebooks find the pipeline through the relative path `../pipeline`. To keep the code somewhere else, set the
`PIPELINE_DIR` environment variable.

### Files the code creates (all MIMIC-derived; all git-ignored)

Every folder below is created automatically the first time the step that writes it runs.

| Location (inside `pipeline/`) | Written by | Contents |
|---|---|---|
| `mimic.duckdb` | pipeline | DuckDB database over the raw files |
| `checkpoints/` | pipeline | stage checkpoints, including `06_cohort_with_notes.parquet` |
| `dataset.csv`, `dataset_no_diag_proc.csv` | `export_dataset.py` | model input tables (retrospective, early) |
| `checkpoints/embeddings/` | `01_embeddings_clinicalbert` | ClinicalBERT embeddings and their row keys |
| `xai_checkpoints_retro/`, `xai_checkpoints_early/` | `03_ensemble_xai_*` | fold assignment, trained models, out-of-fold predictions, explanations, `temporal_validation/` |
| `baseline_checkpoints_retro/`, `baseline_checkpoints_early/` | `02_baselines_*` | baseline out-of-fold predictions, bootstrap caches, `temporal_validation/` |

---

## 3. Setup

**Python 3.13** (the version used on Colab). Install the pinned packages:

```bash
pip install -r requirements.txt
```

`requirements.txt` lists the package versions in the Google Colab environment at the time of release
(December 2026). To run the notebooks locally you also need Jupyter (`pip install jupyter`); Colab already has it.

**Point the code at your data.** Set these two environment variables; `config.py` reads them:

```bash
export MIMIC_DATA_ROOT=/path/to/your/mimic        # folder holding the raw files, laid out as below
export MIMIC_DUCKDB_PATH=/path/to/mimic.duckdb    # optional; default is pipeline/mimic.duckdb
```

Keep the raw data **outside** the repository. If `MIMIC_DATA_ROOT` is not set, the default is `pipeline/data/`.
Expected layout under `MIMIC_DATA_ROOT`:

```
mimic-iv/hosp/      patients, admissions, diagnoses_icd, d_icd_diagnoses, procedures_icd,
                    d_icd_procedures, labevents, d_labitems          (.csv.gz)
mimic-iv/icu/       icustays, d_items, chartevents                   (.csv.gz)
mimic-iv/note/      radiology.csv.gz      (MIMIC-IV-Note; discharge summaries are never read)
mimic-iii-carevue/  PATIENTS, ADMISSIONS, DIAGNOSES_ICD, D_ICD_DIAGNOSES, PROCEDURES_ICD,
                    D_ICD_PROCEDURES, LABEVENTS, D_LABITEMS, ICUSTAYS, D_ITEMS,
                    CHARTEVENTS, NOTEEVENTS                          (.csv.gz)
```

**Hardware:**
- A CUDA GPU is needed for the embeddings notebook and for the GPU-marked parts of the ensemble notebooks:
  FT-Transformer training, Gradient SHAP, LIME-text and temporal-validation training (TV-2).
- The baselines, the pipeline and the Table 1 script run on CPU.

**Google Colab:** the notebooks also run on Colab. Mount Drive and point `PIPELINE_DIR` at the project's pipeline
folder there. Cell 1 of each notebook shows the two lines to uncomment.

---

## 4. Prediction settings

Each notebook has its setting **fixed in Cell 1** (`SETTING = "retrospective"` or `"early"`).
- The notebooks never read the setting from `config.py`, so nothing needs flipping between runs.
- The flag `INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES` in `config.py` is used only by the pipeline scripts. Its one job
  is to choose which dataset CSV `export_dataset.py` writes (Section 5, step 1).

---

## 5. Run order

Run the steps in this order, the first time for each setting. Two of the steps go back and forth between the
baseline and ensemble notebooks, because each one uses the other's results.

**1. Pipeline: build the cohort and export both datasets** (CPU)

`main.py` runs the pipeline stages in order: cohort → vitals → diagnoses → procedures → labs → notes → export →
split. To see each stage and the checkpoint it writes:

```bash
cd pipeline
python main.py --list
```

First set `INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES = True` in `config.py`, then run every stage:

```bash
python main.py                      # -> checkpoints/ (up to 06_cohort_with_notes.parquet) and dataset.csv (retrospective)
```

The last stage, `split`, runs a quick cross-validation check of the exported features. The paper's results come
from the notebooks (Section 6), not from this check.

Then set `INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES = False` and export the early-prediction dataset from the same
checkpoints:

```bash
python main.py --only export        # -> dataset_no_diag_proc.csv (early prediction)
```

If a stage fails or is interrupted, fix the cause and resume with `python main.py --from <stage>`; the earlier
checkpoints are reused. Every stage can also be run on its own (for example `python vitals.py`). `main.py` does
not delete the DuckDB file or `checkpoints/` first: for a clean rebuild from the raw files, delete them yourself.

**2. `01_embeddings_clinicalbert.ipynb`** (GPU, once for both settings). Run all cells. This writes the truncated
(`__v2`) and chunked (`__v2chunk`) ClinicalBERT embeddings to `checkpoints/embeddings/`.

**3. `03_ensemble_xai_<setting>.ipynb`, setup and training.** Run Cell 1 → Cell 2 → checkpoint utilities → Cell 3 →
Cell 4 → Cell 5 → Cells 6–7c.
- The setup cells create the **shared fold assignment** (`xai_checkpoints_<setting>/fold_assignment.csv`), which
  the baseline notebook needs.
- The explainability parts (Explainability Suite, Ensemble level) and the pre-publication checks P1–P3 can be run
  any time after Cell 5.

**4. `02_baselines_<setting>.ipynb`, cross-validation** (CPU). Run Cell 1 → Cell 2 → checkpoint utilities →
`%pip install catboost` → Cells 4–7. The baselines use the ensemble's fold assignment, so both notebooks are
evaluated on identical folds.

**5. `03_ensemble_xai_<setting>.ipynb`, comparisons and temporal validation.**
- "Ensemble vs. the strongest classic baselines" and "Calibration: ensemble vs strongest baselines" read the
  baseline predictions from step 4.
- Then run the sensitivity analyses (final calibration step, FT-Transformer ablation).
- Then run TV-1 → TV-2 (GPU) → TV-3.
- TV-1 reads `mimic-iv/hosp/patients.csv.gz` from `MIMIC_DATA_ROOT`.

**6. `02_baselines_<setting>.ipynb`, temporal validation.** Run the last cell. It needs the ensemble's TV-2 results
from step 5.

**7. `analyses/table1_demographics.py`** (CPU, any time after step 1):

```bash
python analyses/table1_demographics.py pipeline/checkpoints/06_cohort_with_notes.parquet
```

It prints age and sex by database for Table 1 and checks the cohort counts against the paper.

### Resuming and recomputing
- Every expensive step saves its work as it goes, per fold, seed or patient. After an interruption, re-run the
  same cells: finished units are loaded, not recomputed. In a new session, re-run the setup cells (Cell 1 →
  checkpoint utilities) before jumping to a later part.
- To force a step to recompute, delete its files from that notebook's checkpoint folder and re-run the cell.

---

## 6. Where the paper's results come from

Numbering follows the submitted manuscript (main text) and its supplementary material (S).

| Paper | Source |
|---|---|
| Table 1 (age, sex) | `analyses/table1_demographics.py` |
| Supplementary Tables S1 and S3 (input variables, calendar periods) | `pipeline/config.py`; ensemble TV-1 |
| 4.1 Discrimination (Tables 2–3; Supplementary Tables S4–S6) | ensemble Cells 5–7c; baseline Cells 4–7; "Ensemble vs. the strongest classic baselines" |
| 4.2 Effect of reading full notes (Supplementary Table S7) | `notebooks/extra/cells_C2_C3_chunked_notes__ENSEMBLE_notebook.py` (see below) |
| 4.3 Calibration (Table 4; Supplementary Figure S1, Supplementary Table S8) | ensemble Cell 7b, "Calibration: ensemble vs strongest baselines", final-calibration-step sensitivity analysis |
| 4.4 Temporal validation (Table 5; Supplementary Tables S9–S11, Supplementary Figure S2) | ensemble TV-1 to TV-3; baseline temporal-validation cell |
| 4.5 Explanations (Figure 3; Supplementary Tables S12–S14) | ensemble Explainability Suite and Ensemble-level cells |
| 4.6 Sensitivity analyses (Supplementary Tables S15–S16) | ensemble Cell 7c (admission level); FT-Transformer ablation cells |

The reported model reads the full notes (chunked embeddings, `__v2chunk`), and every result above comes from it.
The one exception is Section 4.2 and Supplementary Table S7, which compare it with a second FT-Transformer trained on
truncated notes (`__v2`). That comparison was run with separate cells, kept in
`notebooks/extra/cells_C2_C3_chunked_notes__ENSEMBLE_notebook.py`, not in the main notebooks; the note at the top
of that file explains what would need to change to rerun it. Do not recreate it by
switching `EMBED_VERSION` to `"__v2"` in the ensemble notebook: the checkpoint folder already holds the chunked
models, so the notebook would load those instead of training on truncated notes.

---|---|
| Table 1 (age, sex) | `analyses/table1_demographics.py` |
| 5.1 Discrimination (Tables 4–5, S2–S4) | ensemble Cells 5–7c; baseline Cells 4–7; "Ensemble vs. the strongest classic baselines" |
| 5.3 Calibration (Table 6, Figure 3, S6) | ensemble Cell 7b, "Calibration: ensemble vs strongest baselines", final-calibration-step sensitivity analysis |
| 5.4 Temporal validation (Tables 7–8, Figure 4, S7) | ensemble TV-1 to TV-3; baseline temporal-validation cell |
| 5.5 Explainability (Table 9, Figure 5, S8–S9) | ensemble Explainability Suite and Ensemble-level cells |
| 5.6 Sensitivity analyses (S10–S11) | ensemble Cell 7c (admission level); FT-Transformer ablation cells |

The reported model reads the full notes (chunked embeddings, `__v2chunk`), and every result above comes from it.
The one exception is Section 5.2 and Table S5, which compare it with a second FT-Transformer trained on truncated
notes (`__v2`). That comparison was run with separate cells (`cells_C2_C3_chunked_notes__ENSEMBLE_notebook.py`)
that are not part of these notebooks. Do not recreate it by switching `EMBED_VERSION` to `"__v2"` in the ensemble
notebook: the checkpoint folder already holds the chunked models, so the notebook would load those instead of
training on truncated notes.

---

## 7. Keeping data out of git

`.gitignore` (create it **before** the first commit):

```
# MIMIC data and anything derived from it: never commit
data/
*checkpoints*/
embeddings/
*.duckdb
*.parquet
*.csv
*.csv.gz
*.gz
*.npy
*.npz
*.pkl
*.pickle
*.joblib
*.pt
*.pth
*.bin
*.safetensors
*.h5
*.cbm
*.zip
!results/**/*.csv

# manuscript drafts stay out of the public repository
paper/

# local and editor files
.ipynb_checkpoints/
__pycache__/
.env
.DS_Store
```

Strip notebook outputs automatically on every commit:

```bash
pip install nbstripout
nbstripout --install        # run once inside the repository
```

Before each push, check `git status`. Nothing from `pipeline/` other than `.py` files should be listed.

Aggregate files in `results/` are fine to commit, but never a file that shows patient-level rows, admission or
patient IDs, or note text: for example out-of-fold predictions, per-admission SHAP values, or word-level LIME plots
of a patient's note.

---

## 8. License and citation

The code is released under the MIT License (see `LICENSE`). The MIMIC data are not covered by this license: they
remain under the PhysioNet Credentialed Health Data License and its data use agreement.

If you use this code, please cite the paper: *Calibrated, explainable late fusion of structured data and clinical
notes for ICU cardiac mortality prediction: development and temporal validation* (citation details will be added on
publication).
