# ==========================================================================================
# RECORD OF THE CELLS USED FOR SECTION 4.2 AND SUPPLEMENTARY TABLE S7 (full notes vs truncation)
#
# These cells were run in an earlier version of the ensemble notebook, whose main FT-Transformer
# read truncated notes (EMBED_VERSION = "__v2"):
#   - C-2 is the truncation diagnostic on that model (Supplementary Table S7a);
#   - C-3 trains the chunk-and-pool FT-Transformer (__v2chunk) and compares the two
#     (Supplementary Table S7b).
# C-1, which writes the token counts and both sets of embeddings, is part of
# notebooks/01_embeddings_clinicalbert.ipynb.
#
# They are kept as a record and will not reproduce the comparison unchanged in the shared notebooks:
#   - the shared notebooks' main model already uses the chunked embeddings (__v2chunk), so the
#     truncated model would have to be trained separately, in its own checkpoint folder;
#   - the baseline results now live in baseline_checkpoints_<setting>/ (BASELINE_OOF_DIR in the
#     shared ensemble notebook), not in baseline_checkpoints/<setting>__<cohort>/ as below.
# ==========================================================================================


# ==========================================================================================
# Truncation diagnostic, Cell C-2 -- ENSEMBLE notebook, either setting (CPU, ~1 min)
# Run order: Cell 1 -> Cell 2 -> Checkpoint utilities -> Cell 5 (fusion) -> C-2
# Needs token_counts__v2.csv from part A of C-1 (it is written before any GPU work starts).
# ==========================================================================================
# Does the REPORTED model do worse for patients whose notes were cut at 512 tokens?
# Truncation is concentrated in MIMIC-III (long nursing notes), so the table is also split by
# database: a gap that only appears across databases is a database effect, not truncation.
# PR-AUC depends on mortality, so "PR-AUC / mortality" (lift over chance) is shown as well.
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

WINDOW = 510
N_BOOT = 1000
counts = pd.read_csv(EMBED_DIR / "token_counts__v2.csv").set_index("admission_key")
tok = counts.reindex(admission_keys(df).values)
assert not tok.isna().any().any(), "admissions missing from token_counts__v2.csv"

n_notes = tok["notes_text_tokens"].values
adm = pd.DataFrame({"g": make_patient_groups(df).values, "trunc": n_notes > WINDOW, "note": n_notes > 0})
pat = adm.groupby("g").agg(trunc=("trunc", "any"), note=("note", "any")).reindex(patient_grouped["patient_group"])
NOTE_GROUP = np.where(pat.trunc, "Notes truncated", np.where(pat.note, "Notes read in full", "No notes"))
SOURCE = patient_grouped["patient_group"].str.split(":").str[0].map({"mimic3": "MIMIC-III", "mimic4": "MIMIC-IV"}).values
y = np.asarray(y_true_final).astype(int)


def _ci(yv, pv, fn, seed=42):
    rng = np.random.default_rng(seed)
    v = [fn(yv[i], pv[i]) for i in (rng.integers(0, len(yv), len(yv)) for _ in range(N_BOOT)) if yv[i].min() != yv[i].max()]
    return np.percentile(v, [2.5, 97.5])


def _row(label, m):
    yv, pe = y[m], np.asarray(prob_ens_final)[m]
    if yv.min() == yv.max():
        return {"Group": label, "Patients": int(m.sum())}
    r, a = roc_auc_score(yv, pe), average_precision_score(yv, pe)
    (rl, rh), (al, ah) = _ci(yv, pe, roc_auc_score), _ci(yv, pe, average_precision_score)
    return {"Group": label, "Patients": int(m.sum()), "Mortality": f"{yv.mean():.3f}",
            "Ensemble ROC-AUC [95% CI]": f"{r:.4f} [{rl:.4f}–{rh:.4f}]",
            "Ensemble PR-AUC [95% CI]": f"{a:.4f} [{al:.4f}–{ah:.4f}]",
            "PR-AUC / mortality": f"{a / yv.mean():.2f}",
            "FT branch ROC-AUC": f"{roc_auc_score(yv, np.asarray(raw_dl)[m]):.4f}",
            "LightGBM branch ROC-AUC": f"{roc_auc_score(yv, np.asarray(raw_lgb)[m]):.4f}"}


groups_order = ["Notes truncated", "Notes read in full", "No notes"]
rows = [_row("All patients", np.ones(len(y), bool))]
rows += [_row(g, NOTE_GROUP == g) for g in groups_order]
for s in ["MIMIC-III", "MIMIC-IV"]:
    rows.append(_row(f"{s} (all)", SOURCE == s))
    rows += [_row(f"{s} — {g.lower()}", (SOURCE == s) & (NOTE_GROUP == g)) for g in groups_order]
diag_table = pd.DataFrame(rows).fillna("—")
setting = "retrospective" if config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES else "early"
pd.set_option("display.width", 250, "display.max_colwidth", 50)
print(f"Truncation diagnostic | {setting} | reported ensemble, patient level")
print(diag_table.to_string(index=False))
for col in ["notes_text", "all_diagnoses_text", "all_procedures_text"]:
    if col in text_feature_columns():
        n = tok[f"{col}_tokens"].values
        print(f"{col}: {np.mean(n > WINDOW):.1%} of admissions truncated "
              f"({np.mean(n[n > 0] > WINDOW):.1%} of those with text)")
diag_table.to_csv(ckpt_path(f"truncation_diagnostic__{setting}.csv"), index=False)


# ======================================== NEW CELL ========================================
# ==========================================================================================
# Chunked-notes FT-Transformer, Cell C-3 -- ENSEMBLE notebook, either setting (GPU, resumable)
# Run order: Cell 1 -> Cell 2 -> Checkpoint utilities -> Cell 4 -> Cell 5 -> C-2 -> C-3
# Needs {col}__v2chunk_embeddings.pt from C-1.
# ==========================================================================================
# Retrains ONLY the FT-Transformer branch, with the chunked (full-text) embeddings in place of
# the truncated ones. Everything else is the reported recipe: same frozen folds, inner split,
# scaling, architecture (d=32, h=4), focal loss, optimizer, schedule, early stopping, 3 seeds.
# The chunked branch is fused with the SAME LightGBM branch through the SAME Stage-2 folds,
# then compared with the reported ensemble. Nothing reported is modified.
#
# DECISION RULE (fixed before seeing the result): switch to chunked notes only if the chunked
# ensemble's PR-AUC is significantly higher than the reported ensemble's (paired bootstrap,
# 95% CI entirely above 0). Otherwise the reported model stands and this is a sensitivity
# analysis.
import copy, hashlib, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, f1_score

CHUNK_VERSION = "__v2chunk"
W_GRID = np.linspace(0.2, 0.6, 41)
N_BOOT_CI, N_BOOT_PAIRED, SEED = 1000, 10000, 42
setting = "retrospective" if config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES else "early"
for _c in ["notes_text"] + (["all_diagnoses_text", "all_procedures_text"] if config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES else []):
    assert (EMBED_DIR / f"{_c}{CHUNK_VERSION}_embeddings.pt").exists(), f"{_c}{CHUNK_VERSION}_embeddings.pt missing -- run C-1"


def _chunk_train(seed, train_ds, val_loader):
    """Cell 4's training loop, unchanged."""
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    model = build_dl_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = FocalLoss(gamma=2.0)
    best_val_loss, counter, best_w, stopped = float("inf"), 0, None, EPOCHS
    for epoch in range(EPOCHS):
        model.train()
        for num_x, cat_x, notes_x, diag_x, proc_x, yb in train_loader:
            num_x, cat_x, notes_x, diag_x, proc_x, yb = (t.to(device) for t in (num_x, cat_x, notes_x, diag_x, proc_x, yb))
            optimizer.zero_grad()
            loss = criterion(model(num_x, cat_x, notes_x, diag_x, proc_x), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for num_x, cat_x, notes_x, diag_x, proc_x, yb in val_loader:
                num_x, cat_x, notes_x, diag_x, proc_x, yb = (t.to(device) for t in (num_x, cat_x, notes_x, diag_x, proc_x, yb))
                val_loss += criterion(model(num_x, cat_x, notes_x, diag_x, proc_x), yb).item()
        val_loss /= len(val_loader)
        if val_loss < best_val_loss:
            best_val_loss, best_w, counter = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            counter += 1
        if counter >= PATIENCE:
            stopped = epoch + 1
            break
    model.load_state_dict(best_w)
    model.eval()
    return model, stopped


def _chunk_predict(model, loader):
    out = []
    with torch.no_grad():
        for num_x, cat_x, notes_x, diag_x, proc_x, _ in loader:
            num_x, cat_x, notes_x, diag_x, proc_x = (t.to(device) for t in (num_x, cat_x, notes_x, diag_x, proc_x))
            out.extend(torch.sigmoid(model(num_x, cat_x, notes_x, diag_x, proc_x)).cpu().numpy())
    return np.asarray(out)


def chunk_ft_fold(fold_idx, train_idx, test_idx):
    fold_ckpt = f"chunk_oof_dl_fold{fold_idx}.csv"
    if ckpt_exists(fold_ckpt):
        return load_df(fold_ckpt)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    t_pos, v_pos = next(gss.split(train_idx, groups=groups.iloc[train_idx].values))
    itr, iva = train_idx[t_pos], train_idx[v_pos]
    imputer, scaler = SimpleImputer(strategy="median"), StandardScaler()
    X_num_full = X_num_raw.copy()
    X_num_full[itr] = scaler.fit_transform(imputer.fit_transform(X_num_raw[itr]))
    X_num_full[iva] = scaler.transform(imputer.transform(X_num_raw[iva]))
    X_num_full[test_idx] = scaler.transform(imputer.transform(X_num_raw[test_idx]))
    inc = config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES
    train_ds = MIMICBertDataset(X_num_full, X_cat_raw, y_all, inc, EMBED_DIR, itr)
    val_loader = DataLoader(MIMICBertDataset(X_num_full, X_cat_raw, y_all, inc, EMBED_DIR, iva), batch_size=BATCH_SIZE)
    test_loader = DataLoader(MIMICBertDataset(X_num_full, X_cat_raw, y_all, inc, EMBED_DIR, test_idx), batch_size=BATCH_SIZE)
    probs = []
    for seed in SEEDS:
        name = f"chunk_dl_fold{fold_idx}_seed{seed}.pt"
        if ckpt_exists(name):
            model = build_dl_model()
            model.load_state_dict(torch.load(ckpt_path(name), map_location=device))
            model.eval()
            print(f"  fold {fold_idx} seed {seed}: loaded")
        else:
            t0 = time.time()
            model, stopped = _chunk_train(seed, train_ds, val_loader)
            torch.save(model.state_dict(), ckpt_path(name))
            print(f"  fold {fold_idx} seed {seed}: trained in {(time.time() - t0) / 60:.1f} min, stopped @ epoch {stopped}")
        probs.append(_chunk_predict(model, test_loader))
    part = pd.DataFrame({"patient_group": groups.iloc[test_idx].values, "y_true": y_all[test_idx],
                         "y_prob": np.mean(probs, axis=0), "fold": fold_idx})
    save_df(fold_ckpt, part)
    return part


# ---- 1. train the chunked FT-Transformer (embeddings swapped only inside this block) ----------
print(f"=== Chunked-notes FT-Transformer | {setting} | device {device} ===")
folds, groups = get_folds(df, config.N_SPLITS)
_saved_version, _saved_cache = EMBED_VERSION, dict(_EMBED_CACHE)
EMBED_VERSION = CHUNK_VERSION
_EMBED_CACHE.clear()
try:
    chunk_oof = pd.concat([chunk_ft_fold(k, tr, te) for k, (tr, te) in enumerate(folds)], ignore_index=True)
finally:
    EMBED_VERSION = _saved_version
    _EMBED_CACHE.clear()
    _EMBED_CACHE.update(_saved_cache)
print(f"Embeddings restored to {EMBED_VERSION}.")

# ---- 2. patient level + Stage 2 with the reported recipe and folds ---------------------------
y = np.asarray(y_true_final).astype(int)
pg = patient_grouped["patient_group"].values
cpat = chunk_oof.groupby("patient_group").agg(y_true=("y_true", "max"), y_prob=("y_prob", "mean")).loc[pg]
assert (cpat.y_true.values == y).all()
raw_dl_chunk = cpat.y_prob.values.astype(float)
p_lgb_raw, p_ens_rep = np.asarray(raw_lgb, float), np.asarray(prob_ens_final, float)
p_ens_chunk = np.full(len(y), np.nan)
w_chunk = []
for k, fc in fusion_calibrators.items():
    tr, va = fc["tr_idx"], fc["val_idx"]
    iso_l = IsotonicRegression(out_of_bounds="clip").fit(p_lgb_raw[tr], y[tr])
    iso_d = IsotonicRegression(out_of_bounds="clip").fit(raw_dl_chunk[tr], y[tr])
    cl, cd = iso_l.predict(p_lgb_raw[tr]), iso_d.predict(raw_dl_chunk[tr])
    best_pr, best_w = 0.0, W_GRID[0]
    for w in W_GRID:
        s = average_precision_score(y[tr], w * cd + (1 - w) * cl)
        if s > best_pr:
            best_pr, best_w = s, w
    w_chunk.append(best_w)
    p_ens_chunk[va] = best_w * iso_d.predict(raw_dl_chunk[va]) + (1 - best_w) * iso_l.predict(p_lgb_raw[va])
assert not np.isnan(p_ens_chunk).any()
print(f"Blend weight on the FT-Transformer: reported {np.mean([f['best_w'] for f in fusion_calibrators.values()]):.3f}"
      f" | chunked {np.mean(w_chunk):.3f}")

BASELINE_OOF_DIR = DRIVE_BASE_DIR / "baseline_checkpoints" / f"{setting}__{'excl_early_deaths' if EXCLUDE_EARLY_DEATHS else 'all_admissions'}"


def _baseline(slug):
    oof = pd.concat([pd.read_csv(BASELINE_OOF_DIR / f"oof__{slug}__fold{k}.csv") for k in range(len(folds))])
    p = oof.groupby("patient_group").agg({"y_true": "max", "y_prob": "mean"}).loc[pg]
    assert (p.y_true.values == y).all()
    return p.y_prob.values.astype(float)


p_xgb, p_cat = _baseline("XGBoost"), _baseline("CatBoost")

# ---- 3. table -----------------------------------------------------------------------------------
fold_ids = np.full(len(y), -1)
for k, fc in fusion_calibrators.items():
    fold_ids[fc["val_idx"]] = k


def _f1(p):
    pred = np.zeros(len(y), dtype=int)
    for k in np.unique(fold_ids):
        m = fold_ids == k
        pr, rc, th = precision_recall_curve(y[~m], p[~m])
        i = int(np.argmax(2 * pr * rc / (pr + rc + 1e-10)))
        pred[m] = (p[m] >= (th[i] if i < len(th) else 0.5)).astype(int)
    return f1_score(y, pred)


def _ci(p, fn, m=None):
    yy, pp = (y, p) if m is None else (y[m], p[m])
    rng = np.random.default_rng(SEED)
    v = [fn(yy[i], pp[i]) for i in (rng.integers(0, len(yy), len(yy)) for _ in range(N_BOOT_CI)) if yy[i].min() != yy[i].max()]
    return np.percentile(v, [2.5, 97.5])


models = {"FT-Transformer, truncated notes (reported)": np.asarray(raw_dl, float),
          "FT-Transformer, chunked notes": raw_dl_chunk,
          "Ensemble, truncated notes (reported)": p_ens_rep,
          "Ensemble, chunked notes": p_ens_chunk,
          "XGBoost": p_xgb, "CatBoost": p_cat}
rows = []
for name, p in models.items():
    (rl, rh), (al, ah) = _ci(p, roc_auc_score), _ci(p, average_precision_score)
    rows.append({"Model": name, "ROC-AUC [95% CI]": f"{roc_auc_score(y, p):.4f} [{rl:.4f}–{rh:.4f}]",
                 "PR-AUC [95% CI]": f"{average_precision_score(y, p):.4f} [{al:.4f}–{ah:.4f}]",
                 "F1 (cross-fitted)": f"{_f1(p):.4f}"})
pd.set_option("display.width", 230, "display.max_colwidth", 60)
print(f"\n{setting.capitalize()} setting, patient level (N = {len(y):,})")
print(pd.DataFrame(rows).to_string(index=False))


# ---- 4. paired bootstrap ------------------------------------------------------------------------
def _paired(p_a, p_b, fn, tag, m=None):
    yy, pa, pb = (y, p_a, p_b) if m is None else (y[m], p_a[m], p_b[m])
    key = hashlib.sha1(np.ascontiguousarray(pa).tobytes() + np.ascontiguousarray(pb).tobytes() + tag.encode()).hexdigest()[:16]
    cache = f"chunk_paired__{key}.joblib"
    if ckpt_exists(cache):
        return load_joblib(cache)
    rng = np.random.default_rng(SEED)
    v = []
    for _ in range(N_BOOT_PAIRED):
        i = rng.integers(0, len(yy), len(yy))
        if yy[i].min() != yy[i].max():
            v.append(fn(yy[i], pa[i]) - fn(yy[i], pb[i]))
    v = np.asarray(v)
    res = {"delta": fn(yy, pa) - fn(yy, pb), "lo": np.percentile(v, 2.5), "hi": np.percentile(v, 97.5),
           "p_two": float(min(1.0, 2 * min((v >= 0).mean(), (v <= 0).mean()))), "p_one": float((v <= 0).mean())}
    save_joblib(cache, res)
    return res


trunc_m = None
try:
    trunc_m = NOTE_GROUP == "Notes truncated"          # from C-2
except NameError:
    print("(C-2 not run in this session -- truncated-notes subgroup skipped)")
comparisons = [("Ensemble: chunked − reported", p_ens_chunk, p_ens_rep, None, "two"),
               ("FT branch: chunked − reported", raw_dl_chunk, np.asarray(raw_dl, float), None, "two"),
               ("Ensemble chunked − XGBoost", p_ens_chunk, p_xgb, None, "one"),
               ("Ensemble chunked − CatBoost", p_ens_chunk, p_cat, None, "one")]
if trunc_m is not None:
    comparisons += [("Truncated-notes patients — ensemble: chunked − reported", p_ens_chunk, p_ens_rep, trunc_m, "two"),
                    ("Truncated-notes patients — FT branch: chunked − reported", raw_dl_chunk, np.asarray(raw_dl, float), trunc_m, "two")]
prow = []
for label, pa, pb, m, side in comparisons:
    for metric, fn in [("PR-AUC", average_precision_score), ("ROC-AUC", roc_auc_score)]:
        r = _paired(pa, pb, fn, f"{label}|{metric}", m)
        pv = r["p_two"] if side == "two" else r["p_one"]
        prow.append({"Comparison": label, "Metric": metric, "Δ": f"{r['delta']:+.4f}",
                     "95% CI": f"[{r['lo']:+.4f}, {r['hi']:+.4f}]",
                     "p": ("<0.0001" if pv < 1e-4 else f"{pv:.4f}") + f" ({side}-sided)",
                     "Significant": "yes" if (r["lo"] > 0 or r["hi"] < 0) else "no"})
chunk_paired = pd.DataFrame(prow)
print(f"\nPaired bootstrap ({N_BOOT_PAIRED:,} resamples)")
print(chunk_paired.to_string(index=False))

dec = _paired(p_ens_chunk, p_ens_rep, average_precision_score, "Ensemble: chunked − reported|PR-AUC")
print("\nDECISION (pre-specified rule): "
      + ("chunked notes improve the ensemble's PR-AUC significantly -> switch to chunked notes."
         if dec["lo"] > 0 else
         f"no significant PR-AUC gain (Δ {dec['delta']:+.4f}, 95% CI [{dec['lo']:+.4f}, {dec['hi']:+.4f}]) "
         f"-> keep the reported model; report this as a sensitivity analysis."))
pd.DataFrame(rows).to_csv(ckpt_path(f"chunk_results__{setting}.csv"), index=False)
chunk_paired.to_csv(ckpt_path(f"chunk_paired__{setting}.csv"), index=False)
