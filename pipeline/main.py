"""
main.py — runs the full pipeline, stage by stage, in one command.

    python main.py                     # run every stage, start to finish
    python main.py --from labs         # resume from labs.py onward (earlier
                                        # checkpoints are reused as-is)
    python main.py --only vitals       # (re-)run just one stage
    python main.py --list              # show stage names and their checkpoints
    python main.py --n-splits 3        # forwarded to split.py's GroupKFold
    python main.py --compare-feature-sets
                                        # runs split.py's CV twice on the SAME
                                        # folds -- once with diagnosis/procedure
                                        # features, once without -- and prints
                                        # both side by side. Doesn't change
                                        # config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES
                                        # or export.py's output file; that flag
                                        # only controls what dataset.csv/
                                        # dataset_no_diag_proc.csv contain.

Every stage function is idempotent -- cohort.py/vitals.py/etc. all use
CREATE OR REPLACE for their DuckDB tables, and checkpoints are simply
overwritten -- so re-running from an earlier stage, or re-running a single
stage in isolation, is always safe. This is a convenience wrapper, not a
requirement: every stage still runs standalone exactly as before
(`python vitals.py`, etc.) if you'd rather iterate on one at a time.

This does NOT delete the DuckDB file (config.DUCKDB_PATH, by default
pipeline/mimic.duckdb) or checkpoints/ before running -- if you want a fully
clean rebuild from raw files, remove those yourself first.
"""


import argparse
import sys
import time

import config
import cohort
import diagnoses
import export_dataset
import labs
import notes
import procedures
import split
import vitals

# (stage_name, module, build_fn_name, output_checkpoint_or_None)
# split has no output checkpoint by default -- it's an evaluation step, not
# a feature-building one -- but main.py passes --save-results through to
# split.main()'s optional save_results_to argument if requested.
STAGES = [
    ("cohort", cohort, "build", cohort.OUTPUT_CHECKPOINT),
    ("vitals", vitals, "build_vitals", vitals.OUTPUT_CHECKPOINT),
    ("diagnoses", diagnoses, "build_diagnoses", diagnoses.OUTPUT_CHECKPOINT),
    ("procedures", procedures, "build_procedures", procedures.OUTPUT_CHECKPOINT),
    ("labs", labs, "build_labs", labs.OUTPUT_CHECKPOINT),
    ("notes", notes, "build_notes", notes.OUTPUT_CHECKPOINT),
    ("export", export_dataset, "build_export", export_dataset.OUTPUT_CSV),
    ("split", split, "main", None),
]
STAGE_NAMES = [s[0] for s in STAGES]


def _preflight_check(stage_index):
    """
    Before running STAGES[stage_index], confirm the previous stage's
    checkpoint actually exists (skipped for cohort, which reads raw MIMIC
    files instead of a checkpoint). Turns a confusing FileNotFoundError
    three frames deep inside pandas into one clear, actionable line.
    """
    if stage_index == 0:
        return
    prev_name, _, _, prev_checkpoint = STAGES[stage_index - 1]
    if prev_checkpoint is None:
        return
    path = config.CHECKPOINT_DIR / prev_checkpoint
    if not path.exists():
        stage_name = STAGES[stage_index][0]
        sys.exit(
            f"ERROR: '{stage_name}' needs {path}, which doesn't exist yet.\n"
            f"Run `python main.py --from {prev_name}` first, "
            f"or `python {prev_name}.py` directly."
        )


def run_stage(stage_index, fn_override=None, **kwargs):
    name, module, fn_name, _ = STAGES[stage_index]
    fn_name = fn_override or fn_name
    _preflight_check(stage_index)

    print(f"\n{'='*70}\n[{stage_index + 1}/{len(STAGES)}] {name}"
          + (f" (calling {fn_name}())" if fn_override else "") + f"\n{'='*70}")
    start = time.time()
    try:
        result = getattr(module, fn_name)(**kwargs)
    except Exception:
        print(f"\n!!! '{name}' FAILED after {time.time() - start:.1f}s !!!")
        raise
    print(f"--- {name} finished in {time.time() - start:.1f}s ---")
    return result


def run_pipeline(from_stage=None, only_stage=None, n_splits=None, save_results_to=None,
                  compare_feature_sets=False):
    if only_stage:
        indices = [STAGE_NAMES.index(only_stage)]
    elif from_stage:
        indices = list(range(STAGE_NAMES.index(from_stage), len(STAGES)))
    else:
        indices = list(range(len(STAGES)))

    overall_start = time.time()
    result = None
    for i in indices:
        stage_name = STAGES[i][0]
        # split.py is the only stage with extra kwargs to forward. Both
        # split.main() and split.compare_feature_sets() share the same
        # (n_splits, save_results_to) argument names, so the same kwargs
        # dict works for either -- only which function gets called differs.
        kwargs = {}
        fn_override = None
        if stage_name == "split":
            if n_splits is not None:
                kwargs["n_splits"] = n_splits
            if save_results_to is not None:
                kwargs["save_results_to"] = save_results_to
            if compare_feature_sets:
                fn_override = "compare_feature_sets"
        result = run_stage(i, fn_override=fn_override, **kwargs)

    print(f"\n{'='*70}\nPipeline finished in {time.time() - overall_start:.1f}s "
          f"({len(indices)} stage{'s' if len(indices) != 1 else ''} run)\n{'='*70}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Run the MIMIC cardiac-mortality pipeline.")
    parser.add_argument("--from", dest="from_stage", choices=STAGE_NAMES,
                         help="Resume from this stage onward (reuses earlier checkpoints).")
    parser.add_argument("--only", dest="only_stage", choices=STAGE_NAMES,
                         help="Run only this one stage.")
    parser.add_argument("--list", action="store_true", help="List stages and exit.")
    parser.add_argument("--n-splits", type=int, default=None,
                         help="Override config.N_SPLITS for the split stage.")
    parser.add_argument("--save-results", dest="save_results_to", default=None,
                         help="Path to save split.py's fold-level CV results. A single CSV file "
                              "path normally; a directory path if --compare-feature-sets is also "
                              "given (writes with_diag_proc.csv and without_diag_proc.csv inside it).")
    parser.add_argument("--compare-feature-sets", action="store_true",
                         help="Run split.py's CV twice on the same folds -- once with diagnosis/"
                              "procedure features, once without -- and print both side by side. "
                              "Does not change config.INCLUDE_DIAGNOSIS_PROCEDURE_FEATURES or "
                              "what export_dataset.py writes; this is purely an evaluation-time "
                              "comparison, run independently of which CSV variant you've exported.")
    args = parser.parse_args()

    if args.list:
        for i, (name, _, _, checkpoint) in enumerate(STAGES):
            ckpt_str = checkpoint or "(no checkpoint -- evaluation only)"
            print(f"  {i + 1}. {name:12s} -> {ckpt_str}")
        return

    if args.from_stage and args.only_stage:
        sys.exit("ERROR: use either --from or --only, not both.")

    run_pipeline(
        from_stage=args.from_stage,
        only_stage=args.only_stage,
        n_splits=args.n_splits,
        save_results_to=args.save_results_to,
        compare_feature_sets=args.compare_feature_sets,
    )


if __name__ == "__main__":
    main()
