"""
windowing.py — shared SQL fragment for restricting an event table
(chartevents, labevents, NOTEEVENTS/radiology, ...) to a fixed early
window from ICU admission, truncated at time of death for admissions
that die within it.

Used identically by vitals.py, labs.py, and notes.py so the window
definition -- and the reasoning behind it -- lives in exactly one place
rather than as separate copies that can drift apart.
"""

import config


def icu_window_join_and_filter(source, event_alias="c", icustay_alias="w"):
    """
    JOIN + WHERE fragment restricting `event_alias`.charttime to
    [icu_intime, effective_window_end), via the source's first-ICU-stay
    table (built by cohort.py's build_first_icustay).

    effective_window_end is icu_intime + config.WINDOW_HOURS normally,
    but truncated at deathtime for admissions that die within that
    window -- otherwise vitals/labs/notes charted *after* death (terminal
    decline, post-mortem documentation) still count as "in window" for
    any admission that happens to die quickly. This was found empirically:
    a diagnostic showed nursing notes in-window for deceased mimic3
    admissions frequently referenced outcome-adjacent language even after
    stopwording individual terms, because the leak was in *which notes
    got included*, not which words they contained -- a fixed time window
    alone doesn't fix that, only truncating at the actual time of death
    does.

    Joins on hadm_id, matching how the rest of the pipeline is keyed --
    meaning the small number of chartevents/labevents rows historically
    missing an hadm_id are unavoidably excluded, which is the conservative,
    standard choice over trying to backfill them via stay_id instead.
    """
    return f"""
        JOIN {source}_first_icustay {icustay_alias}
          ON {event_alias}.hadm_id = {icustay_alias}.hadm_id
        WHERE {event_alias}.charttime >= {icustay_alias}.icu_intime
          AND {event_alias}.charttime <  {icustay_alias}.effective_window_end
    """
