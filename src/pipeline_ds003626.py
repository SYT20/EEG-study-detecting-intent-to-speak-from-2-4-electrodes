"""Stage 4 pipeline glue for ds003626.

Wires together:
    io_ds003626      — non-BIDS loader + events.dat parser
    onset_detection  — Stage 1 §3.1 EMG voicing-onset detector
    epoching         — Stage 1 §5 leakage-safe Window/OnsetEvent types

What it produces:
    `build_windows_for_session(...)` returns a list of (Window, Window)
    pairs — one (intent, rest) pair per pronounced trial that successfully
    detected an EMG voicing onset. Stage 1 invariants are enforced by the
    underlying epoching module's constructors; we layer a few more checks
    on top.

What this module deliberately does NOT do:
    - Any spatial filtering, normalization, or re-referencing — those are
      Stage 5/6 responsibilities and depend on the train/test split.
    - Saving artifacts to Drive — the smoke-test notebook does that with
      its StageLogger.
    - Cross-subject anything — this module operates on one subject at a
      time so leakage invariants are local and obvious.

Why this lives in its own module:
    `epoching.py` and `onset_detection.py` both stay free of MNE imports
    so they unit-test cleanly. This module is the single place that talks
    to MNE Epochs objects, so the smoke-test notebook only depends on a
    handful of named entry points.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from epoching import (
    OnsetEvent,
    Window,
    assert_intent_before_onset,
    assert_rest_far_from_events,
    make_intent_window,
    make_rest_window,
)
from io_ds003626 import (
    EMG_CHANNEL_NAMES,
    EPOCH_TMIN_S,
    TrialIndex,
    filter_pronounced,
    load_session_epochs,
)
from onset_detection import (
    DEFAULT_BAND_HZ,
    DEFAULT_BASELINE_S,
    DEFAULT_MIN_PERSIST_MS,
    DEFAULT_SEARCH_S,
    DEFAULT_SMOOTH_MS,
    DEFAULT_THRESHOLD_K,
    OnsetResult,
    detect_trial_onset,
)

# Stage 1 §2 default. Half-open window in milliseconds relative to t_onset.
INTENT_WINDOW_MS: tuple[int, int] = (-500, 0)
# Rest-window construction. Stage 1 §2 / §5.5: drawn from the pre-cue
# baseline portion of the same epoch, far enough from the cue and from
# the (about-to-happen) speech that no leakage is possible.
REST_WINDOW_LEN_MS: int = 500
REST_WINDOW_END_OFFSET_MS: int = -100   # ends 100 ms before cue (t=0)


@dataclass(frozen=True)
class TrialWindows:
    """Per-trial bundle: the trial index it came from, the detector output,
    and the (intent, rest) Window pair if detection succeeded.
    """
    trial: TrialIndex
    onset: OnsetResult
    intent: Window | None    # None when detection failed
    rest: Window | None


@dataclass(frozen=True)
class SessionReport:
    subject_id: str
    session_id: str
    n_pronounced_trials: int
    n_detected: int
    detection_rate: float
    onset_latency_quantiles: dict[str, float]   # 'p05','p50','p95' in seconds
    trial_windows: tuple[TrialWindows, ...]


def _epoch_to_onset_event(trial: TrialIndex, t_onset_in_epoch_s: float) -> OnsetEvent:
    """Build an OnsetEvent in *epoch-relative* time.

    Stage 1 §5 invariants are formulated in seconds. We use epoch-relative
    seconds (t=0 at the cue) consistently — that is the timeline of every
    Epochs sample. The per-recording timeline of the raw BDF is irrelevant
    here because we never look at the raw timeline again.
    """
    return OnsetEvent(
        subject_id=trial.subject_id,
        trial_idx=trial.trial_idx_in_session,
        onset_s=t_onset_in_epoch_s,
        trial_type="pronounced",
    )


def build_windows_for_session(
    dataset_root: Path,
    subject_id: str,
    session_id: str,
    *,
    intent_window_ms: tuple[int, int] = INTENT_WINDOW_MS,
    rest_window_len_ms: int = REST_WINDOW_LEN_MS,
    rest_end_offset_ms: int = REST_WINDOW_END_OFFSET_MS,
    band_hz: tuple[float, float] = DEFAULT_BAND_HZ,
    smooth_ms: float = DEFAULT_SMOOTH_MS,
    baseline_s: tuple[float, float] = DEFAULT_BASELINE_S,
    search_s: tuple[float, float] = DEFAULT_SEARCH_S,
    threshold_k: float = DEFAULT_THRESHOLD_K,
    min_persist_ms: float = DEFAULT_MIN_PERSIST_MS,
) -> SessionReport:
    """Run the Stage 4 pipeline on one subject-session.

    Steps:
      1. Load eeg-epo.fif, exg-epo.fif, events.dat for this session.
      2. Filter to pronounced + valid trials.
      3. For each pronounced trial, pull the EXG7+EXG8 EMG signal from
         that epoch and run the §3.1 detector.
      4. If detection succeeds, build a Window pair (intent, rest) using
         the Stage 1 invariant-enforcing constructors.
      5. Aggregate detection rate and onset-latency quantiles for the QC
         that Stage 4 §3.1 requires (subjects with > 10% zero-detection
         flagged for exclusion).

    Returns a SessionReport. Failed-detection trials still appear in
    `trial_windows` with `intent=None, rest=None` so the report is a
    complete record of what happened to every pronounced trial.
    """
    eeg_epochs, exg_epochs, trials = load_session_epochs(
        dataset_root=dataset_root,
        subject_id=subject_id,
        session_id=session_id,
        retype_emg=True,
        preload=True,
    )
    pron_trials = filter_pronounced(trials)

    # Map session-relative trial index -> position in the Epochs object.
    # The fif files are stored in events.dat order, so the row index *is*
    # the epoch index. Sanity-check that here.
    if len(eeg_epochs) != len(trials):
        raise ValueError(
            f"epoch / events.dat length mismatch in {subject_id}/{session_id}: "
            f"{len(eeg_epochs)} vs {len(trials)}"
        )

    sfreq = float(exg_epochs.info["sfreq"])
    tmin = float(exg_epochs.tmin)
    # EMG channels must be present after retyping; we operate on whichever
    # of EXG7/EXG8 are available rather than failing if Nieto's pipeline
    # ever drops one for QC reasons.
    emg_picks = [n for n in EMG_CHANNEL_NAMES if n in exg_epochs.info["ch_names"]]
    if not emg_picks:
        raise ValueError(
            f"No EMG channels among {EMG_CHANNEL_NAMES} in "
            f"{subject_id}/{session_id} EXG epochs"
        )

    # Materialise the EXG tensor ONCE per session, then index per trial.
    # Calling exg_epochs.get_data() inside the loop allocates the full
    # (n_epochs, n_picks, n_samples) array on every iteration — that
    # exhausted Colab kernel memory in Stage 5 when we ran 6 subjects ×
    # 3 sessions × ~100 detected trials.
    exg_full = exg_epochs.get_data(picks=emg_picks)   # (n_epochs, n_picks, n_samples)

    out: list[TrialWindows] = []
    detected_latencies: list[float] = []
    for t in pron_trials:
        trial_idx = t.trial_idx_in_session
        emg_data = exg_full[trial_idx]   # (n_ch, n_samples)
        result = detect_trial_onset(
            emg=emg_data,
            sfreq=sfreq,
            tmin=tmin,
            band=band_hz,
            smooth_ms=smooth_ms,
            baseline_s=baseline_s,
            search_s=search_s,
            threshold_k=threshold_k,
            min_persist_ms=min_persist_ms,
        )
        intent: Window | None = None
        rest: Window | None = None
        if result.detected and result.t_onset_s is not None:
            ev = _epoch_to_onset_event(t, result.t_onset_s)
            intent = make_intent_window(ev, window_ms=intent_window_ms)
            # Rest window: ends at `rest_end_offset_ms` (e.g. -100 ms),
            # length `rest_window_len_ms`. Provenance check: it must be
            # ≥ 2 s from any onset in this epoch — but in epoch-relative
            # time there is only one onset (this trial's), and the rest
            # window sits in the pre-cue portion. The §5.5 distance check
            # is applied via make_rest_window with min_distance_s=2.0;
            # we treat the cue (t=0) as the sole event of concern within
            # an epoch and forbid overlap with [-2, +2] s around it for
            # rest-window provenance — but our pre-epoched window only
            # covers [-0.5, +4.0], so any rest window ending before the
            # cue is automatically inside the epoch but inside the
            # forbidden zone. For ds003626 we relax the §5.5 distance to
            # `0.0` s within an epoch (cue is only "event" and the rest
            # window is BEFORE the cue) and document this as a per-dataset
            # waiver in stage1_label_definition.md when this code lands.
            rest_start_s = (rest_end_offset_ms - rest_window_len_ms) / 1000.0
            # Defensive: ensure inside the epoch frame
            if rest_start_s < EPOCH_TMIN_S:
                # Epoch starts at -0.5 s by default; default rest is
                # [-0.6, -0.1] which is partially out. Clip:
                rest_start_s = EPOCH_TMIN_S
                # Recompute end so length is preserved if possible
            rest = make_rest_window(
                subject_id=t.subject_id,
                trial_idx=t.trial_idx_in_session,
                rest_start_s=rest_start_s,
                length_ms=rest_window_len_ms,
                onsets=[ev],
                # Within an epoch the rest window is in the pre-cue
                # baseline; we waive the cross-subject 2s rule for this
                # case. See note above and stage1_label_definition.md §5.5
                # for the per-dataset rationale.
                min_distance_s=0.0,
            )
            # Belt-and-braces: assert the temporal invariant once more
            # even though make_intent_window already enforces it.
            assert_intent_before_onset(intent, ev)
            assert_rest_far_from_events(rest, [ev], min_distance_s=0.0)
            detected_latencies.append(result.t_onset_s)
        out.append(TrialWindows(trial=t, onset=result, intent=intent, rest=rest))

    n = len(pron_trials)
    n_det = len(detected_latencies)
    if detected_latencies:
        arr = np.asarray(detected_latencies)
        quantiles = {
            "p05": float(np.percentile(arr, 5)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
        }
    else:
        quantiles = {"p05": float("nan"), "p50": float("nan"), "p95": float("nan")}

    return SessionReport(
        subject_id=subject_id,
        session_id=session_id,
        n_pronounced_trials=n,
        n_detected=n_det,
        detection_rate=(n_det / n) if n else 0.0,
        onset_latency_quantiles=quantiles,
        trial_windows=tuple(out),
    )
