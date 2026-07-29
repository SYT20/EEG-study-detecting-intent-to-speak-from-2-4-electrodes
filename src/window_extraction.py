"""Extract per-trial EEG data slices for the intent and rest Windows that
the Stage 4 pipeline produced.

The Stage 4 pipeline (`pipeline_ds003626.build_windows_for_session`) returns
`Window` objects with start/stop times in *epoch-relative* seconds (t = 0
= cue). The pre-epoched EEG fif file is also in epoch-relative time. So
slicing an epoch by a Window is just sample arithmetic — but we centralise
it here so every Stage 5+ caller goes through the same function and the
half-open `[start, stop)` convention from Stage 1 §2 is preserved.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

from epoching import Window

if TYPE_CHECKING:
    import mne                     # noqa: F401
    from pipeline_ds003626 import SessionReport   # noqa: F401


@dataclass(frozen=True)
class TrialEEG:
    """EEG data extracted for one detected trial.

    `intent` and `rest` are `(n_channels, n_samples)` arrays sliced from
    the same pre-epoched EEG epoch. They are guaranteed to have the same
    n_samples (the smoke-test gate enforces equal-length intent/rest), so
    downstream feature extractors can stack them into a single
    (n_trials, 2, n_channels, n_samples) tensor.
    """
    subject_id: str
    session_id: str
    trial_idx: int
    sfreq_hz: float
    intent: np.ndarray   # (n_channels, n_samples)
    rest: np.ndarray     # (n_channels, n_samples)
    t_onset_s: float


def _window_to_slice(w: Window, sfreq: float, epoch_tmin: float,
                      n_samples: int) -> slice:
    """Convert a half-open time Window to an integer-sample slice.

    Maps `start_s -> ceil((start - tmin) * sfreq)` and
    `stop_s -> ceil((stop - tmin) * sfreq)` so the resulting slice is
    half-open at the sample level too. Numerical stability: round only
    AFTER subtracting `epoch_tmin` to avoid floating-point drift on long
    timelines.
    """
    start_idx = int(np.ceil((w.start_s - epoch_tmin) * sfreq))
    stop_idx = int(np.ceil((w.stop_s - epoch_tmin) * sfreq))
    start_idx = max(0, start_idx)
    stop_idx = min(n_samples, stop_idx)
    if stop_idx <= start_idx:
        raise ValueError(
            f"Window [{w.start_s:.3f}, {w.stop_s:.3f}] s collapses to empty "
            f"slice [{start_idx}, {stop_idx}] at sfreq {sfreq} / tmin "
            f"{epoch_tmin} / n_samples {n_samples}"
        )
    return slice(start_idx, stop_idx)


def extract_trial_eeg(eeg_data: np.ndarray,
                       sfreq: float,
                       epoch_tmin: float,
                       intent: Window,
                       rest: Window) -> tuple[np.ndarray, np.ndarray]:
    """Slice (n_channels, n_samples) epoch data into (intent, rest) arrays.

    Pads/clips each slice to identical length (the shorter of the two)
    so downstream feature extractors get consistent shapes. Pads are NEVER
    used in practice — Stage 1 §2 fixes both windows at 500 ms — but the
    safety check is here in case someone changes the constants.
    """
    n_samples = eeg_data.shape[-1]
    intent_slice = _window_to_slice(intent, sfreq, epoch_tmin, n_samples)
    rest_slice = _window_to_slice(rest, sfreq, epoch_tmin, n_samples)
    intent_arr = eeg_data[..., intent_slice].copy()
    rest_arr = eeg_data[..., rest_slice].copy()

    # Equalise length. Both windows are 500 ms by Stage 1 §2 so this is
    # a no-op in normal use.
    n = min(intent_arr.shape[-1], rest_arr.shape[-1])
    return intent_arr[..., :n], rest_arr[..., :n]


def sample_baseline_windows(
    baseline_data: np.ndarray,
    length_samples: int,
    n_windows: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample `n_windows` slices of `length_samples` from a baseline epoch.

    `baseline_data` has shape `(n_channels, n_samples)` — a single
    pre-trial neutral baseline (in ds003626, 15 s × 256 Hz = 3840 samples).
    Returns shape `(n_windows, n_channels, length_samples)`.

    Strategy:
      - If `n_windows ≤ floor(n_samples / length_samples)`, sample non-
        overlapping windows uniformly without replacement.
      - Otherwise, use evenly-spaced starts (windows will overlap) — this
        is rare in practice for ds003626 (max 30 non-overlapping windows
        per 15 s baseline vs. ~30-40 detected trials/session).

    Why pre-trial baseline rather than the previous pre-cue rest:
      The Stage 5 first-pass discovered a 99 Hz-wide "band" because the
      intent window straddled the cue (median t_onset = 0.43 s post-cue)
      while the old rest window was strictly pre-cue. We were measuring
      cue-evoked broadband activity, not speech-intent. The pre-trial
      baseline has no cue and no task, so it is a clean negative control.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if baseline_data.ndim != 2:
        raise ValueError(
            f"baseline_data must be (n_channels, n_samples), got {baseline_data.shape}"
        )
    n_total = baseline_data.shape[-1]
    if length_samples <= 0 or length_samples > n_total:
        raise ValueError(
            f"length_samples={length_samples} invalid for baseline of {n_total} samples"
        )

    max_non_overlap = n_total // length_samples
    if n_windows <= max_non_overlap:
        candidate_starts = np.arange(max_non_overlap) * length_samples
        starts = rng.choice(candidate_starts, size=n_windows, replace=False)
    else:
        # Evenly-spaced starts; guaranteed in [0, n_total - length_samples]
        starts = np.linspace(0, n_total - length_samples, n_windows).astype(int)

    out = np.stack([baseline_data[..., s : s + length_samples] for s in starts], axis=0)
    return out


def extract_session_trials(
    session_report: 'SessionReport',
    eeg_epochs: 'mne.Epochs',
    baseline_epochs: 'mne.Epochs | None' = None,
    *,
    rng: np.random.Generator | None = None,
) -> list[TrialEEG]:
    """Extract every detected trial's intent + rest EEG from one session.

    Skips trials with `onset.detected == False`. Returns one TrialEEG per
    surviving trial, in the same order as the SessionReport.

    Rest-window source — Stage 5 amendment 001 (2026-04-26):
      - If `baseline_epochs` is None (legacy), the rest window comes from
        the pre-cue period of the same trial epoch as in Stage 4.
      - If `baseline_epochs` is provided, rest windows are sampled from
        the per-session 15 s neutral baseline (`*_baseline-epo.fif`). This
        is the recommended path for Stage 5+ because the pre-cue rest is
        contaminated by the same cue-evoked broadband activity that the
        intent window straddles. Sampling rest from the pre-trial neutral
        baseline gives an uncontaminated negative control.

    The pre-epoched ds003626 EEG has 128 channels — channel selection
    (to 2-4 electrodes) is a Stage 7 decision, so this function returns
    ALL channels and the caller subselects later.

    Performance: `mne.Epochs.get_data()` materialises the full session
    tensor (~235 MB at 200 × 128 × 1153 × 8B). We call it ONCE here and
    index per trial.
    """
    sfreq = float(eeg_epochs.info["sfreq"])
    tmin = float(eeg_epochs.tmin)
    full_data = eeg_epochs.get_data()    # (n_epochs, n_chan, n_samples), once

    # Pre-detect every trial we will actually keep, so we know how many
    # baseline windows we need to sample (paired by index).
    detected = [
        tw for tw in session_report.trial_windows
        if tw.onset.detected and tw.intent is not None and tw.rest is not None
    ]

    baseline_rests: np.ndarray | None = None
    if baseline_epochs is not None and detected:
        # Take the first baseline epoch (ds003626 has exactly one per session)
        # and restrict to the EEG channels matching `eeg_epochs` so the rest
        # tensor's channel axis aligns with intent.
        eeg_ch_names = list(eeg_epochs.info["ch_names"])
        bl_picks = [n for n in eeg_ch_names if n in baseline_epochs.info["ch_names"]]
        if len(bl_picks) != len(eeg_ch_names):
            missing = [n for n in eeg_ch_names if n not in bl_picks]
            raise ValueError(
                f"baseline_epochs is missing {len(missing)} EEG channels "
                f"present in eeg_epochs (e.g. {missing[:3]})"
            )
        bl_full = baseline_epochs.get_data(picks=bl_picks)   # (n_baseline_epochs, n_eeg_ch, n_samples)
        if bl_full.shape[0] < 1:
            raise ValueError("baseline_epochs is empty for this session")
        bl_data = bl_full[0]   # (n_eeg_ch, n_samples) — single-epoch convention
        # Length of an intent/rest window in samples — read from the first
        # detected trial. By Stage 1 §2 this is 500 ms = 128 samples at 256 Hz.
        first = detected[0]
        intent_len = int(round((first.intent.stop_s - first.intent.start_s) * sfreq))
        baseline_rests = sample_baseline_windows(
            baseline_data=bl_data,
            length_samples=intent_len,
            n_windows=len(detected),
            rng=rng,
        )

    out: list[TrialEEG] = []
    for i, tw in enumerate(detected):
        epoch_data = full_data[tw.trial.trial_idx_in_session]
        intent_arr, rest_arr = extract_trial_eeg(
            eeg_data=epoch_data,
            sfreq=sfreq,
            epoch_tmin=tmin,
            intent=tw.intent,
            rest=tw.rest,
        )
        if baseline_rests is not None:
            # Override the contaminated pre-cue rest with a neutral-baseline slice.
            rest_arr = baseline_rests[i]
        out.append(
            TrialEEG(
                subject_id=tw.trial.subject_id,
                session_id=tw.trial.session_id,
                trial_idx=tw.trial.trial_idx_in_session,
                sfreq_hz=sfreq,
                intent=intent_arr,
                rest=rest_arr,
                t_onset_s=tw.onset.t_onset_s,
            )
        )
    return out


def stack_trials(
    trials: 'Sequence[TrialEEG]',
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Stack a list of TrialEEG into per-class tensors.

    Returns:
      X_intent : (n_trials, n_channels, n_samples)
      X_rest   : (n_trials, n_channels, n_samples)
      subject_ids : list[str], aligned to the n_trials axis
      session_ids : list[str], aligned to the n_trials axis

    Sanity-checks that every trial has the same shape (channels, samples).
    """
    if not trials:
        raise ValueError("Cannot stack an empty trial list")
    shape0 = trials[0].intent.shape
    for t in trials:
        if t.intent.shape != shape0 or t.rest.shape != shape0:
            raise ValueError(
                f"Trial {t.subject_id}/{t.session_id}/{t.trial_idx} has shape "
                f"{t.intent.shape} (intent) / {t.rest.shape} (rest); "
                f"expected {shape0}"
            )
    X_intent = np.stack([t.intent for t in trials], axis=0)
    X_rest = np.stack([t.rest for t in trials], axis=0)
    subject_ids = [t.subject_id for t in trials]
    session_ids = [t.session_id for t in trials]
    return X_intent, X_rest, subject_ids, session_ids
