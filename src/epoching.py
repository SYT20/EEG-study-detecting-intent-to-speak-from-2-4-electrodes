"""Leakage-safe epoching.

Every invariant stated in Stage 1 (docs/stage1_label_definition.md §5) is
enforced here as a runtime assertion so future stages cannot silently
violate it.

This module is deliberately free of MNE/numpy dependencies at import time
so the pure-logic invariants can be unit-tested from stdlib Python. Numerics
live in the accompanying `mne`-aware adapters in the stage notebooks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


# ---------------------------------------------------------------------------
# Trial and window types
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OnsetEvent:
    """A single speech-onset event derived from a non-EEG source."""
    subject_id: str
    trial_idx: int
    onset_s: float           # seconds from recording start
    trial_type: str          # raw label from BIDS events.tsv


@dataclass(frozen=True)
class Window:
    """A half-open [start, stop) window in seconds, with class label.

    Invariant: `stop > start` strictly. For intent windows, `stop == onset_s`
    (exclusive by definition, see §5.1 of the label doc).
    """
    subject_id: str
    trial_idx: int
    start_s: float
    stop_s: float
    label: int               # 0 = rest, 1 = intent
    source: str              # "intent" or "rest"

    def __post_init__(self) -> None:
        if self.stop_s <= self.start_s:
            raise ValueError(
                f"Window must be half-open with stop>start: {self}"
            )
        if self.label not in (0, 1):
            raise ValueError(f"Label must be 0 or 1, got {self.label}")

    @property
    def duration_s(self) -> float:
        return self.stop_s - self.start_s


# ---------------------------------------------------------------------------
# Invariants (Stage 1 §5)
# ---------------------------------------------------------------------------
class LeakageError(AssertionError):
    """Raised when a Stage 1 §5 invariant is violated."""


def assert_intent_before_onset(window: Window, onset: OnsetEvent) -> None:
    """§5.1 Temporal: intent window MUST end strictly before t_onset."""
    if window.label != 1:
        return
    if window.stop_s > onset.onset_s:
        raise LeakageError(
            f"Intent window stops at {window.stop_s:.6f}s which is > onset "
            f"{onset.onset_s:.6f}s for trial {onset.trial_idx} subject "
            f"{onset.subject_id}"
        )
    # Strict inequality per §2: the right edge is exclusive, so stop must be
    # <= onset, but since the window is half-open [start, stop), the sample
    # at t=stop is NOT included. Equality is therefore the tight case.


def assert_rest_far_from_events(
    window: Window,
    onsets: Sequence[OnsetEvent],
    min_distance_s: float,
) -> None:
    """§5.5 Rest-window provenance: rest windows stay >= min_distance_s
    from any speech-onset event (before AND after).
    """
    if window.label != 0:
        return
    for ev in onsets:
        if ev.subject_id != window.subject_id:
            continue
        # Window must be either entirely before (onset - d) or entirely
        # after (onset + d). Any overlap with the forbidden zone is fatal.
        forbidden_start = ev.onset_s - min_distance_s
        forbidden_stop = ev.onset_s + min_distance_s
        overlaps = (
            window.start_s < forbidden_stop and window.stop_s > forbidden_start
        )
        if overlaps:
            raise LeakageError(
                f"Rest window [{window.start_s:.3f}, {window.stop_s:.3f}] "
                f"subject {window.subject_id} trial {window.trial_idx} "
                f"overlaps forbidden zone "
                f"[{forbidden_start:.3f}, {forbidden_stop:.3f}] "
                f"around onset {ev.onset_s:.3f} (trial {ev.trial_idx})."
            )


def assert_subjectwise_split(
    train_subjects: Iterable[str], test_subjects: Iterable[str]
) -> None:
    """§9 (Stage 9) Subject-wise split: no subject appears in both sets."""
    tr = set(train_subjects)
    te = set(test_subjects)
    overlap = tr & te
    if overlap:
        raise LeakageError(
            f"Subject-wise split violated: {sorted(overlap)} appear in both "
            f"train and test."
        )


def assert_fit_on_train_only(fit_subjects: Iterable[str], allowed: Iterable[str]) -> None:
    """§5.3 Normalization / spatial filters: fit on training subjects only."""
    fit = set(fit_subjects)
    ok = set(allowed)
    leaked = fit - ok
    if leaked:
        raise LeakageError(
            f"Transform was fit on out-of-train subjects: {sorted(leaked)}"
        )


# ---------------------------------------------------------------------------
# Constructors that CANNOT violate the invariants
# ---------------------------------------------------------------------------
def make_intent_window(
    onset: OnsetEvent,
    window_ms: tuple[int, int],
) -> Window:
    """Build a Window instance for the intent class from an onset event.

    `window_ms` is `(start_offset_ms, stop_offset_ms)` relative to onset.
    Stage 1 default is (-500, 0) for a 500 ms half-open window ending at
    onset.

    The constructor enforces §5.1 by construction: `stop_s` can never be
    greater than `onset.onset_s`.
    """
    start_offset_ms, stop_offset_ms = window_ms
    if stop_offset_ms > 0:
        raise LeakageError(
            f"Intent window must end at or before onset (stop_offset<=0); "
            f"got {stop_offset_ms} ms."
        )
    if stop_offset_ms <= start_offset_ms:
        raise LeakageError(
            f"Intent window must have positive duration; got "
            f"[{start_offset_ms}, {stop_offset_ms}] ms"
        )
    start_s = onset.onset_s + start_offset_ms / 1000.0
    stop_s = onset.onset_s + stop_offset_ms / 1000.0
    w = Window(
        subject_id=onset.subject_id,
        trial_idx=onset.trial_idx,
        start_s=start_s,
        stop_s=stop_s,
        label=1,
        source="intent",
    )
    assert_intent_before_onset(w, onset)
    return w


def make_rest_window(
    subject_id: str,
    trial_idx: int,
    rest_start_s: float,
    length_ms: int,
    onsets: Sequence[OnsetEvent],
    min_distance_s: float,
) -> Window:
    """Build a rest Window and verify §5.5 provenance in one step."""
    stop_s = rest_start_s + length_ms / 1000.0
    w = Window(
        subject_id=subject_id,
        trial_idx=trial_idx,
        start_s=rest_start_s,
        stop_s=stop_s,
        label=0,
        source="rest",
    )
    assert_rest_far_from_events(w, onsets, min_distance_s)
    return w
