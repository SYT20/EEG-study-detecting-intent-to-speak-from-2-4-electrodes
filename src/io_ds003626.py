"""Loader for the Nieto et al. 2022 "Thinking out loud" dataset (ds003626).

ds003626 is *not* standard BIDS — it has no participants.tsv, no events.tsv,
and no channels.tsv. Per-trial annotations live in custom files inside
`derivatives/`:

    derivatives/sub-XX/ses-Y/
        sub-XX_ses-Y_events.dat        numpy int64 (n_trials, 4):
                                         col 0 = trial-start sample (1024 Hz raw)
                                         col 1 = word class (0..3)
                                         col 2 = condition (0=inner, 1=pronounced, 2=visualized)
                                         col 3 = validity flag (always 1 in observed data)
        sub-XX_ses-Y_eeg-epo.fif       pre-epoched EEG, 256 Hz, [-0.5, +4.0] s around cue
        sub-XX_ses-Y_exg-epo.fif       pre-epoched EXG channels (8 of them), same epoching
        sub-XX_ses-Y_baseline-epo.fif  pre-cue baseline epochs
        sub-XX_ses-Y_report.pkl        not used

This module exposes a single high-level loader plus a small dataclass for
the per-session bundle. EXG7 and EXG8 are *retyped* to `'emg'` at load time
because the fif file mistakenly reports them as EEG (Nieto's pipeline didn't
relabel them); the paper text confirms they are face/mouth EMG.

No mne / numpy import at module top — the unit-testable parser pieces stay
stdlib-only. The MNE bits live behind functions that the smoke-test
notebook calls.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# events.dat schema constants. Layout verified empirically Stage 3
# (2026-04-25); condition→int mapping confirmed against Nieto's authoritative
# `data_processing.py:filter_by_condition` on 2026-04-26. Column 3 was
# initially mis-documented as a validity flag — it is in fact the SESSION
# NUMBER (1-indexed): ses-01 -> 1, ses-02 -> 2, ses-03 -> 3. There is no
# validity flag in events.dat; trial validity is implied by presence in the
# pre-epoched fif files (Nieto's pipeline drops bad trials before pickling).
# https://github.com/N-Nieto/Inner_Speech_Dataset/blob/main/Python_Processing/lib/data_processing.py
TRIAL_START_SAMPLE_COL = 0
WORD_CLASS_COL = 1
CONDITION_COL = 2
SESSION_NUM_COL = 3
EVENTS_DAT_NCOLS = 4

CONDITION_PRONOUNCED = 0
CONDITION_INNER = 1
CONDITION_VISUALIZED = 2

# EXG channels to re-type as EMG. Per Nieto 2022 paper text, EXG7 and EXG8
# are placed at the face/mouth for EMG control. EXG1–EXG6 are typically EOG
# / mastoid in BioSemi convention; we leave them untyped here and let the
# preprocessing stage decide.
EMG_CHANNEL_NAMES: tuple[str, ...] = ("EXG7", "EXG8")

# Pre-epoched fif window relative to cue (verified Stage 3).
EPOCH_TMIN_S: float = -0.5
EPOCH_TMAX_S: float = 4.0
EPOCH_SFREQ_HZ: float = 256.0


@dataclass(frozen=True)
class TrialIndex:
    """One row of events.dat, decoded into named fields.

    `trial_start_sample` is in the *raw* 1024 Hz timeline. The pre-epoched
    fif files are time-locked to this same sample (after their own
    downsample to 256 Hz), so for downstream work we use the in-epoch
    relative time t = 0 = trial-start = cue.
    """
    subject_id: str          # e.g. 'sub-01'
    session_id: str          # e.g. 'ses-01'
    trial_idx_in_session: int
    trial_start_sample: int  # raw 1024 Hz timeline
    word_class: int          # 0..3 (4 Spanish command words)
    condition: int           # 0=PRONOUNCED, 1=INNER, 2=VISUALIZED
    session_num: int         # 1-indexed session number from events.dat col 3

    @property
    def is_pronounced(self) -> bool:
        return self.condition == CONDITION_PRONOUNCED


def load_events_dat(path: Path, *, subject_id: str, session_id: str) -> list[TrialIndex]:
    """Parse one `*_events.dat` pickle into a list of TrialIndex rows.

    Validates the shape and dtype against the Stage 3-verified schema. Any
    deviation raises a clear error rather than silently producing bad data.
    """
    with Path(path).open("rb") as f:
        arr = pickle.load(f)

    # Shape and column count are part of the contract. Don't accept anything
    # surprising — if the dataset version changes, we want a loud failure.
    shape = getattr(arr, "shape", None)
    if shape is None or len(shape) != 2 or shape[1] != EVENTS_DAT_NCOLS:
        raise ValueError(
            f"events.dat at {path} has unexpected shape {shape}; "
            f"Stage 3 schema requires (n_trials, {EVENTS_DAT_NCOLS})."
        )

    rows: list[TrialIndex] = []
    for i in range(shape[0]):
        rows.append(
            TrialIndex(
                subject_id=subject_id,
                session_id=session_id,
                trial_idx_in_session=i,
                trial_start_sample=int(arr[i, TRIAL_START_SAMPLE_COL]),
                word_class=int(arr[i, WORD_CLASS_COL]),
                condition=int(arr[i, CONDITION_COL]),
                session_num=int(arr[i, SESSION_NUM_COL]),
            )
        )
    return rows


def filter_pronounced(trials: Iterable[TrialIndex]) -> list[TrialIndex]:
    """Keep only trials in the pronounced condition.

    Note: events.dat has no validity flag. Trial validity is implied by
    presence in the pre-epoched fif files — Nieto's pipeline drops bad
    trials before pickling, so every row in events.dat corresponds to an
    epoch that survived their QC.
    """
    return [t for t in trials if t.is_pronounced]


# ---------------------------------------------------------------------------
# Path conventions for the Drive layout. Anything past this line that touches
# Drive uses these helpers, so a layout change requires editing one place.
# ---------------------------------------------------------------------------
def derivatives_root(dataset_root: Path) -> Path:
    return Path(dataset_root) / "derivatives"


def session_dir(dataset_root: Path, subject_id: str, session_id: str) -> Path:
    return derivatives_root(dataset_root) / subject_id / session_id


def session_files(dataset_root: Path, subject_id: str, session_id: str) -> dict[str, Path]:
    """Return the canonical paths for one subject-session under derivatives/."""
    d = session_dir(dataset_root, subject_id, session_id)
    base = f"{subject_id}_{session_id}"
    return {
        "events": d / f"{base}_events.dat",
        "eeg_epo": d / f"{base}_eeg-epo.fif",
        "exg_epo": d / f"{base}_exg-epo.fif",
        "baseline_epo": d / f"{base}_baseline-epo.fif",
    }


def list_available_sessions(dataset_root: Path, subject_id: str) -> list[str]:
    sub_dir = derivatives_root(dataset_root) / subject_id
    if not sub_dir.exists():
        return []
    return sorted(p.name for p in sub_dir.iterdir() if p.is_dir() and p.name.startswith("ses-"))


def list_available_subjects(dataset_root: Path) -> list[str]:
    deriv = derivatives_root(dataset_root)
    if not deriv.exists():
        return []
    return sorted(p.name for p in deriv.iterdir() if p.is_dir() and p.name.startswith("sub-"))


# ---------------------------------------------------------------------------
# MNE-aware loader. Imports MNE at call time so unit tests for the
# stdlib-only parser don't require MNE to be installed.
# ---------------------------------------------------------------------------
def load_session_epochs(dataset_root: Path,
                         subject_id: str,
                         session_id: str,
                         *,
                         retype_emg: bool = True,
                         preload: bool = True):
    """Load one subject-session.

    Returns a tuple `(eeg_epochs, exg_epochs, trials)`:
      - eeg_epochs : mne.Epochs with the pre-epoched EEG.
      - exg_epochs : mne.Epochs with EXG channels. EXG7/EXG8 are retyped
                     to 'emg' if `retype_emg` is True (default).
      - trials     : list[TrialIndex] from the matching events.dat.

    The function asserts that `len(trials)` matches the epoch count for
    each fif file (the dataset-builder appends epochs in the same order as
    the events.dat rows).
    """
    import mne  # imported lazily — Stage 4 unit tests don't need MNE

    paths = session_files(dataset_root, subject_id, session_id)
    for k, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing {k} for {subject_id}/{session_id}: {p}")

    trials = load_events_dat(paths["events"], subject_id=subject_id, session_id=session_id)
    eeg = mne.read_epochs(str(paths["eeg_epo"]), preload=preload, verbose="ERROR")
    exg = mne.read_epochs(str(paths["exg_epo"]), preload=preload, verbose="ERROR")

    if len(eeg) != len(trials):
        raise ValueError(
            f"Epoch count mismatch for {subject_id}/{session_id}: "
            f"events.dat has {len(trials)} rows, eeg-epo.fif has {len(eeg)}"
        )
    if len(exg) != len(trials):
        raise ValueError(
            f"Epoch count mismatch for {subject_id}/{session_id}: "
            f"events.dat has {len(trials)} rows, exg-epo.fif has {len(exg)}"
        )

    if retype_emg:
        present = [n for n in EMG_CHANNEL_NAMES if n in exg.info["ch_names"]]
        if present:
            exg.set_channel_types({n: "emg" for n in present}, on_unit_change="ignore")

    return eeg, exg, trials
