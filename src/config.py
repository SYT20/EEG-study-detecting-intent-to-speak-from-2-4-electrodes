"""Project-wide configuration. Single source of truth for paths, dataset IDs, and cohort filters.

Imported by every Colab notebook cell so paths never drift across stages.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


# ---------------------------------------------------------------------------
# Drive layout. DRIVE_ROOT is resolved at runtime by the notebook after
# mounting /content/drive; the default below matches the mounted path.
# ---------------------------------------------------------------------------
DRIVE_ROOT = Path("/content/drive/MyDrive/IntentToSpeak")

DATA_RAW = DRIVE_ROOT / "data" / "raw"
DATA_PROCESSED = DRIVE_ROOT / "data" / "processed"
FEATURES = DRIVE_ROOT / "features"
MODELS = DRIVE_ROOT / "models"
RESULTS = DRIVE_ROOT / "results"
LOGS = DRIVE_ROOT / "logs"
OPTUNA_DIR = DRIVE_ROOT / "optuna"

ALL_DIRS: tuple[Path, ...] = (
    DATA_RAW,
    DATA_PROCESSED,
    FEATURES,
    MODELS,
    RESULTS,
    LOGS,
    OPTUNA_DIR,
)


# ---------------------------------------------------------------------------
# Stage 1 label definition, in code. Every downstream stage imports these
# constants so the definition cannot drift silently.
# ---------------------------------------------------------------------------
INTENT_WINDOW_MS: tuple[int, int] = (-500, 0)   # half-open; right edge strict
REST_WINDOW_LEN_MS: int = 500
REST_MIN_DISTANCE_S: float = 2.0                 # min gap from speech events
PRIMARY_TARGET_FS_HZ: int = 256                  # common derivative rate

# The list of candidate 2–4-channel subsets is NOT fixed here; it is chosen
# empirically in Stage 5/7. We only name the montage region we care about.
SPEECH_MOTOR_ELECTRODE_CANDIDATES = (
    "FC3", "FCz", "FC4",
    "C3",  "Cz",  "C4",
    "CP3", "CPz", "CP4",
    "T7",  "T8",
)


# ---------------------------------------------------------------------------
# Datasets, per Stage 2 decision (2026-04-24).
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetSpec:
    """Every field must match what the primary-source paper documents. Any
    mismatch on disk must be caught at Stage 3 integrity inspection.
    """
    openneuro_id: str
    title: str
    language: str
    sampling_rate_hz_raw: int
    n_channels_total: int
    n_channels_eeg: int
    license: str
    role: str                                    # "primary" or "ablation"
    subject_filter: tuple[str, ...] | None = None  # None = all subjects
    cohort_note: str = ""
    onset_source: str = ""                       # "audio", "emg", "cue", "unverified"
    s3_uri: str = ""                              # OpenNeuro S3 bucket path
    expected_events_columns: tuple[str, ...] = field(default_factory=tuple)


DATASETS: dict[str, DatasetSpec] = {
    # ds006104 was originally primary. Stage 3 BIDS inspection (2026-04-25)
    # showed it has no produced-speech event and no participant audio —
    # only TMS pulse + heard-stimulus events. See docs/stage2_amendment_001.md.
    # Demoted to "auxiliary" — kept on disk for possible auditory-EEG
    # sanity checks but excluded from the intent-to-speak pipeline.
    "ds006104": DatasetSpec(
        openneuro_id="ds006104",
        title="EEG for speech decoding (Pérez-Bellido et al. 2025)",
        language="en",
        sampling_rate_hz_raw=2000,
        n_channels_total=64,
        n_channels_eeg=62,
        license="CC-BY-4.0",
        role="auxiliary",
        subject_filter=None,
        cohort_note=(
            "EXCLUDED from primary pipeline (amendment 001). The paradigm is "
            "phoneme discrimination, not speech production; events.tsv only "
            "annotates TMS pulses and heard stimuli. Retained on disk for "
            "possible auditory-EEG ablations only."
        ),
        onset_source="(unsuitable — no produced-speech onset in dataset)",
        s3_uri="s3://openneuro.org/ds006104",
        expected_events_columns=(),
    ),
    # ds003626 PROMOTED to primary 2026-04-25 (amendment 001). Non-BIDS
    # layout: per-trial annotations live in derivatives/ as numpy pickle
    # (events.dat) + pre-epoched MNE fif files. t_onset is derived per-trial
    # from EXG7/EXG8 voicing-EMG within the cue-locked epoch.
    "ds003626": DatasetSpec(
        openneuro_id="ds003626",
        title="Thinking out loud — inner speech (Nieto et al. 2022)",
        language="es",
        sampling_rate_hz_raw=1024,
        n_channels_total=136,
        n_channels_eeg=128,
        license="CC0",
        role="primary",
        cohort_note=(
            "Pronounced condition only (events.dat col 2 == 0, per Nieto "
            "data_processing.py mapping confirmed 2026-04-26). EXG7/EXG8 "
            "are face/mouth EMG per Nieto 2022 paper text — note that fif "
            "kind metadata says EEG_CH; we re-type them to EMG at load time. "
            "t_onset = EMG voicing onset within the cue-locked epoch "
            "(tmin=-0.5s, tmax=+4.0s). With threshold_k=4.0 the detector "
            "yields ~95%% pronounced detection at p50 ≈ 0.50s and 5%% inner "
            "(silent) detection — strong voicing-vs-noise lift."
        ),
        onset_source=(
            "EMG voicing onset on EXG7/EXG8 within pre-epoched cue window "
            "(*_exg-epo.fif). Stage 1 §3 hierarchy item (c)."
        ),
        s3_uri="s3://openneuro.org/ds003626",
        # No BIDS events.tsv; events live in derivatives/<sub>/<ses>/*_events.dat
        # as numpy int64 array of shape (n_trials, 4):
        # col 0 = trial-start sample (1024 Hz raw)
        # col 1 = word class (0..3 — 4 Spanish command words)
        # col 2 = condition (0=PRONOUNCED, 1=INNER, 2=VISUALIZED)
        #         per Nieto data_processing.py:filter_by_condition (verified 2026-04-26)
        # col 3 = session number, 1-indexed (NOT a validity flag — earlier
        #         doc said "validity"; corrected after Stage 4 false-zero on
        #         ses-02/ses-03 caused by the bad assumption).
        expected_events_columns=(
            "trial_start_sample", "word_class", "condition", "session_num",
        ),
    ),
}


def primary_datasets() -> Iterable[DatasetSpec]:
    return (ds for ds in DATASETS.values() if ds.role == "primary")


def ablation_datasets() -> Iterable[DatasetSpec]:
    return (ds for ds in DATASETS.values() if ds.role == "ablation")


def raw_dir_for(ds_id: str) -> Path:
    return DATA_RAW / ds_id


def log_path(stage: str, name: str) -> Path:
    LOGS.mkdir(parents=True, exist_ok=True)
    return LOGS / f"{stage}_{name}"
