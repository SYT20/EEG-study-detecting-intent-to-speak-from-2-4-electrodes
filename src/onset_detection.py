"""EMG voicing-onset detection per Stage 1 §3.1.

Given a single EMG epoch (one or more channels, time-locked to the cue at
t = 0), detect the per-trial speech onset as the first sample where the
rectified-Hilbert envelope, smoothed by a 25 ms moving average, exceeds
`mean + threshold_k · std` of the pre-cue baseline window, persisting for
at least `min_persist_ms` milliseconds.

Why this shape:

- **Bandpass 30–250 Hz** (or to Nyquist) isolates motor-unit activity from
  baseline drift and DC. EXG channels exposed at 256 Hz here can only band
  up to 128 Hz, so the actual upper edge is `min(250, sfreq/2 - 1)` per
  Stage 1 §3.1 footnote.
- **Hilbert envelope after rectification** extracts the signal-level
  amplitude robustly for non-stationary EMG bursts.
- **Baseline mean+kσ threshold (k≈4)** is a standard EMG-onset method
  (Hodges & Bui 1996) that scales with each trial's own noise floor.
- **Min-persist** rejects sub-25 ms blips in the *envelope*. Note that a
  single-sample raw-signal spike produces a wide envelope bump after the
  bandpass + Hilbert + smoothing chain (~40+ ms), so the persistence
  filter **does not** filter raw-signal spikes. Single-sample electrode
  pops / line-noise spikes must be removed at the Stage 5 preprocessing
  step (e.g. via a median filter) *before* this detector runs.

Numerics live behind small functions so the unit tests (which use synthetic
signals) can call them directly without MNE.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


# Stage 1 §3.1 default parameters. All exposed and overridable.
DEFAULT_BAND_HZ: tuple[float, float] = (30.0, 250.0)
DEFAULT_SMOOTH_MS: float = 25.0
DEFAULT_THRESHOLD_K: float = 4.0
DEFAULT_MIN_PERSIST_MS: float = 25.0
DEFAULT_BASELINE_S: tuple[float, float] = (-0.5, 0.0)
DEFAULT_SEARCH_S: tuple[float, float] = (0.2, 2.5)


@dataclass(frozen=True)
class OnsetResult:
    """Outcome of one trial's onset detection.

    `detected` is False when the envelope never crosses threshold inside
    the search window; in that case `t_onset_s` is `None` and the trial
    must be excluded from the primary analysis.
    """
    detected: bool
    t_onset_s: float | None
    threshold: float
    envelope_max: float
    envelope_max_t_s: float


def bandpass(x: np.ndarray, sfreq: float, band: tuple[float, float]) -> np.ndarray:
    """4th-order zero-phase Butterworth bandpass.

    Clips the upper edge to `sfreq/2 - 1` if needed (e.g. when sfreq is 256
    Hz and the requested upper band is 250).
    """
    nyq = sfreq / 2.0
    low, high = float(band[0]), float(band[1])
    high = min(high, nyq - 1.0)
    if low <= 0 or high <= low:
        raise ValueError(f"Invalid band {band} at sfreq {sfreq}")
    sos = signal.butter(4, [low / nyq, high / nyq], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def envelope(x: np.ndarray, sfreq: float, smooth_ms: float) -> np.ndarray:
    """Rectified Hilbert envelope, smoothed with a moving average."""
    analytic = signal.hilbert(x, axis=-1)
    env = np.abs(analytic)
    n = max(1, int(round(smooth_ms / 1000.0 * sfreq)))
    if n <= 1:
        return env
    kernel = np.ones(n) / n
    # 1-D smoothing on last axis. For multi-channel input, the caller is
    # expected to reduce channels first (e.g. take max envelope across
    # channels) — see `combine_emg_channels`.
    return np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), -1, env)


def combine_emg_channels(env_multich: np.ndarray) -> np.ndarray:
    """Reduce a (n_channels, n_samples) envelope to (n_samples,).

    Stage 1 §3.1 says: take the bipolar EXG7−EXG8 OR detect on each then
    OR the detections. We use the simpler `max` across channels here — the
    onset of the *first* channel to fire wins, which is what we want for
    voicing onset.
    """
    if env_multich.ndim == 1:
        return env_multich
    if env_multich.ndim != 2:
        raise ValueError(f"expected (channels, samples), got shape {env_multich.shape}")
    return env_multich.max(axis=0)


def _samples_to_s(i: int, sfreq: float, tmin: float) -> float:
    return tmin + i / sfreq


def _s_to_sample(t: float, sfreq: float, tmin: float) -> int:
    return int(round((t - tmin) * sfreq))


def detect_onset_in_envelope(
    env: np.ndarray,
    sfreq: float,
    tmin: float,
    *,
    baseline_s: tuple[float, float] = DEFAULT_BASELINE_S,
    search_s: tuple[float, float] = DEFAULT_SEARCH_S,
    threshold_k: float = DEFAULT_THRESHOLD_K,
    min_persist_ms: float = DEFAULT_MIN_PERSIST_MS,
) -> OnsetResult:
    """Find the first sample in `search_s` where `env` exceeds
    `mean + threshold_k · std` of the baseline window AND stays above for
    at least `min_persist_ms` continuous ms.

    `env` is 1-D (already channel-reduced). `tmin` is the time (in seconds)
    of `env[0]` relative to the cue (= 0). For pre-epoched ds003626 fifs,
    `tmin = -0.5`.
    """
    if env.ndim != 1:
        raise ValueError(f"env must be 1-D; got {env.shape}")

    bs0 = _s_to_sample(baseline_s[0], sfreq, tmin)
    bs1 = _s_to_sample(baseline_s[1], sfreq, tmin)
    se0 = _s_to_sample(search_s[0], sfreq, tmin)
    se1 = _s_to_sample(search_s[1], sfreq, tmin)
    bs0, bs1 = max(0, bs0), min(len(env), bs1)
    se0, se1 = max(0, se0), min(len(env), se1)
    if bs1 - bs0 < 2 or se1 - se0 < 2:
        raise ValueError(
            f"baseline or search window too short for env len {len(env)} at "
            f"sfreq {sfreq}, tmin {tmin}"
        )

    base = env[bs0:bs1]
    threshold = float(base.mean() + threshold_k * base.std())

    persist_n = max(1, int(round(min_persist_ms / 1000.0 * sfreq)))
    above = env[se0:se1] > threshold

    onset_local = -1
    run = 0
    for i, hot in enumerate(above):
        run = run + 1 if hot else 0
        if run >= persist_n:
            onset_local = i - persist_n + 1
            break

    env_search = env[se0:se1]
    env_max = float(env_search.max()) if len(env_search) else 0.0
    env_max_t_s = _samples_to_s(se0 + int(env_search.argmax()), sfreq, tmin) if len(env_search) else float("nan")

    if onset_local < 0:
        return OnsetResult(
            detected=False,
            t_onset_s=None,
            threshold=threshold,
            envelope_max=env_max,
            envelope_max_t_s=env_max_t_s,
        )
    onset_global = se0 + onset_local
    return OnsetResult(
        detected=True,
        t_onset_s=_samples_to_s(onset_global, sfreq, tmin),
        threshold=threshold,
        envelope_max=env_max,
        envelope_max_t_s=env_max_t_s,
    )


def detect_trial_onset(
    emg: np.ndarray,
    sfreq: float,
    tmin: float,
    *,
    band: tuple[float, float] = DEFAULT_BAND_HZ,
    smooth_ms: float = DEFAULT_SMOOTH_MS,
    baseline_s: tuple[float, float] = DEFAULT_BASELINE_S,
    search_s: tuple[float, float] = DEFAULT_SEARCH_S,
    threshold_k: float = DEFAULT_THRESHOLD_K,
    min_persist_ms: float = DEFAULT_MIN_PERSIST_MS,
) -> OnsetResult:
    """End-to-end onset detection for one trial.

    `emg` is `(n_channels, n_samples)` or `(n_samples,)`. Returns the
    OnsetResult for that trial. Apply per trial across an Epochs object in
    the smoke-test notebook.
    """
    if emg.ndim == 1:
        x = bandpass(emg, sfreq, band)
        env = envelope(x, sfreq, smooth_ms)
    else:
        x = bandpass(emg, sfreq, band)
        env_multich = envelope(x, sfreq, smooth_ms)
        env = combine_emg_channels(env_multich)
    return detect_onset_in_envelope(
        env=env,
        sfreq=sfreq,
        tmin=tmin,
        baseline_s=baseline_s,
        search_s=search_s,
        threshold_k=threshold_k,
        min_persist_ms=min_persist_ms,
    )
