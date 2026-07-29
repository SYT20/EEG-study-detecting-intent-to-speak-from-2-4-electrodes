"""Stage 5 preprocessing: bandpass, notch, optional decimation.

Design constraints (Stage 1 §5):
- Filters fit on training data only. We expose stateless filter functions
  (Butterworth + IIR notch) that don't *learn* anything from data — but
  any future per-subject normalization or spatial filter must keep its
  fit-on-train-only contract. This module deliberately stops at filtering
  so there is no learnable state to leak.
- Filtering happens on continuous data, not on short epochs (§5.2). For
  ds003626 we are forced into per-epoch filtering because the dataset
  ships pre-epoched fif files. We pad each epoch with reflect-padding of
  one filter-length at each edge before filtering, then trim the pad —
  this reduces edge transients to a level comparable to continuous-time
  filtering for the bands we care about (≥ 0.5 Hz). The trade-off is
  documented in `bandpass_epoch` below.

All numerics are scipy. No MNE import here — `apply_to_epochs` accepts a
plain ndarray so the unit tests stay scipy-only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import signal


# Reasonable defaults; the actual band is decided in Stage 5 from the data.
DEFAULT_BAND_HZ: tuple[float, float] = (1.0, 40.0)
DEFAULT_NOTCH_HZ: tuple[float, ...] = (50.0,)   # ds003626 was recorded in Spain
# Q=10 (5 Hz -3dB bandwidth) wins over Q=30 in practice: at our 0.5 s
# windows Welch's frequency resolution is ~2 Hz per bin, so a narrow
# (~1.6 Hz) Q=30 notch leaves >50 % of the 50 Hz bin's energy untouched
# because adjacent sub-bin frequencies aren't attenuated. A wider notch
# applied twice yields ~30 dB of bin-level attenuation.
DEFAULT_NOTCH_QUALITY_FACTOR: float = 10.0
DEFAULT_NOTCH_PASSES: int = 2
DEFAULT_FILTER_ORDER: int = 4
EDGE_PAD_S: float = 1.0   # one second of reflect-padding per edge


@dataclass(frozen=True)
class PreprocessConfig:
    """Frozen config snapshot — log this with each Stage 5 run so the band
    choice is auditable.
    """
    band_hz: tuple[float, float] = DEFAULT_BAND_HZ
    notch_hz: tuple[float, ...] = DEFAULT_NOTCH_HZ
    notch_q: float = DEFAULT_NOTCH_QUALITY_FACTOR
    notch_passes: int = DEFAULT_NOTCH_PASSES
    order: int = DEFAULT_FILTER_ORDER
    edge_pad_s: float = EDGE_PAD_S


def _butter_bandpass_sos(low: float, high: float, sfreq: float,
                          order: int = DEFAULT_FILTER_ORDER) -> np.ndarray:
    nyq = sfreq / 2.0
    low = float(low)
    high = min(float(high), nyq - 1.0)
    if low <= 0 or high <= low:
        raise ValueError(f"Invalid bandpass {low}-{high} Hz at sfreq {sfreq}")
    return signal.butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")


def _notch_iir(freq: float, sfreq: float, q: float = DEFAULT_NOTCH_QUALITY_FACTOR
                ) -> tuple[np.ndarray, np.ndarray]:
    nyq = sfreq / 2.0
    if freq <= 0 or freq >= nyq:
        raise ValueError(f"Invalid notch {freq} Hz at sfreq {sfreq}")
    return signal.iirnotch(freq / nyq, q)


def bandpass(x: np.ndarray, sfreq: float, band: tuple[float, float],
             order: int = DEFAULT_FILTER_ORDER) -> np.ndarray:
    """Zero-phase Butterworth bandpass on the last axis."""
    sos = _butter_bandpass_sos(band[0], band[1], sfreq, order=order)
    return signal.sosfiltfilt(sos, x, axis=-1)


def notch(x: np.ndarray, sfreq: float, freqs: Sequence[float],
          q: float = DEFAULT_NOTCH_QUALITY_FACTOR,
          passes: int = DEFAULT_NOTCH_PASSES) -> np.ndarray:
    """Apply IIR notch filters at the given line-noise frequencies.

    `passes` repeats each notch — applying twice with Q=10 yields
    deeper bin-level attenuation than one Q=30 pass when the Welch bin
    width exceeds the notch's -3 dB bandwidth (our 0.5 s windows have
    ~2 Hz Welch bins).
    """
    y = x
    for f in freqs:
        b, a = _notch_iir(f, sfreq, q=q)
        for _ in range(max(1, passes)):
            y = signal.filtfilt(b, a, y, axis=-1)
    return y


def _reflect_pad(x: np.ndarray, n_pad: int) -> np.ndarray:
    """Reflect-pad the last axis by n_pad samples on each side."""
    if n_pad <= 0:
        return x
    pad_width = [(0, 0)] * (x.ndim - 1) + [(n_pad, n_pad)]
    return np.pad(x, pad_width, mode="reflect")


def bandpass_epoch(x: np.ndarray, sfreq: float, band: tuple[float, float],
                    *, edge_pad_s: float = EDGE_PAD_S,
                    order: int = DEFAULT_FILTER_ORDER) -> np.ndarray:
    """Bandpass a short epoch with reflect-padding to suppress edge transients.

    For ds003626 we have 4.5 s pre-epoched windows (-0.5 to +4.0 s). With
    a 1 Hz lower cutoff and a 4th-order Butterworth, the filter's settling
    time is ~3 s; our windows are too short for clean edge-free filtering.
    Reflect-padding before filtering gives the filter "data" outside the
    epoch to converge on, then we trim the pad off. This is the standard
    workaround for fixed-epoch BIDS data.
    """
    n_pad = int(round(edge_pad_s * sfreq))
    padded = _reflect_pad(x, n_pad)
    filtered = bandpass(padded, sfreq, band, order=order)
    if n_pad > 0:
        return filtered[..., n_pad:-n_pad]
    return filtered


def apply_to_epochs(x: np.ndarray, sfreq: float,
                    config: PreprocessConfig = PreprocessConfig()) -> np.ndarray:
    """Bandpass + notch on epoch data of shape (..., n_samples).

    Order: notch first (to avoid amplifying line noise through bandpass
    filter ripple), then bandpass. Both use reflect-padding via
    `bandpass_epoch` / inline padding here.
    """
    n_pad = int(round(config.edge_pad_s * sfreq))
    padded = _reflect_pad(x, n_pad)
    y = notch(padded, sfreq, config.notch_hz, q=config.notch_q,
              passes=config.notch_passes)
    y = bandpass(y, sfreq, config.band_hz, order=config.order)
    if n_pad > 0:
        return y[..., n_pad:-n_pad]
    return y


def decimate(x: np.ndarray, sfreq: float, target_sfreq: float
              ) -> tuple[np.ndarray, float]:
    """Decimate the last axis to `target_sfreq`. Returns (y, new_sfreq).

    Uses scipy.signal.decimate which applies a low-pass anti-alias filter
    automatically. Supports only integer downsample factors. Returns the
    actually-realized sfreq (target rounded to the nearest integer factor).
    """
    if target_sfreq >= sfreq:
        return x, sfreq
    factor = int(round(sfreq / target_sfreq))
    if factor <= 1:
        return x, sfreq
    y = signal.decimate(x, factor, axis=-1, zero_phase=True)
    return y, sfreq / factor
