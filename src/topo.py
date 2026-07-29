"""Stage 6 spatial topography utilities.

Given per-trial EEG tensors (intent, rest) and a frequency band, compute
per-channel band power and per-channel paired Cohen's d (intent − rest).
The result tells us *where* on the scalp the contrast lives — the single
most powerful artifact-control diagnostic for short-window EEG.

Why this matters for Stage 6:
  - **Cortical theta (4-8 Hz)** concentrates over **frontal midline** (Fz,
    FCz, Cz). If our 4-8 Hz effect lights up there, it is plausibly
    attentional/cognitive theta tied to cue processing.
  - **EMG bleed-through** concentrates over **frontotemporal / jaw**
    (F7/F8, FT7/FT8, T7/T8) where face muscles are closest to the
    electrodes. A diffuse but right- and front-of-head pattern strongly
    suggests EMG contamination.
  - **Slow drift / impedance shifts** produce **diffuse, random** spatial
    patterns with no anatomical structure.

So the signature we look for at 4-8 Hz: a tight cluster over Cz/Fz with
positive d would support a real theta finding. Anything else flags the
result as needing more careful interpretation before Stage 7-8.

This module stays scipy-only at import time; MNE is imported lazily in
the topomap-plotting helper.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class ChannelEffect:
    """Per-channel intent-vs-rest summary at a single band."""
    channel_name: str
    cohens_d: float
    intent_logpsd_mean: float
    rest_logpsd_mean: float


def band_power_per_trial(
    x: np.ndarray, sfreq: float, fmin: float, fmax: float,
    nperseg_s: float = 1.0,
) -> np.ndarray:
    """Mean PSD inside [fmin, fmax] for each (trial, channel).

    Uses Welch on the last axis. Returns shape (n_trials, n_channels) —
    one band-power scalar per (trial, channel).
    """
    n_samples = x.shape[-1]
    nperseg = min(int(round(nperseg_s * sfreq)), n_samples)
    noverlap = int(nperseg * 0.5)
    freqs, psd = signal.welch(x, fs=sfreq, nperseg=nperseg, noverlap=noverlap, axis=-1)
    in_band = (freqs >= fmin) & (freqs <= fmax)
    if not in_band.any():
        raise ValueError(f"No frequency bins in [{fmin}, {fmax}] at sfreq {sfreq}")
    return psd[..., in_band].mean(axis=-1)


def per_channel_cohens_d(
    intent_band_power: np.ndarray,
    rest_band_power: np.ndarray,
    subject_ids: Sequence[str],
) -> np.ndarray:
    """Per-channel signed Cohen's d on log band power, paired by trial.

    Inputs both shape (n_trials, n_channels). Per-subject z-scoring is
    applied jointly across intent + rest (preserves contrast). Sign:
    positive d means intent > rest in that channel.
    """
    if intent_band_power.shape != rest_band_power.shape:
        raise ValueError(
            f"shape mismatch: {intent_band_power.shape} vs {rest_band_power.shape}"
        )
    log_i = np.log10(intent_band_power + 1e-30)
    log_r = np.log10(rest_band_power + 1e-30)
    # Joint per-subject z-score so the within-subject contrast survives.
    sids = np.asarray(subject_ids)
    out_i = np.empty_like(log_i)
    out_r = np.empty_like(log_r)
    for s in np.unique(sids):
        idx = np.where(sids == s)[0]
        if len(idx) < 2:
            out_i[idx] = 0.0
            out_r[idx] = 0.0
            continue
        combined = np.concatenate([log_i[idx], log_r[idx]], axis=0)
        mean = combined.mean(axis=0, keepdims=True)
        std = np.maximum(combined.std(axis=0, keepdims=True), 1e-12)
        out_i[idx] = (log_i[idx] - mean) / std
        out_r[idx] = (log_r[idx] - mean) / std
    diff = out_i - out_r                       # (n_trials, n_channels)
    mean = diff.mean(axis=0)                   # (n_channels,)
    std = np.maximum(diff.std(axis=0), 1e-12)
    return mean / std


def channel_effects(
    intent_data: np.ndarray,
    rest_data: np.ndarray,
    sfreq: float,
    band: tuple[float, float],
    channel_names: Sequence[str],
    subject_ids: Sequence[str],
) -> list[ChannelEffect]:
    """End-to-end per-channel band-power Cohen's d for one band."""
    if len(channel_names) != intent_data.shape[1]:
        raise ValueError(
            f"channel_names has {len(channel_names)} entries but data has "
            f"{intent_data.shape[1]} channels"
        )
    bp_i = band_power_per_trial(intent_data, sfreq, band[0], band[1])
    bp_r = band_power_per_trial(rest_data, sfreq, band[0], band[1])
    d = per_channel_cohens_d(bp_i, bp_r, subject_ids)

    log_i_mean = np.log10(bp_i + 1e-30).mean(axis=0)
    log_r_mean = np.log10(bp_r + 1e-30).mean(axis=0)
    return [
        ChannelEffect(
            channel_name=name,
            cohens_d=float(d_i),
            intent_logpsd_mean=float(li),
            rest_logpsd_mean=float(lr),
        )
        for name, d_i, li, lr in zip(channel_names, d, log_i_mean, log_r_mean)
    ]


def top_k_channels(effects: 'Sequence[ChannelEffect]', k: int = 10
                    ) -> list[ChannelEffect]:
    """Sort by absolute effect size, return top k."""
    return sorted(effects, key=lambda e: abs(e.cohens_d), reverse=True)[:k]


# ---------------------------------------------------------------------------
# Anatomical channel groups (BioSemi 128 montage A/B/C/D quadrant labels).
# ---------------------------------------------------------------------------
# We classify channels by the FIRST LETTER + position in the BioSemi
# convention so we can ask "does the effect concentrate in a known
# anatomical region?" without needing MNE positions.
#
# Group definitions follow the BioSemi 128 montage diagram:
#   A1-A32: left frontal & central
#   B1-B32: right frontal & central
#   C1-C32: right parietal & temporal
#   D1-D32: left parietal & temporal
# We further split central from frontal by sub-range — this is approximate
# but good enough for an artifact triage. The full topomap (mne) gives
# the visually authoritative answer.

CHANNEL_GROUPS: dict[str, tuple[str, ...]] = {
    "left_frontal":   tuple(f"A{i}" for i in range(1, 11)),
    "left_central":   tuple(f"A{i}" for i in range(11, 21)),
    "left_parietal":  tuple(f"A{i}" for i in range(21, 33)) + tuple(f"D{i}" for i in range(1, 11)),
    "right_frontal":  tuple(f"B{i}" for i in range(1, 11)),
    "right_central":  tuple(f"B{i}" for i in range(11, 21)),
    "right_parietal": tuple(f"B{i}" for i in range(21, 33)) + tuple(f"C{i}" for i in range(1, 11)),
    "left_temporal":  tuple(f"D{i}" for i in range(11, 21)),
    "right_temporal": tuple(f"C{i}" for i in range(11, 21)),
    "occipital":      tuple(f"D{i}" for i in range(21, 33)) + tuple(f"C{i}" for i in range(21, 33)),
}


def group_effects(
    effects: 'Sequence[ChannelEffect]',
) -> dict[str, dict[str, float]]:
    """Aggregate per-channel effects into anatomical groups.

    Returns a dict mapping group name -> {n, mean_d, max_abs_d, peak_channel}.
    A group with high mean_d *and* low cross-channel variance suggests a
    coherent anatomical effect; a group with high max_abs_d but near-zero
    mean_d suggests an isolated outlier.
    """
    out: dict[str, dict[str, float]] = {}
    by_name = {e.channel_name: e for e in effects}
    for group, names in CHANNEL_GROUPS.items():
        members = [by_name[n] for n in names if n in by_name]
        if not members:
            out[group] = {"n": 0}
            continue
        ds = np.array([m.cohens_d for m in members])
        peak = max(members, key=lambda m: abs(m.cohens_d))
        out[group] = {
            "n": int(len(members)),
            "mean_d": float(ds.mean()),
            "max_abs_d": float(np.abs(ds).max()),
            "peak_channel": peak.channel_name,
            "peak_d": float(peak.cohens_d),
        }
    return out
