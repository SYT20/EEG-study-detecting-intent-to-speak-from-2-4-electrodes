"""Stage 7 feature extraction.

Per the directive (Stage 7 spec), each trial gets:
1. Band power per canonical band (delta, theta, alpha, beta, gamma).
2. Discrete power-spectrum bins.
3. Ratios between band powers.

All features are computed *per channel* on each trial's window, then we
expose helpers to subselect to the 2–4 channels chosen at Stage 7's
channel-selection step. Numerics: scipy.signal.welch on the last axis.

Stage 1 leakage rule: this module does NOT z-score, baseline-correct,
or learn anything. Any per-subject normalization happens at Stage 9
inside the cross-validation fold so it cannot leak across train/test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


# Canonical EEG bands. Stage 5 chose 4-8 Hz as the primary band — these
# are kept here as standard refs for feature ratios.
CANONICAL_BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


@dataclass(frozen=True)
class FeatureSpec:
    """Frozen description of which features were computed. Persist this
    alongside any feature tensor so Stage 8+ knows what each column means.
    """
    band_names: tuple[str, ...]
    band_edges_hz: tuple[tuple[float, float], ...]
    ratio_pairs: tuple[tuple[str, str], ...]
    psd_bin_edges_hz: tuple[float, ...]    # the frequencies of the kept PSD bins
    nperseg_s: float
    sfreq_hz: float

    @property
    def n_band_features(self) -> int:
        return len(self.band_names)

    @property
    def n_ratio_features(self) -> int:
        return len(self.ratio_pairs)

    @property
    def n_psd_features(self) -> int:
        return len(self.psd_bin_edges_hz)

    def feature_names(self) -> list[str]:
        names = [f"bp_{b}" for b in self.band_names]
        names += [f"ratio_{a}_over_{b}" for a, b in self.ratio_pairs]
        names += [f"psd_{f:.0f}Hz" for f in self.psd_bin_edges_hz]
        return names

    @property
    def n_features(self) -> int:
        return self.n_band_features + self.n_ratio_features + self.n_psd_features


# ---------------------------------------------------------------------------
# Per-trial feature computation
# ---------------------------------------------------------------------------
def _welch(x: np.ndarray, sfreq: float, nperseg_s: float
            ) -> tuple[np.ndarray, np.ndarray]:
    n = x.shape[-1]
    nperseg = min(int(round(nperseg_s * sfreq)), n)
    noverlap = int(nperseg * 0.5)
    return signal.welch(x, fs=sfreq, nperseg=nperseg, noverlap=noverlap, axis=-1)


def band_powers(x: np.ndarray, sfreq: float,
                 bands: dict[str, tuple[float, float]] = CANONICAL_BANDS,
                 nperseg_s: float = 1.0) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Per-channel band power per band.

    Returns:
      powers: {band_name -> ndarray of shape `x.shape[:-1]`}
      freqs:  Welch frequency axis (n_freqs,)
      psd:    full PSD array of shape `x.shape[:-1] + (n_freqs,)`
    """
    freqs, psd = _welch(x, sfreq, nperseg_s)
    powers: dict[str, np.ndarray] = {}
    for name, (fmin, fmax) in bands.items():
        in_band = (freqs >= fmin) & (freqs <= fmax)
        if not in_band.any():
            raise ValueError(f"Band {name} ({fmin}-{fmax}) has no Welch bins at sfreq {sfreq}")
        powers[name] = psd[..., in_band].mean(axis=-1)
    return powers, freqs, psd


def feature_vector_per_trial(
    x: np.ndarray,
    sfreq: float,
    *,
    bands: dict[str, tuple[float, float]] = CANONICAL_BANDS,
    ratio_pairs: tuple[tuple[str, str], ...] = (
        ("theta", "alpha"),
        ("alpha", "beta"),
        ("theta", "beta"),
        ("beta",  "gamma"),
    ),
    psd_keep_band: tuple[float, float] | None = (1.0, 45.0),
    nperseg_s: float = 1.0,
) -> tuple[np.ndarray, FeatureSpec]:
    """Compute (band powers + ratios + raw PSD bins) for a trial tensor.

    Input shape: `(n_trials, n_channels, n_samples)`.
    Output:
      features: `(n_trials, n_channels, n_features)` log-power features
      spec:     FeatureSpec describing the feature layout.

    Log-transform is applied to band powers and PSD bins (PSDs are
    heavy-tailed; log makes them better-conditioned for linear models).
    Ratios are taken on the LINEAR powers, then logged.
    """
    if x.ndim != 3:
        raise ValueError(f"x must be (n_trials, n_channels, n_samples); got {x.shape}")

    powers, freqs, psd = band_powers(x, sfreq, bands=bands, nperseg_s=nperseg_s)

    band_names = tuple(bands.keys())
    band_edges = tuple(bands.values())
    bp = np.stack([np.log10(powers[b] + 1e-30) for b in band_names], axis=-1)
    # bp shape: (n_trials, n_channels, n_bands)

    # Ratios: log10(power_a / power_b) = log_a - log_b
    ratio_arrays = []
    for a, b in ratio_pairs:
        if a not in powers or b not in powers:
            raise ValueError(f"Ratio pair ({a},{b}) references undefined band")
        ratio = np.log10(powers[a] + 1e-30) - np.log10(powers[b] + 1e-30)
        ratio_arrays.append(ratio)
    ratios = np.stack(ratio_arrays, axis=-1) if ratio_arrays else np.zeros(
        bp.shape[:-1] + (0,)
    )

    # PSD bins: log10 of the kept frequencies
    if psd_keep_band is None:
        kept_mask = np.zeros_like(freqs, dtype=bool)
    else:
        kept_mask = (freqs >= psd_keep_band[0]) & (freqs <= psd_keep_band[1])
    kept_psd = np.log10(psd[..., kept_mask] + 1e-30)
    kept_freqs = freqs[kept_mask]

    features = np.concatenate([bp, ratios, kept_psd], axis=-1)
    spec = FeatureSpec(
        band_names=band_names,
        band_edges_hz=band_edges,
        ratio_pairs=ratio_pairs,
        psd_bin_edges_hz=tuple(float(f) for f in kept_freqs),
        nperseg_s=nperseg_s,
        sfreq_hz=sfreq,
    )
    return features, spec


# ---------------------------------------------------------------------------
# Channel selection — data-driven, leakage-safe
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ChannelSelection:
    """Records which channels were selected and how, for audit."""
    selected_channels: tuple[str, ...]
    selected_indices: tuple[int, ...]
    method: str
    score_per_channel: tuple[float, ...]
    note: str = ""


def rank_channels_by_separability(
    x_intent: np.ndarray,
    x_rest: np.ndarray,
    sfreq: float,
    band: tuple[float, float],
    channel_names: 'Sequence[str]',
    subject_ids: 'Sequence[str]',
) -> tuple[np.ndarray, np.ndarray]:
    """Score each channel by within-subject |Cohen's d| of band power
    between intent and rest, averaged across subjects.

    Returns:
      ranking: sorted channel indices, best (highest |d|) first
      scores:  per-channel mean |d| across subjects (aligned to channel index)

    Why per-subject-then-mean (not pooled-over-subjects |d|): two subjects
    with opposite-sign effects would cancel under pooling but would
    average to a moderate score when computed per-subject. We want
    channels that are consistently discriminative *within* each subject.
    """
    from topo import band_power_per_trial   # local import to avoid cycles
    bp_i = band_power_per_trial(x_intent, sfreq, band[0], band[1])  # (n_trials, n_chan)
    bp_r = band_power_per_trial(x_rest, sfreq, band[0], band[1])
    log_i = np.log10(bp_i + 1e-30)
    log_r = np.log10(bp_r + 1e-30)
    sids = np.asarray(subject_ids)
    per_subject_abs_d = []
    for s in np.unique(sids):
        idx = np.where(sids == s)[0]
        if len(idx) < 2:
            continue
        diff = log_i[idx] - log_r[idx]                  # (n_trials_s, n_chan)
        mean = diff.mean(axis=0)
        std = np.maximum(diff.std(axis=0), 1e-12)
        per_subject_abs_d.append(np.abs(mean / std))
    if not per_subject_abs_d:
        raise ValueError("Need at least one subject with >=2 trials")
    scores = np.mean(per_subject_abs_d, axis=0)         # (n_chan,)
    ranking = np.argsort(-scores)                       # descending
    return ranking, scores


def select_channels(
    x_intent: np.ndarray,
    x_rest: np.ndarray,
    sfreq: float,
    band: tuple[float, float],
    channel_names: 'Sequence[str]',
    subject_ids: 'Sequence[str]',
    *,
    n_select: int = 4,
    train_subject_ids: 'Sequence[str] | None' = None,
) -> ChannelSelection:
    """Pick the top `n_select` channels by mean per-subject |Cohen's d|.

    LEAKAGE-SAFE: if `train_subject_ids` is given, the ranking is computed
    *only on those subjects* and applied to all data. Stage 9 will pass
    its training-fold subject IDs here so test-set subjects cannot
    influence channel selection. If `train_subject_ids` is None we use
    all subjects (acceptable only for exploratory Stage 7 visuals; never
    for evaluation).
    """
    if train_subject_ids is not None:
        train_set = set(train_subject_ids)
        keep = np.array([s in train_set for s in subject_ids])
        if keep.sum() == 0:
            raise ValueError(
                f"No trials found for any of the training subjects "
                f"{sorted(train_set)}; cannot rank channels."
            )
        x_i = x_intent[keep]
        x_r = x_rest[keep]
        sids = [s for s, k in zip(subject_ids, keep) if k]
        note = f"ranking computed on training subjects only: {sorted(train_set)}"
    else:
        x_i = x_intent
        x_r = x_rest
        sids = list(subject_ids)
        note = "ranking computed on ALL subjects (exploratory; not for evaluation)"

    ranking, scores = rank_channels_by_separability(
        x_intent=x_i, x_rest=x_r, sfreq=sfreq, band=band,
        channel_names=channel_names, subject_ids=sids,
    )
    chosen_idx = tuple(int(i) for i in ranking[:n_select])
    chosen_names = tuple(channel_names[i] for i in chosen_idx)
    return ChannelSelection(
        selected_channels=chosen_names,
        selected_indices=chosen_idx,
        method="mean_per_subject_abs_cohens_d_on_log_band_power",
        score_per_channel=tuple(float(s) for s in scores),
        note=note,
    )
