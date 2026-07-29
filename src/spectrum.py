"""Stage 5 spectrum analysis: data-driven frequency-band discovery.

We need to choose a bandpass for the EEG without copying numbers from the
literature. Strategy:

1. For every detected pronounced trial, compute the per-channel PSD of
   the intent window and the rest window via Welch's method.
2. Pool across subjects with per-subject z-scoring (so a single subject
   with high overall power doesn't dominate).
3. At each frequency bin, run a paired sign test (intent vs rest) across
   trials. The sign test is robust to PSD's heavy-tailed distribution.
4. Identify contiguous bins where the directional difference is
   significant after FDR correction (BH).
5. Report a *defended* bandpass — the smallest contiguous range that
   covers the significant bins, padded for filter roll-off.

Output: a `BandDecision` dataclass that the Stage 5 notebook persists to
Drive and Stage 6+ imports as the canonical band.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import signal


# Welch defaults. nperseg ≈ 1 s at 256 Hz gives 1 Hz frequency resolution.
DEFAULT_WELCH_NPERSEG_S: float = 1.0
DEFAULT_WELCH_OVERLAP: float = 0.5
DEFAULT_FMIN_HZ: float = 0.5
DEFAULT_FMAX_HZ: float = 100.0
DEFAULT_BAND_PAD_HZ: float = 1.0   # roll-off pad on each side of the chosen band


@dataclass(frozen=True)
class BandDecision:
    """Output of the Stage 5 band-discovery step. Frozen so it cannot be
    mutated downstream — Stage 6+ imports this and treats it as truth.

    The (`fmin_hz`, `fmax_hz`) pair is the *operational* band — the one
    Stage 6+ uses for filtering. When the contrast is truly broadband
    (every bin significant after FDR), we select the tightest band
    around the peak effect via effect-size-driven narrowing rather than
    accepting the full search range. The full FDR-significant set is
    preserved in `significant_freqs` for documentation.
    """
    fmin_hz: float
    fmax_hz: float
    significant_freqs: tuple[float, ...]
    n_trials: int
    n_subjects: int
    peak_effect_freq_hz: float = float("nan")
    peak_effect_size: float = float("nan")
    selection_mode: str = "fdr-extent"   # or "effect-size-narrowing"
    method: str = "welch+sign-test+BH-FDR"
    notes: str = ""

    def as_band_tuple(self) -> tuple[float, float]:
        return (self.fmin_hz, self.fmax_hz)


def welch_psd(x: np.ndarray, sfreq: float,
              nperseg_s: float = DEFAULT_WELCH_NPERSEG_S,
              overlap: float = DEFAULT_WELCH_OVERLAP) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD on the last axis. Returns (freqs, psd) where psd has the
    same leading shape as `x` and last dim = freq bins.

    nperseg is clipped to len(last axis) when the segment would otherwise
    exceed the signal length (relevant for our 0.5 s windows: at 256 Hz a
    1 s nperseg becomes 0.5 s = 128 samples → 0.5 Hz resolution).
    """
    n_samples = x.shape[-1]
    nperseg = min(int(round(nperseg_s * sfreq)), n_samples)
    noverlap = int(round(nperseg * overlap))
    freqs, psd = signal.welch(x, fs=sfreq, nperseg=nperseg, noverlap=noverlap,
                              axis=-1)
    return freqs, psd


def restrict_band(freqs: np.ndarray, psd: np.ndarray,
                   fmin: float, fmax: float
                   ) -> tuple[np.ndarray, np.ndarray]:
    mask = (freqs >= fmin) & (freqs <= fmax)
    return freqs[mask], psd[..., mask]


def per_subject_zscore(psd: np.ndarray, subject_ids: 'Sequence[str]'
                        ) -> np.ndarray:
    """Z-score each trial's PSD against that subject's mean+std across
    trials. Reduces inter-subject scale variance before pooling.

    Use this only when you do NOT need to preserve a within-subject
    between-condition contrast — calling it separately on intent and rest
    erases the very intent-vs-rest difference because both end up
    centered at 0 per subject. For paired contrasts, use
    `per_subject_zscore_paired` below.

    `psd` shape: (n_trials, n_channels, n_freqs).
    Returns z-scored array of the same shape.
    """
    psd = np.asarray(psd, dtype=np.float64)
    log_psd = np.log10(psd + 1e-30)   # log to symmetrize the heavy-tail
    out = np.empty_like(log_psd)
    subject_arr = np.asarray(subject_ids)
    for sid in np.unique(subject_arr):
        idx = np.where(subject_arr == sid)[0]
        if len(idx) < 2:
            out[idx] = 0.0
            continue
        mean = log_psd[idx].mean(axis=0, keepdims=True)
        std = log_psd[idx].std(axis=0, keepdims=True)
        out[idx] = (log_psd[idx] - mean) / np.maximum(std, 1e-12)
    return out


def per_subject_zscore_paired(
    psd_intent: np.ndarray, psd_rest: np.ndarray,
    subject_ids: 'Sequence[str]',
) -> tuple[np.ndarray, np.ndarray]:
    """Z-score paired (intent, rest) PSDs using JOINT per-subject
    statistics so the within-subject intent-vs-rest contrast is preserved.

    Why this exists: an earlier version of `discover_band` z-scored intent
    and rest separately. Each became mean-zero per subject, so the
    intent-rest difference (which is exactly what we want to test) was
    removed. The fix is to compute per-subject mean and std on the
    concatenation of intent + rest and then apply the same shift to both.

    Inputs and outputs share shape (n_trials, n_channels, n_freqs).
    """
    log_intent = np.log10(np.asarray(psd_intent, dtype=np.float64) + 1e-30)
    log_rest = np.log10(np.asarray(psd_rest, dtype=np.float64) + 1e-30)
    out_i = np.empty_like(log_intent)
    out_r = np.empty_like(log_rest)
    subject_arr = np.asarray(subject_ids)
    for sid in np.unique(subject_arr):
        idx = np.where(subject_arr == sid)[0]
        if len(idx) < 2:
            out_i[idx] = 0.0
            out_r[idx] = 0.0
            continue
        combined = np.concatenate([log_intent[idx], log_rest[idx]], axis=0)
        mean = combined.mean(axis=0, keepdims=True)
        std = combined.std(axis=0, keepdims=True)
        std = np.maximum(std, 1e-12)
        out_i[idx] = (log_intent[idx] - mean) / std
        out_r[idx] = (log_rest[idx] - mean) / std
    return out_i, out_r


def paired_sign_test(intent_psd: np.ndarray, rest_psd: np.ndarray
                      ) -> np.ndarray:
    """For each (channel, frequency) bin, fraction of trials where intent
    > rest. Returns an array of shape `intent_psd.shape[1:]` with values
    in [0, 1]. 0.5 = no preference. Distance from 0.5 reflects effect size.
    """
    if intent_psd.shape != rest_psd.shape:
        raise ValueError(f"shape mismatch: {intent_psd.shape} vs {rest_psd.shape}")
    diff = intent_psd - rest_psd
    return (diff > 0).mean(axis=0)


def two_sided_p_from_sign(p_above: np.ndarray, n: int) -> np.ndarray:
    """Convert a sign-fraction (under H0 = 0.5) to a two-sided binomial
    p-value via normal approximation (n is large in practice).
    """
    if n < 1:
        return np.ones_like(p_above)
    se = np.sqrt(0.25 / n)
    z = (p_above - 0.5) / se
    # Two-sided normal-approx p-value
    from scipy.special import erfc
    return erfc(np.abs(z) / np.sqrt(2))


def benjamini_hochberg(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """BH-FDR: returns a boolean mask of bins that pass at level alpha."""
    flat = pvals.ravel()
    m = flat.size
    order = np.argsort(flat)
    ranked = flat[order]
    thresh = alpha * (np.arange(1, m + 1) / m)
    passed = ranked <= thresh
    if not passed.any():
        mask_flat = np.zeros(m, dtype=bool)
    else:
        k = np.where(passed)[0].max()
        mask_flat = np.zeros(m, dtype=bool)
        mask_flat[order[: k + 1]] = True
    return mask_flat.reshape(pvals.shape)


def cohens_d_per_bin(
    intent_z: np.ndarray, rest_z: np.ndarray,
) -> np.ndarray:
    """Per-frequency-bin signed Cohen's d on the paired z-scored log-PSD.

    `intent_z` and `rest_z` come from `per_subject_zscore_paired` and have
    shape (n_trials, n_channels, n_freqs). We pool across channels by
    averaging (the channel selection happens at Stage 7) and return one
    effect-size value per frequency bin.

    Output shape: (n_freqs,). Sign convention: positive d means intent
    has higher PSD than rest at that bin.
    """
    diff = intent_z.mean(axis=1) - rest_z.mean(axis=1)   # (n_trials, n_freqs)
    mean = diff.mean(axis=0)
    std = diff.std(axis=0)
    return mean / np.maximum(std, 1e-12)


def narrow_band_around_peak(
    freqs: np.ndarray,
    effect_sizes: np.ndarray,
    sig_mask: np.ndarray,
    *,
    relative_threshold: float = 0.5,
    max_width_hz: float = 30.0,
) -> tuple[float, float, int]:
    """Pick a tight band around the peak |effect size|.

    Algorithm:
      1. Restrict to frequencies in `sig_mask`.
      2. Find the bin with the largest |effect size|.
      3. Expand outward (left and right) as long as the expanding bins
         still pass `sig_mask` AND have |effect| ≥ `relative_threshold` ×
         peak_effect.
      4. Cap the band width at `max_width_hz`.

    Returns (fmin_hz, fmax_hz, peak_idx). Used when the FDR-significant
    range covers the entire search space — the natural fallback is to
    keep only the high-effect "core" of the contrast.
    """
    abs_eff = np.abs(effect_sizes)
    masked_eff = np.where(sig_mask, abs_eff, -np.inf)
    peak_idx = int(masked_eff.argmax())
    peak_eff = abs_eff[peak_idx]
    threshold = relative_threshold * peak_eff

    # Expand left
    lo = peak_idx
    while lo - 1 >= 0 and sig_mask[lo - 1] and abs_eff[lo - 1] >= threshold:
        lo -= 1
    # Expand right
    hi = peak_idx
    while hi + 1 < len(freqs) and sig_mask[hi + 1] and abs_eff[hi + 1] >= threshold:
        hi += 1

    fmin = float(freqs[lo])
    fmax = float(freqs[hi])
    if fmax - fmin > max_width_hz:
        # Symmetric clip around peak
        peak_freq = float(freqs[peak_idx])
        half = max_width_hz / 2.0
        fmin = max(fmin, peak_freq - half)
        fmax = min(fmax, peak_freq + half)
    return fmin, fmax, peak_idx


def discover_band(
    intent_psd: np.ndarray,
    rest_psd: np.ndarray,
    freqs: np.ndarray,
    subject_ids: 'Sequence[str]',
    *,
    alpha: float = 0.05,
    fmin_search: float = DEFAULT_FMIN_HZ,
    fmax_search: float = DEFAULT_FMAX_HZ,
    band_pad_hz: float = DEFAULT_BAND_PAD_HZ,
    effect_size_relative_threshold: float = 0.5,
    max_band_width_hz: float = 30.0,
    broadband_threshold_fraction: float = 0.8,
) -> BandDecision:
    """End-to-end band discovery.

    `intent_psd` and `rest_psd`: shape (n_trials, n_channels, n_freqs).
    Returns a BandDecision.
    """
    # Restrict to the search range
    keep = (freqs >= fmin_search) & (freqs <= fmax_search)
    freqs_r = freqs[keep]
    intent_r = intent_psd[..., keep]
    rest_r = rest_psd[..., keep]

    # PAIRED per-subject z-score: joint statistics across intent + rest
    # so the within-subject contrast is preserved (separate z-scoring
    # would centre both at zero per subject and erase the difference).
    intent_z, rest_z = per_subject_zscore_paired(intent_r, rest_r, subject_ids)

    # Sign test pooled across channels: we want a band that is significant
    # in *some* channels — Stage 7 picks which channels, Stage 5 only
    # picks frequencies. Aggregate by taking the maximum effect across
    # channels at each frequency.
    p_above = paired_sign_test(intent_z, rest_z)        # (n_chan, n_freq)
    p_below = 1.0 - p_above                             # (n_chan, n_freq)
    # For each freq, the strongest channel direction is the one furthest from 0.5
    strongest = np.maximum(p_above, p_below).max(axis=0)
    # Convert to a two-sided p-value
    pvals = two_sided_p_from_sign(strongest, n=intent_z.shape[0])
    sig_mask = benjamini_hochberg(pvals, alpha=alpha)
    sig_freqs = freqs_r[sig_mask]

    # Effect size per frequency bin — needed both for documentation and
    # for narrowing when the FDR mask is too broad.
    effect_sizes = cohens_d_per_bin(intent_z, rest_z)
    abs_eff = np.abs(effect_sizes)
    peak_idx = int(abs_eff.argmax())
    peak_freq = float(freqs_r[peak_idx])
    peak_eff = float(abs_eff[peak_idx])

    if sig_freqs.size == 0:
        return BandDecision(
            fmin_hz=float(fmin_search),
            fmax_hz=float(fmax_search),
            significant_freqs=(),
            n_trials=int(intent_psd.shape[0]),
            n_subjects=int(len(set(subject_ids))),
            peak_effect_freq_hz=peak_freq,
            peak_effect_size=peak_eff,
            selection_mode="no-significance",
            notes=(
                "no bins reached BH-FDR significance; "
                "default search-range band returned. Re-evaluate at Stage 6."
            ),
        )

    # Decide selection mode. If FDR-significant bins cover most of the
    # search range, the contrast is broadband and the FDR extent is not
    # informative — fall back to effect-size-driven narrowing around the
    # peak. Otherwise the FDR extent itself defines a tight band.
    fdr_coverage = float(sig_mask.sum() / max(1, sig_mask.size))
    if fdr_coverage >= broadband_threshold_fraction:
        fmin_chosen, fmax_chosen, _ = narrow_band_around_peak(
            freqs=freqs_r,
            effect_sizes=effect_sizes,
            sig_mask=sig_mask,
            relative_threshold=effect_size_relative_threshold,
            max_width_hz=max_band_width_hz,
        )
        selection_mode = "effect-size-narrowing"
        notes = (
            f"FDR significance covered {fdr_coverage*100:.0f}% of bins (≥ "
            f"{broadband_threshold_fraction*100:.0f}% threshold) — band "
            f"narrowed around peak |d|={peak_eff:.2f} at {peak_freq:.1f} Hz. "
            f"Bins kept where |d| ≥ {effect_size_relative_threshold:.2f} × peak."
        )
    else:
        fmin_chosen = max(fmin_search, float(sig_freqs.min()) - band_pad_hz)
        fmax_chosen = min(fmax_search, float(sig_freqs.max()) + band_pad_hz)
        selection_mode = "fdr-extent"
        notes = ""

    return BandDecision(
        fmin_hz=fmin_chosen,
        fmax_hz=fmax_chosen,
        significant_freqs=tuple(float(f) for f in sig_freqs),
        n_trials=int(intent_psd.shape[0]),
        n_subjects=int(len(set(subject_ids))),
        peak_effect_freq_hz=peak_freq,
        peak_effect_size=peak_eff,
        selection_mode=selection_mode,
        notes=notes,
    )
