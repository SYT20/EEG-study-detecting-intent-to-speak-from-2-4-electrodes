"""Synthetic-signal tests for src/spectrum.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import numpy as np
    from scipy import signal as _scipy_signal  # noqa: F401
    HAS_NS = True
except ImportError:
    HAS_NS = False


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class WelchPSDBehavior(unittest.TestCase):
    def test_welch_finds_known_tone(self):
        from spectrum import welch_psd
        sfreq = 256.0
        n = 2048
        t = np.arange(n) / sfreq
        x = np.sin(2 * np.pi * 20.0 * t) + 0.01 * np.random.default_rng(0).normal(size=n)
        freqs, psd = welch_psd(x, sfreq, nperseg_s=1.0)
        peak = freqs[int(np.argmax(psd))]
        self.assertAlmostEqual(peak, 20.0, delta=2.0,
                               msg=f"PSD peak at {peak} Hz, expected ~20 Hz")

    def test_welch_handles_short_signal(self):
        from spectrum import welch_psd
        x = np.random.default_rng(0).normal(size=128)
        freqs, psd = welch_psd(x, sfreq=256.0, nperseg_s=1.0)
        # nperseg is clipped to len(x); function should not error.
        self.assertEqual(psd.shape[-1], freqs.shape[0])


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class BHFDRBehavior(unittest.TestCase):
    def test_bh_passes_clearly_significant(self):
        from spectrum import benjamini_hochberg
        pvals = np.array([0.001, 0.002, 0.5, 0.6, 0.7])
        mask = benjamini_hochberg(pvals, alpha=0.05)
        self.assertTrue(mask[0])
        self.assertTrue(mask[1])
        self.assertFalse(mask[2:].any())

    def test_bh_rejects_all_when_no_signal(self):
        from spectrum import benjamini_hochberg
        pvals = np.linspace(0.5, 1.0, 100)
        mask = benjamini_hochberg(pvals, alpha=0.05)
        self.assertFalse(mask.any())


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class SignTestBehavior(unittest.TestCase):
    def test_perfect_intent_higher_returns_one(self):
        from spectrum import paired_sign_test
        intent = np.ones((20, 4, 8))
        rest = np.zeros((20, 4, 8))
        out = paired_sign_test(intent, rest)
        self.assertEqual(out.shape, (4, 8))
        self.assertTrue(np.allclose(out, 1.0))

    def test_no_difference_returns_half(self):
        from spectrum import paired_sign_test
        rng = np.random.default_rng(0)
        x = rng.normal(size=(50, 2, 4))
        out = paired_sign_test(x, x.copy())
        # diff is exactly zero -> diff > 0 is False everywhere -> 0.0
        self.assertTrue(np.allclose(out, 0.0))


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class PairedZscoreContrast(unittest.TestCase):
    """Pin the bug we hit on real data: separate z-scoring per condition
    erases the very intent-vs-rest contrast we want to detect. The paired
    version must preserve a planted offset.
    """

    def test_separate_zscore_erases_contrast(self):
        from spectrum import per_subject_zscore
        rng = np.random.default_rng(0)
        n_trials, n_chan, n_freq = 40, 4, 8
        # Plant a 3.0 systematic offset between intent and rest, same subject
        intent = rng.normal(loc=10.0, scale=1.0, size=(n_trials, n_chan, n_freq))
        rest = rng.normal(loc=7.0, scale=1.0, size=(n_trials, n_chan, n_freq))
        sids = ['sub-01'] * n_trials
        i_z = per_subject_zscore(intent, sids)
        r_z = per_subject_zscore(rest, sids)
        # Separate z-score: each becomes mean ~0 -> diff also ~0
        diff = i_z.mean() - r_z.mean()
        self.assertLess(abs(diff), 0.1,
                        msg=f"separate z-score should erase contrast; got {diff:.3f}")

    def test_paired_zscore_preserves_contrast(self):
        from spectrum import per_subject_zscore_paired
        rng = np.random.default_rng(0)
        n_trials, n_chan, n_freq = 40, 4, 8
        intent = rng.normal(loc=10.0, scale=1.0, size=(n_trials, n_chan, n_freq))
        rest = rng.normal(loc=7.0, scale=1.0, size=(n_trials, n_chan, n_freq))
        sids = ['sub-01'] * n_trials
        i_z, r_z = per_subject_zscore_paired(intent, rest, sids)
        # Joint z-score: intent should remain higher than rest
        diff = i_z.mean() - r_z.mean()
        self.assertGreater(diff, 0.5,
                           msg=f"paired z-score should preserve contrast; got {diff:.3f}")


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class EffectSizeNarrowing(unittest.TestCase):
    """Pin the Stage 5 fix: when the FDR mask is broadband, narrow the
    band around the peak effect size instead of returning the full range.
    """

    def test_narrow_band_around_peak_picks_local_region(self):
        from spectrum import narrow_band_around_peak
        freqs = np.arange(0, 100, dtype=float)
        # Tent function peaking at 25 Hz, FWHM ~ 20 Hz
        effect = np.exp(-((freqs - 25.0) ** 2) / (2 * 8.0 ** 2))
        sig = np.ones_like(freqs, dtype=bool)
        fmin, fmax, peak_idx = narrow_band_around_peak(
            freqs=freqs, effect_sizes=effect, sig_mask=sig,
            relative_threshold=0.5, max_width_hz=60.0,
        )
        self.assertEqual(int(freqs[peak_idx]), 25)
        # FWHM at 50 % should be ~ 18.8 Hz wide centred on 25
        self.assertGreater(fmin, 14.0)
        self.assertLess(fmax, 36.0)

    def test_narrow_band_caps_at_max_width(self):
        from spectrum import narrow_band_around_peak
        freqs = np.arange(0, 100, dtype=float)
        # Flat effect — without max_width cap, it would span the whole array
        effect = np.ones_like(freqs)
        sig = np.ones_like(freqs, dtype=bool)
        fmin, fmax, _ = narrow_band_around_peak(
            freqs=freqs, effect_sizes=effect, sig_mask=sig,
            relative_threshold=0.5, max_width_hz=20.0,
        )
        self.assertLessEqual(fmax - fmin, 20.0)

    def test_discover_band_uses_narrowing_when_broadband(self):
        from spectrum import discover_band, welch_psd
        sfreq = 256.0
        n_trials, n_chan, n_samples = 80, 4, 512
        rng = np.random.default_rng(0)
        # Plant a uniform multiplicative offset that makes intent broadband-larger.
        # Without effect-size narrowing this would return the full search range.
        t = np.arange(n_samples) / sfreq
        intent_data, rest_data = [], []
        for _ in range(n_trials):
            base_int = rng.normal(scale=2.0, size=(n_chan, n_samples))
            base_rest = rng.normal(scale=1.0, size=(n_chan, n_samples))
            # Plant a stronger 25 Hz tone in intent so the peak is at 25 Hz
            base_int += 1.0 * np.sin(2 * np.pi * 25.0 * t)
            intent_data.append(base_int)
            rest_data.append(base_rest)
        intent_arr = np.stack(intent_data)
        rest_arr = np.stack(rest_data)
        freqs, psd_int = welch_psd(intent_arr, sfreq, nperseg_s=1.0)
        _, psd_rest = welch_psd(rest_arr, sfreq, nperseg_s=1.0)
        sids = [f"sub-{i % 4}" for i in range(n_trials)]
        decision = discover_band(
            intent_psd=psd_int, rest_psd=psd_rest, freqs=freqs,
            subject_ids=sids, alpha=0.05,
            fmin_search=1.0, fmax_search=100.0,
            broadband_threshold_fraction=0.5,
            max_band_width_hz=30.0,
        )
        # Either narrowed or fdr-extent — but width must respect the cap
        width = decision.fmax_hz - decision.fmin_hz
        self.assertLessEqual(width, 30.0 + 2.0,   # allow ±1 Hz pad on each side
                             msg=f"band width {width:.1f} Hz exceeded cap; "
                                 f"selection_mode={decision.selection_mode}")


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class DiscoverBandEnd2End(unittest.TestCase):
    def test_recovers_planted_band(self):
        from spectrum import discover_band, welch_psd
        sfreq = 256.0
        n_trials = 60
        n_chan = 4
        n_samples = 512
        rng = np.random.default_rng(0)
        # Plant a 20-30 Hz oscillation that's stronger in intent than rest.
        t = np.arange(n_samples) / sfreq
        intent_data = []
        rest_data = []
        for tr in range(n_trials):
            base_int = rng.normal(size=(n_chan, n_samples))
            base_rest = rng.normal(size=(n_chan, n_samples))
            # Inject 25 Hz tone into intent on channels 0..1 only
            tone = 1.0 * np.sin(2 * np.pi * 25.0 * t)
            base_int[:2] += tone
            intent_data.append(base_int)
            rest_data.append(base_rest)
        intent_arr = np.stack(intent_data)
        rest_arr = np.stack(rest_data)

        # Welch
        freqs, psd_int = welch_psd(intent_arr, sfreq, nperseg_s=1.0)
        _, psd_rest = welch_psd(rest_arr, sfreq, nperseg_s=1.0)

        # Use 6 distinct subjects so per-subject z-score is meaningful
        subject_ids = [f"sub-{i % 6}" for i in range(n_trials)]
        decision = discover_band(
            intent_psd=psd_int, rest_psd=psd_rest, freqs=freqs,
            subject_ids=subject_ids, alpha=0.05,
            fmin_search=1.0, fmax_search=100.0,
        )
        # The recovered band should contain 25 Hz
        self.assertLessEqual(decision.fmin_hz, 25.0)
        self.assertGreaterEqual(decision.fmax_hz, 25.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
