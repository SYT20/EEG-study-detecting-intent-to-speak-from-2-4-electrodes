"""Tests for the EMG voicing-onset detector. Synthetic signals only — runs
in any environment with numpy + scipy.

Run with:  python -m unittest tests/test_onset_detection.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import numpy as np
    from scipy import signal as _scipy_signal  # noqa: F401
    HAS_NUMPY_SCIPY = True
except ImportError:
    HAS_NUMPY_SCIPY = False


@unittest.skipUnless(HAS_NUMPY_SCIPY, "numpy/scipy not installed")
class EnvelopeAndDetection(unittest.TestCase):
    """End-to-end synthetic-trial tests."""

    def setUp(self):
        # Reproducible RNG
        self.rng = np.random.default_rng(0)
        self.sfreq = 256.0
        self.tmin = -0.5
        self.tmax = 4.0
        self.n_samples = int(round((self.tmax - self.tmin) * self.sfreq)) + 1

    def _trial_with_burst(self, burst_t_s: float, burst_dur_s: float = 0.4,
                           burst_amp: float = 5.0, noise_std: float = 1.0) -> np.ndarray:
        """Make a 1-channel synthetic EMG trace.

        Background: white noise of `noise_std`. Burst: 80 Hz sinusoid with
        envelope amplitude `burst_amp` over [burst_t_s, burst_t_s + burst_dur_s].
        """
        t = np.linspace(self.tmin, self.tmax, self.n_samples, endpoint=True)
        x = self.rng.normal(0.0, noise_std, size=self.n_samples)
        in_burst = (t >= burst_t_s) & (t < burst_t_s + burst_dur_s)
        x[in_burst] += burst_amp * np.sin(2 * np.pi * 80.0 * t[in_burst])
        return x

    def test_detects_clean_burst(self):
        from onset_detection import detect_trial_onset
        x = self._trial_with_burst(burst_t_s=1.0)
        result = detect_trial_onset(x, sfreq=self.sfreq, tmin=self.tmin)
        self.assertTrue(result.detected, msg=f"expected detection, got {result}")
        # Onset should land within ~80 ms of the true burst start
        self.assertLess(abs(result.t_onset_s - 1.0), 0.08,
                        msg=f"detected at {result.t_onset_s}, expected near 1.0")

    def test_no_burst_returns_no_detection(self):
        from onset_detection import detect_trial_onset
        # Pure noise across the whole epoch — should not cross a 4σ threshold
        # built on the same noise distribution often enough to pass min_persist.
        x = self.rng.normal(0.0, 1.0, size=self.n_samples)
        result = detect_trial_onset(x, sfreq=self.sfreq, tmin=self.tmin,
                                      threshold_k=6.0)  # extra-strict
        self.assertFalse(result.detected, msg=f"got spurious detection: {result}")

    def test_burst_outside_search_window_not_detected(self):
        from onset_detection import detect_trial_onset
        # Burst before search window starts (search_s default = (0.2, 2.5))
        x = self._trial_with_burst(burst_t_s=-0.4, burst_dur_s=0.3)
        result = detect_trial_onset(x, sfreq=self.sfreq, tmin=self.tmin)
        self.assertFalse(result.detected,
                         msg="should not detect a pre-cue burst as voicing")

    def test_raw_signal_spike_LIMITATION_does_leak_through(self):
        # KNOWN LIMITATION (documented in onset_detection.py module docstring):
        # a single-sample raw-signal spike (electrode pop, line-noise click)
        # produces a >40 ms envelope bump after bandpass + Hilbert + smoothing,
        # so the persistence filter does NOT reject it. Spike rejection must
        # happen at Stage 5 preprocessing (median filter) BEFORE this detector
        # runs. This test pins that behaviour so anyone changing the chain
        # has to update Stage 5 if they make the detector spike-robust.
        from onset_detection import detect_trial_onset
        x = self.rng.normal(0.0, 1.0, size=self.n_samples)
        spike_idx = int((1.0 - self.tmin) * self.sfreq)
        x[spike_idx] += 50.0
        result = detect_trial_onset(x, sfreq=self.sfreq, tmin=self.tmin)
        self.assertTrue(result.detected, msg='spike envelope should leak through')
        self.assertLess(abs(result.t_onset_s - 1.0), 0.1,
                        msg=f'spike fires at ~1.0s; got {result.t_onset_s}')

    def test_persistence_filter_rejects_short_envelope_blip(self):
        # The persistence filter operates on the ENVELOPE. Build an envelope
        # directly (skipping the bandpass+Hilbert chain) where a 5-sample
        # blip (~20 ms at 256 Hz, < 25 ms persistence) sits before a sustained
        # rise — the detector must skip the blip and fire on the sustained one.
        from onset_detection import detect_onset_in_envelope
        env = np.full(self.n_samples, 0.1)
        # 5-sample blip at t=1.0 s — below 25 ms persistence at 256 Hz
        blip_start = int((1.0 - self.tmin) * self.sfreq)
        env[blip_start:blip_start + 5] = 5.0
        # Sustained rise at t=1.5 s lasting 200 ms
        sus_start = int((1.5 - self.tmin) * self.sfreq)
        sus_n = int(0.2 * self.sfreq)
        env[sus_start:sus_start + sus_n] = 5.0
        result = detect_onset_in_envelope(env=env, sfreq=self.sfreq, tmin=self.tmin)
        self.assertTrue(result.detected)
        self.assertGreater(result.t_onset_s, 1.3,
                           msg=f'fired on the blip at {result.t_onset_s}, not the sustained rise')

    def test_two_channel_input_uses_max_envelope(self):
        from onset_detection import detect_trial_onset
        x1 = self._trial_with_burst(burst_t_s=1.5)  # later burst
        x2 = self._trial_with_burst(burst_t_s=0.6)  # earlier burst
        emg = np.stack([x1, x2], axis=0)
        result = detect_trial_onset(emg, sfreq=self.sfreq, tmin=self.tmin)
        self.assertTrue(result.detected)
        self.assertLess(abs(result.t_onset_s - 0.6), 0.1,
                        msg=f"should detect earliest channel, got {result.t_onset_s}")

    def test_threshold_k_scales_sensitivity(self):
        from onset_detection import detect_trial_onset
        x = self._trial_with_burst(burst_t_s=1.0, burst_amp=2.0, noise_std=1.0)
        # Low burst amp + strict threshold → no detect
        strict = detect_trial_onset(x, sfreq=self.sfreq, tmin=self.tmin, threshold_k=10.0)
        # Same data with permissive threshold → detect
        loose = detect_trial_onset(x, sfreq=self.sfreq, tmin=self.tmin, threshold_k=2.0)
        self.assertFalse(strict.detected)
        self.assertTrue(loose.detected)


@unittest.skipUnless(HAS_NUMPY_SCIPY, "numpy/scipy not installed")
class BandpassEdgeCases(unittest.TestCase):
    def test_bandpass_clamps_upper_to_nyquist(self):
        from onset_detection import bandpass
        # Request 250 Hz at sfreq 256 — should clamp to 127 (nyq − 1)
        x = np.random.default_rng(0).normal(size=2048)
        y = bandpass(x, sfreq=256.0, band=(30.0, 250.0))
        self.assertEqual(y.shape, x.shape)

    def test_bandpass_rejects_invalid_low(self):
        from onset_detection import bandpass
        with self.assertRaises(ValueError):
            bandpass(np.zeros(1024), sfreq=256.0, band=(0.0, 100.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
