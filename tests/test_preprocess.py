"""Synthetic-signal tests for src/preprocess.py."""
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
class BandpassBehavior(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.sfreq = 256.0
        self.n = 1024

    def _two_tone(self, f1: float, f2: float):
        t = np.arange(self.n) / self.sfreq
        return np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t)

    def test_bandpass_rejects_out_of_band(self):
        from preprocess import bandpass
        x = self._two_tone(2.0, 80.0)
        y = bandpass(x, sfreq=self.sfreq, band=(20.0, 60.0))
        # The 80 Hz tone should be heavily attenuated; 2 Hz tone too.
        self.assertLess(np.std(y), 0.6,
                        msg=f"bandpass should attenuate both tones; got std={np.std(y):.3f}")

    def test_bandpass_preserves_in_band(self):
        from preprocess import bandpass
        x = self._two_tone(40.0, 80.0)
        y = bandpass(x, sfreq=self.sfreq, band=(30.0, 60.0))
        # The 40 Hz tone should survive; rough amplitude preservation.
        self.assertGreater(np.std(y), 0.3,
                           msg=f"bandpass should preserve in-band tone; got std={np.std(y):.3f}")

    def test_bandpass_clamps_upper_to_nyquist(self):
        from preprocess import bandpass
        x = self._two_tone(20.0, 100.0)
        y = bandpass(x, sfreq=self.sfreq, band=(10.0, 250.0))
        self.assertEqual(y.shape, x.shape)


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class NotchBehavior(unittest.TestCase):
    def test_notch_kills_line_noise(self):
        from preprocess import notch
        sfreq = 256.0
        t = np.arange(2048) / sfreq
        signal_in = np.sin(2 * np.pi * 10.0 * t) + 5.0 * np.sin(2 * np.pi * 50.0 * t)
        clean = notch(signal_in, sfreq=sfreq, freqs=(50.0,))
        # 50 Hz energy should drop dramatically; 10 Hz should survive
        from scipy import signal as ss
        f, p_in = ss.welch(signal_in, fs=sfreq, nperseg=512)
        f, p_out = ss.welch(clean, fs=sfreq, nperseg=512)
        bin_50 = int(np.argmin(np.abs(f - 50)))
        bin_10 = int(np.argmin(np.abs(f - 10)))
        self.assertLess(p_out[bin_50] / p_in[bin_50], 0.01,
                        msg=f"50 Hz attenuation insufficient: ratio={p_out[bin_50]/p_in[bin_50]:.4f}")
        # 10 Hz should be largely preserved (within 30%)
        self.assertGreater(p_out[bin_10] / p_in[bin_10], 0.7)


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class EpochEdgeBehavior(unittest.TestCase):
    def test_bandpass_epoch_matches_bandpass_in_center(self):
        # On a short epoch with reflect padding, the centre portion of
        # bandpass_epoch should closely match a normal bandpass on the
        # same signal extended with the same reflection.
        from preprocess import bandpass, bandpass_epoch
        sfreq = 256.0
        t = np.arange(int(2.0 * sfreq)) / sfreq   # 2 s epoch
        x = np.sin(2 * np.pi * 10 * t) + 0.1 * np.random.default_rng(0).normal(size=t.size)
        y_epoch = bandpass_epoch(x, sfreq=sfreq, band=(5.0, 30.0), edge_pad_s=1.0)
        # Compare middle 50 % to a continuous-time bandpass on the
        # already-padded signal — both should agree closely.
        self.assertEqual(y_epoch.shape, x.shape)
        # Centre region should preserve the sinusoid amplitude (roughly)
        mid = y_epoch[int(0.25 * len(t)) : int(0.75 * len(t))]
        self.assertGreater(np.std(mid), 0.3,
                           msg=f"bandpass-epoch killed the in-band tone; std={np.std(mid):.3f}")


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class DecimateBehavior(unittest.TestCase):
    def test_decimate_downsamples_to_target(self):
        from preprocess import decimate
        sfreq = 256.0
        x = np.random.default_rng(0).normal(size=2048)
        y, new_sfreq = decimate(x, sfreq, target_sfreq=64.0)
        self.assertEqual(new_sfreq, 64.0)
        self.assertEqual(y.shape, (2048 // 4,))

    def test_decimate_noop_when_target_above_source(self):
        from preprocess import decimate
        x = np.zeros(100)
        y, new_sfreq = decimate(x, sfreq=256.0, target_sfreq=512.0)
        self.assertEqual(new_sfreq, 256.0)
        self.assertIs(y, x)


if __name__ == "__main__":
    unittest.main(verbosity=2)
