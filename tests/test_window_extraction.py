"""Tests for src/window_extraction.py — verify window→slice math."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

from epoching import Window  # noqa: E402


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class WindowSlicing(unittest.TestCase):
    def setUp(self):
        # 4.5-second epoch at 256 Hz, tmin = -0.5 s
        self.sfreq = 256.0
        self.tmin = -0.5
        self.n_samples = int(round(4.5 * self.sfreq)) + 1   # = 1153
        self.eeg = np.arange(self.n_samples, dtype=float)[None, :]   # 1 channel, ramp

    def _slice(self, w):
        from window_extraction import _window_to_slice
        return _window_to_slice(w, self.sfreq, self.tmin, self.n_samples)

    def test_intent_window_at_onset(self):
        # Intent: [t_onset - 0.5, t_onset). With t_onset = 1.0 s, slice
        # should be [(1.0 - (-0.5)) * 256 - 128, ((1.0 - (-0.5)) * 256))
        # i.e. [256, 384) in samples.
        w = Window("sub-01", 0, 0.5, 1.0, label=1, source="intent")
        s = self._slice(w)
        self.assertEqual(s.start, int(np.ceil((0.5 - self.tmin) * self.sfreq)))
        self.assertEqual(s.stop, int(np.ceil((1.0 - self.tmin) * self.sfreq)))
        self.assertEqual(s.stop - s.start, 128)   # 500 ms at 256 Hz

    def test_extract_returns_equal_length_intent_and_rest(self):
        from window_extraction import extract_trial_eeg
        intent = Window("sub-01", 0, 0.5, 1.0, label=1, source="intent")
        rest = Window("sub-01", 0, -0.5, 0.0, label=0, source="rest")
        i, r = extract_trial_eeg(self.eeg, self.sfreq, self.tmin, intent, rest)
        self.assertEqual(i.shape, r.shape)
        self.assertEqual(i.shape[-1], 128)

    def test_collapsed_window_raises(self):
        from window_extraction import _window_to_slice
        # tmin = -0.5; if window is [-1, -0.6] both before tmin, slice
        # collapses to empty.
        w = Window("sub-01", 0, -1.0, -0.6, label=0, source="rest")
        with self.assertRaises(ValueError):
            _window_to_slice(w, self.sfreq, self.tmin, self.n_samples)

    def test_clips_window_extending_past_epoch_end(self):
        from window_extraction import _window_to_slice
        # epoch ends at tmin + (n_samples - 1)/sfreq ≈ 4.0 s; window
        # ending at 5.0 s should clip to n_samples
        w = Window("sub-01", 0, 3.5, 5.0, label=1, source="intent")
        s = self._slice(w)
        self.assertEqual(s.stop, self.n_samples)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class BaselineSampling(unittest.TestCase):
    """Pin Stage 5 amendment 001: rest windows sampled from neutral baseline."""

    def test_non_overlapping_when_capacity_allows(self):
        from window_extraction import sample_baseline_windows
        # 15 s baseline at 256 Hz = 3840 samples; 30 non-overlapping 128-sample windows
        bl = np.tile(np.arange(3840, dtype=float), (4, 1))   # 4 channels, 3840 samples
        rng = np.random.default_rng(0)
        windows = sample_baseline_windows(bl, length_samples=128, n_windows=10, rng=rng)
        self.assertEqual(windows.shape, (10, 4, 128))
        # Non-overlapping starts: every window's first sample value should
        # be a multiple of 128 (since baseline_data was a ramp).
        starts = windows[:, 0, 0].astype(int)
        self.assertTrue(np.all(starts % 128 == 0))
        self.assertEqual(len(np.unique(starts)), 10)

    def test_evenly_spaced_when_overcrowded(self):
        from window_extraction import sample_baseline_windows
        bl = np.zeros((4, 3840))
        windows = sample_baseline_windows(bl, length_samples=128,
                                            n_windows=60, rng=np.random.default_rng(0))
        self.assertEqual(windows.shape, (60, 4, 128))

    def test_invalid_lengths_raise(self):
        from window_extraction import sample_baseline_windows
        bl = np.zeros((4, 100))
        with self.assertRaises(ValueError):
            sample_baseline_windows(bl, length_samples=200, n_windows=1)
        with self.assertRaises(ValueError):
            sample_baseline_windows(bl, length_samples=0, n_windows=1)

    def test_requires_2d_input(self):
        from window_extraction import sample_baseline_windows
        bl_3d = np.zeros((1, 4, 100))
        with self.assertRaises(ValueError):
            sample_baseline_windows(bl_3d, length_samples=10, n_windows=1)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class StackTrials(unittest.TestCase):
    def test_stack_assembles_tensors(self):
        from window_extraction import TrialEEG, stack_trials
        trials = [
            TrialEEG(
                subject_id=f"sub-{i:02d}",
                session_id="ses-01",
                trial_idx=i,
                sfreq_hz=256.0,
                intent=np.zeros((4, 128)) + i,
                rest=np.zeros((4, 128)) + 100 + i,
                t_onset_s=1.0 + 0.01 * i,
            )
            for i in range(5)
        ]
        Xi, Xr, sids, _ = stack_trials(trials)
        self.assertEqual(Xi.shape, (5, 4, 128))
        self.assertEqual(Xr.shape, (5, 4, 128))
        self.assertEqual(sids, [f"sub-{i:02d}" for i in range(5)])

    def test_stack_rejects_mismatched_shapes(self):
        from window_extraction import TrialEEG, stack_trials
        trials = [
            TrialEEG("s", "ses-01", 0, 256.0,
                     np.zeros((4, 128)), np.zeros((4, 128)), 1.0),
            TrialEEG("s", "ses-01", 1, 256.0,
                     np.zeros((4, 64)),  np.zeros((4, 64)),  1.0),   # different shape
        ]
        with self.assertRaises(ValueError):
            stack_trials(trials)


if __name__ == "__main__":
    unittest.main(verbosity=2)
