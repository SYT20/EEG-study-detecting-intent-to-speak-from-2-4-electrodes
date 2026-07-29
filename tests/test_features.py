"""Synthetic-signal tests for src/features.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import numpy as np
    from scipy import signal as _sci  # noqa: F401
    HAS_NS = True
except ImportError:
    HAS_NS = False


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class FeatureVectorPerTrial(unittest.TestCase):
    def test_shape_and_spec_match(self):
        from features import feature_vector_per_trial
        sfreq = 256.0
        rng = np.random.default_rng(0)
        x = rng.normal(size=(10, 4, 256))
        feats, spec = feature_vector_per_trial(x, sfreq=sfreq)
        self.assertEqual(feats.shape[:-1], (10, 4))
        self.assertEqual(feats.shape[-1], spec.n_features)
        # 5 bands + 4 ratios + N psd bins
        self.assertEqual(spec.n_band_features, 5)
        self.assertEqual(spec.n_ratio_features, 4)
        self.assertGreater(spec.n_psd_features, 0)

    def test_planted_alpha_increases_band_power_feature(self):
        from features import feature_vector_per_trial
        sfreq = 256.0
        n = 256
        t = np.arange(n) / sfreq
        rng = np.random.default_rng(0)
        x_low = rng.normal(scale=0.05, size=(20, 1, n))
        x_high = x_low + np.sin(2 * np.pi * 10.0 * t)[None, None, :]
        feats_low, spec = feature_vector_per_trial(x_low, sfreq=sfreq)
        feats_high, _ = feature_vector_per_trial(x_high, sfreq=sfreq)
        alpha_idx = spec.feature_names().index("bp_alpha")
        self.assertGreater(
            feats_high[..., alpha_idx].mean(),
            feats_low[..., alpha_idx].mean() + 1.0,
            msg="bp_alpha should rise when 10 Hz tone is added",
        )

    def test_feature_names_match_count(self):
        from features import feature_vector_per_trial
        feats, spec = feature_vector_per_trial(
            np.zeros((3, 2, 256)) + 1e-5, sfreq=256.0,
        )
        self.assertEqual(len(spec.feature_names()), spec.n_features)
        self.assertEqual(feats.shape[-1], spec.n_features)


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class ChannelSelection(unittest.TestCase):
    def _make_data(self, planted_channel: int, n_trials: int = 60,
                    n_chan: int = 6, n_samples: int = 256):
        sfreq = 256.0
        t = np.arange(n_samples) / sfreq
        rng = np.random.default_rng(0)
        intent = rng.normal(scale=0.5, size=(n_trials, n_chan, n_samples))
        rest = rng.normal(scale=0.5, size=(n_trials, n_chan, n_samples))
        # Plant a 5 Hz tone in intent only on `planted_channel`
        for tr in range(n_trials):
            intent[tr, planted_channel] += 1.0 * np.sin(2 * np.pi * 5.0 * t)
        sids = ['s0'] * (n_trials // 2) + ['s1'] * (n_trials - n_trials // 2)
        names = [f'ch{i}' for i in range(n_chan)]
        return intent, rest, sfreq, names, sids

    def test_picks_planted_channel_first(self):
        from features import select_channels
        intent, rest, sfreq, names, sids = self._make_data(planted_channel=3)
        sel = select_channels(intent, rest, sfreq, band=(4.0, 8.0),
                               channel_names=names, subject_ids=sids,
                               n_select=2)
        # The planted channel should be in the top 2
        self.assertIn('ch3', sel.selected_channels,
                      msg=f"expected ch3 in top 2; got {sel.selected_channels}")

    def test_train_subject_filter_is_respected(self):
        from features import select_channels
        intent, rest, sfreq, names, sids = self._make_data(planted_channel=2,
                                                            n_trials=100)
        sel = select_channels(intent, rest, sfreq, band=(4.0, 8.0),
                               channel_names=names, subject_ids=sids,
                               n_select=2, train_subject_ids=['s0'])
        # Note must reflect the training-only filter
        self.assertIn('training subjects only', sel.note)

    def test_train_subject_filter_unknown_raises(self):
        from features import select_channels
        intent, rest, sfreq, names, sids = self._make_data(planted_channel=2)
        with self.assertRaises(ValueError):
            select_channels(intent, rest, sfreq, band=(4.0, 8.0),
                             channel_names=names, subject_ids=sids,
                             n_select=2, train_subject_ids=['NOT_A_SUBJECT'])


if __name__ == "__main__":
    unittest.main(verbosity=2)
