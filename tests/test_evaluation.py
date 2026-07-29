"""Tests for src/evaluation.py — verify LOSO CV is leakage-safe and
recovers a planted signal."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import numpy as np
    import sklearn  # noqa: F401
    from sklearn.linear_model import LogisticRegression
    HAS_SK = True
except ImportError:
    HAS_SK = False


@unittest.skipUnless(HAS_SK, "sklearn not installed")
class LosoCVBehaviour(unittest.TestCase):
    """End-to-end LOSO CV on synthetic data."""

    def _make_data(self, n_subjects=4, n_trials_per_sub=20, n_chan=6,
                    n_samples=256, n_features=8):
        rng = np.random.default_rng(0)
        n_total = n_subjects * n_trials_per_sub
        X_intent_feat = rng.normal(size=(n_total, n_chan, n_features))
        X_rest_feat = rng.normal(size=(n_total, n_chan, n_features))
        # Plant a signal on channel 2, feature 0: intent feature is
        # consistently HIGHER than rest by 2 sigma.
        X_intent_feat[:, 2, 0] += 2.0
        X_intent_raw = rng.normal(size=(n_total, n_chan, n_samples))
        X_rest_raw = rng.normal(size=(n_total, n_chan, n_samples))
        # Plant a 5 Hz tone in intent on channel 2 so channel ranking can
        # find it via band-power Cohen's d.
        t = np.arange(n_samples) / 256.0
        for tr in range(n_total):
            X_intent_raw[tr, 2] += 1.0 * np.sin(2 * np.pi * 5.0 * t)
        sids = []
        for s in range(n_subjects):
            sids.extend([f's{s}'] * n_trials_per_sub)
        return X_intent_feat, X_rest_feat, X_intent_raw, X_rest_raw, sids

    def test_recovers_planted_signal_with_forced_channels(self):
        from evaluation import loso_cv
        Xi_f, Xr_f, Xi_r, Xr_r, sids = self._make_data()
        ch_names = [f'ch{i}' for i in range(6)]
        result = loso_cv(
            X_intent_features=Xi_f, X_rest_features=Xr_f,
            X_intent_raw=Xi_r, X_rest_raw=Xr_r,
            sfreq=256.0, band=(4.0, 8.0),
            channel_names=ch_names, subject_ids=sids,
            model_factory=lambda: LogisticRegression(max_iter=1000),
            forced_channels=[2],   # the planted channel
            apply_zscore=False,
            model_name='lr_test', feature_name='all',
        )
        self.assertGreater(result.pooled_metrics['balanced_accuracy'], 0.7,
                           msg=f"should beat chance; got {result.pooled_metrics}")
        self.assertEqual(len(result.folds), 4)

    def test_each_fold_uses_correct_holdout_subject(self):
        from evaluation import loso_cv
        Xi_f, Xr_f, Xi_r, Xr_r, sids = self._make_data()
        ch_names = [f'ch{i}' for i in range(6)]
        result = loso_cv(
            X_intent_features=Xi_f, X_rest_features=Xr_f,
            X_intent_raw=Xi_r, X_rest_raw=Xr_r,
            sfreq=256.0, band=(4.0, 8.0),
            channel_names=ch_names, subject_ids=sids,
            model_factory=lambda: LogisticRegression(max_iter=1000),
            forced_channels=[2],
            apply_zscore=False,
        )
        held_out = sorted(f.held_out_subject for f in result.folds)
        self.assertEqual(held_out, ['s0', 's1', 's2', 's3'])
        # Each fold's held-out subject contributes the test trials only.
        for f in result.folds:
            self.assertEqual(f.n_test_trials, 40)   # 20 intent + 20 rest

    def test_in_fold_channel_ranking_does_not_leak(self):
        from evaluation import loso_cv
        Xi_f, Xr_f, Xi_r, Xr_r, sids = self._make_data()
        ch_names = [f'ch{i}' for i in range(6)]
        # n_select=1 forces ranking to pick the strongest channel.
        # If the in-fold ranking IS leakage-safe, the chosen channel
        # might vary across folds but accuracy should still be high
        # because the signal is consistent across all subjects.
        result = loso_cv(
            X_intent_features=Xi_f, X_rest_features=Xr_f,
            X_intent_raw=Xi_r, X_rest_raw=Xr_r,
            sfreq=256.0, band=(4.0, 8.0),
            channel_names=ch_names, subject_ids=sids,
            model_factory=lambda: LogisticRegression(max_iter=1000),
            n_select=1,
            apply_zscore=False,
        )
        # The planted channel is shared across subjects so ranking should
        # consistently pick ch2 in every fold.
        chosen = [f.selected_channels[0] for f in result.folds]
        self.assertEqual(set(chosen), {'ch2'},
                          msg=f"expected all folds to pick ch2; got {chosen}")
        self.assertGreater(result.pooled_metrics['balanced_accuracy'], 0.7)


if __name__ == '__main__':
    unittest.main(verbosity=2)
