"""Tests for src/metrics.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import numpy as np
    import sklearn  # noqa: F401
    HAS_SK = True
except ImportError:
    HAS_SK = False


@unittest.skipUnless(HAS_SK, "sklearn not installed")
class MetricsBasic(unittest.TestCase):
    def test_perfect_predictions(self):
        from metrics import balanced_accuracy, roc_auc, f1, false_positive_rate
        y = np.array([0, 0, 1, 1])
        self.assertEqual(balanced_accuracy(y, y), 1.0)
        self.assertEqual(f1(y, y), 1.0)
        self.assertEqual(roc_auc(y, y.astype(float)), 1.0)
        self.assertEqual(false_positive_rate(y, y), 0.0)

    def test_chance_predictions(self):
        from metrics import balanced_accuracy
        y_true = np.array([0, 1, 0, 1, 0, 1])
        y_pred = np.array([1, 0, 1, 0, 1, 0])   # all wrong
        self.assertEqual(balanced_accuracy(y_true, y_pred), 0.0)

    def test_fpr_no_negatives(self):
        from metrics import false_positive_rate
        y = np.array([1, 1, 1])
        self.assertTrue(np.isnan(false_positive_rate(y, y)))

    def test_summary_returns_all_keys(self):
        from metrics import summary
        y = np.array([0, 1, 0, 1, 0, 1])
        out = summary(y, y.astype(float), y)
        for key in ('balanced_accuracy', 'roc_auc', 'f1',
                    'false_positive_rate', 'n', 'n_positive'):
            self.assertIn(key, out)
        self.assertEqual(out['n'], 6)
        self.assertEqual(out['n_positive'], 3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
