"""Synthetic-signal tests for src/topo.py."""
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
class BandPowerPerTrial(unittest.TestCase):
    def test_returns_one_scalar_per_trial_channel(self):
        from topo import band_power_per_trial
        x = np.random.default_rng(0).normal(size=(20, 4, 256))
        bp = band_power_per_trial(x, sfreq=256.0, fmin=8.0, fmax=12.0)
        self.assertEqual(bp.shape, (20, 4))

    def test_picks_up_planted_alpha(self):
        from topo import band_power_per_trial
        sfreq = 256.0
        n = 256
        t = np.arange(n) / sfreq
        rng = np.random.default_rng(0)
        # Channel 0 has alpha, channel 1 doesn't
        ch0 = np.sin(2 * np.pi * 10 * t) + 0.1 * rng.normal(size=n)
        ch1 = 0.1 * rng.normal(size=n)
        x = np.stack([ch0, ch1], axis=0)[None, :, :]   # (1, 2, n)
        bp = band_power_per_trial(x, sfreq=sfreq, fmin=8.0, fmax=12.0)
        self.assertGreater(bp[0, 0], bp[0, 1] * 5,
                           msg=f"alpha channel should have >>5x band power; got {bp}")


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class ChannelCohensD(unittest.TestCase):
    def test_planted_intent_higher_yields_positive_d(self):
        from topo import per_channel_cohens_d
        rng = np.random.default_rng(0)
        n_trials, n_chan = 50, 4
        # Use lognormal to mimic always-positive band power (PSD).
        intent = rng.lognormal(mean=2.0, sigma=0.5, size=(n_trials, n_chan))
        intent[:, 0] *= 3.0   # multiplicative boost on channel 0 only
        rest = rng.lognormal(mean=2.0, sigma=0.5, size=(n_trials, n_chan))
        sids = ['s0'] * (n_trials // 2) + ['s1'] * (n_trials - n_trials // 2)
        d = per_channel_cohens_d(intent, rest, sids)
        self.assertEqual(d.shape, (n_chan,))
        self.assertGreater(d[0], 0.5,
                           msg=f"channel 0 should have d>0.5, got {d}")
        for c in (1, 2, 3):
            self.assertLess(abs(d[c]), 0.4,
                            msg=f"channel {c} should be near 0, got d={d[c]}")

    def test_no_difference_yields_near_zero(self):
        from topo import per_channel_cohens_d
        rng = np.random.default_rng(0)
        # Lognormal so log10() is well-defined; same distribution for both.
        intent = rng.lognormal(mean=2.0, sigma=0.5, size=(60, 3))
        rest = rng.lognormal(mean=2.0, sigma=0.5, size=(60, 3))
        sids = ['s0'] * 30 + ['s1'] * 30   # need >=2 subjects for non-zero z
        d = per_channel_cohens_d(intent, rest, sids)
        self.assertTrue(np.all(np.abs(d) < 0.4),
                        msg=f"no-effect d should be near 0, got {d}")


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class ChannelEffectsEnd2End(unittest.TestCase):
    def test_picks_up_per_channel_band_offset(self):
        from topo import channel_effects
        sfreq = 256.0
        n_trials, n_chan, n_samples = 40, 3, 256
        rng = np.random.default_rng(0)
        t = np.arange(n_samples) / sfreq
        intent = rng.normal(scale=0.5, size=(n_trials, n_chan, n_samples))
        rest = rng.normal(scale=0.5, size=(n_trials, n_chan, n_samples))
        # Plant a 10 Hz tone in intent on channel 0 only
        for tr in range(n_trials):
            intent[tr, 0] += 1.0 * np.sin(2 * np.pi * 10.0 * t)
        names = ["A1", "A2", "A3"]
        sids = ['s0'] * 20 + ['s1'] * 20
        effects = channel_effects(intent, rest, sfreq, (8.0, 12.0), names, sids)
        self.assertEqual(len(effects), 3)
        d = {e.channel_name: e.cohens_d for e in effects}
        self.assertGreater(d["A1"], 0.5,
                           msg=f"A1 should pick up the planted tone, got {d}")


@unittest.skipUnless(HAS_NS, "numpy/scipy not installed")
class GroupAggregation(unittest.TestCase):
    def test_group_effects_aggregates_correctly(self):
        from topo import ChannelEffect, group_effects, CHANNEL_GROUPS
        # Build dummy effects: only channels in left_frontal have d=1.0
        effects = []
        for name in CHANNEL_GROUPS["left_frontal"]:
            effects.append(ChannelEffect(name, 1.0, 0.0, 0.0))
        for name in CHANNEL_GROUPS["right_parietal"][:5]:
            effects.append(ChannelEffect(name, 0.0, 0.0, 0.0))
        groups = group_effects(effects)
        self.assertAlmostEqual(groups["left_frontal"]["mean_d"], 1.0, places=2)
        self.assertEqual(groups["left_frontal"]["peak_channel"], "A1")
        self.assertAlmostEqual(groups["right_parietal"]["mean_d"], 0.0, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
