"""Stage 1 §5 invariants as unit tests. Stdlib-only so they run anywhere.

Run with:  python -m unittest tests/test_epoching.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epoching import (  # noqa: E402
    LeakageError,
    OnsetEvent,
    Window,
    assert_fit_on_train_only,
    assert_intent_before_onset,
    assert_rest_far_from_events,
    assert_subjectwise_split,
    make_intent_window,
    make_rest_window,
)


ONSET = OnsetEvent(subject_id="sub-01", trial_idx=0, onset_s=10.000, trial_type="repeat")


class WindowShape(unittest.TestCase):
    def test_half_open_zero_length_rejected(self):
        with self.assertRaises(ValueError):
            Window("sub-01", 0, 1.0, 1.0, 1, "intent")

    def test_half_open_negative_length_rejected(self):
        with self.assertRaises(ValueError):
            Window("sub-01", 0, 1.0, 0.5, 1, "intent")

    def test_label_must_be_binary(self):
        with self.assertRaises(ValueError):
            Window("sub-01", 0, 1.0, 1.5, 2, "intent")


class IntentInvariant(unittest.TestCase):
    def test_intent_ending_at_onset_is_ok(self):
        # stop == onset is legal because the window is half-open
        w = make_intent_window(ONSET, window_ms=(-500, 0))
        self.assertAlmostEqual(w.stop_s, ONSET.onset_s, places=9)
        self.assertAlmostEqual(w.duration_s, 0.5, places=9)

    def test_intent_ending_after_onset_rejected_by_constructor(self):
        with self.assertRaises(LeakageError):
            make_intent_window(ONSET, window_ms=(-500, 100))

    def test_zero_length_intent_rejected(self):
        with self.assertRaises(LeakageError):
            make_intent_window(ONSET, window_ms=(-500, -500))

    def test_manual_window_past_onset_trips_assertion(self):
        bad = Window("sub-01", 0, 9.6, 10.1, 1, "intent")
        with self.assertRaises(LeakageError):
            assert_intent_before_onset(bad, ONSET)


class RestInvariant(unittest.TestCase):
    def setUp(self):
        self.onsets = [
            OnsetEvent("sub-01", 0, 10.0, "repeat"),
            OnsetEvent("sub-01", 1, 20.0, "repeat"),
        ]

    def test_rest_far_from_onsets_accepted(self):
        # 2.5 s before onset 0, duration 0.5 s → stops at 7.8 s, well before 8.0
        w = make_rest_window(
            subject_id="sub-01",
            trial_idx=0,
            rest_start_s=7.3,
            length_ms=500,
            onsets=self.onsets,
            min_distance_s=2.0,
        )
        self.assertEqual(w.label, 0)

    def test_rest_overlapping_forbidden_zone_rejected(self):
        # 1.0 s before onset 0 falls inside the ±2 s forbidden zone
        with self.assertRaises(LeakageError):
            make_rest_window(
                subject_id="sub-01",
                trial_idx=0,
                rest_start_s=9.0,
                length_ms=500,
                onsets=self.onsets,
                min_distance_s=2.0,
            )

    def test_rest_right_at_boundary_rejected(self):
        # rest_stop at onset_s - 2.0 exactly is still overlapping (strict <)
        # rest_stop > forbidden_start means overlap; we set it to just inside.
        with self.assertRaises(LeakageError):
            make_rest_window(
                subject_id="sub-01",
                trial_idx=0,
                rest_start_s=7.6,   # stops at 8.1s, which is > 8.0 boundary
                length_ms=500,
                onsets=self.onsets,
                min_distance_s=2.0,
            )

    def test_rest_far_after_last_onset_accepted(self):
        # well after onset 1 + 2 s
        w = make_rest_window(
            subject_id="sub-01",
            trial_idx=99,
            rest_start_s=25.0,
            length_ms=500,
            onsets=self.onsets,
            min_distance_s=2.0,
        )
        self.assertEqual(w.label, 0)

    def test_other_subject_onsets_ignored(self):
        # onset for sub-02 shouldn't affect sub-01's rest-window legality
        onsets = self.onsets + [OnsetEvent("sub-02", 0, 9.5, "repeat")]
        w = make_rest_window(
            subject_id="sub-01",
            trial_idx=0,
            rest_start_s=7.0,   # far from sub-01's events; sub-02's onset at 9.5 would overlap if we checked across subjects
            length_ms=500,
            onsets=onsets,
            min_distance_s=2.0,
        )
        self.assertEqual(w.label, 0)


class SplitInvariants(unittest.TestCase):
    def test_disjoint_subjects_accepted(self):
        assert_subjectwise_split(["sub-01", "sub-02"], ["sub-03", "sub-04"])

    def test_overlap_rejected(self):
        with self.assertRaises(LeakageError):
            assert_subjectwise_split(["sub-01", "sub-02"], ["sub-02", "sub-03"])


class TransformFitInvariants(unittest.TestCase):
    def test_fit_on_train_ok(self):
        assert_fit_on_train_only(["sub-01", "sub-02"], ["sub-01", "sub-02", "sub-03"])

    def test_fit_on_test_rejected(self):
        with self.assertRaises(LeakageError):
            assert_fit_on_train_only(["sub-01", "sub-04"], ["sub-01", "sub-02", "sub-03"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
