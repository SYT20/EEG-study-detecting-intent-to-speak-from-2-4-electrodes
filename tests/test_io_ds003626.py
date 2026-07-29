"""Stdlib-only tests for the ds003626 events.dat parser.

Run with:  python -m unittest tests/test_io_ds003626.py
"""
from __future__ import annotations

import pickle
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# We avoid importing numpy at module load — tests build small synthetic
# arrays via numpy when present. If numpy is missing in the test env, skip.
try:
    import numpy as _np  # noqa: F401
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

from io_ds003626 import (  # noqa: E402
    CONDITION_PRONOUNCED,
    EVENTS_DAT_NCOLS,
    TrialIndex,
    filter_pronounced,
    list_available_sessions,
    list_available_subjects,
    load_events_dat,
    session_files,
)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class EventsDatParser(unittest.TestCase):
    """Verify the parser against synthetic events.dat files matching the
    Stage 3-verified schema (numpy int64, shape (n, 4)).
    """

    def setUp(self):
        import numpy as np
        # 5 trials, mixed conditions. Mapping per Nieto's data_processing.py:
        # 0=PRONOUNCED, 1=INNER, 2=VISUALIZED. Col 3 is the SESSION NUMBER
        # (1-indexed), not a validity flag.
        self.arr = np.array(
            [
                [10000, 0, 0, 1],   # pronounced (cond=0), word 0, ses 1
                [20000, 1, 1, 1],   # inner       (cond=1), word 1, ses 1
                [30000, 2, 2, 1],   # visualized  (cond=2), word 2, ses 1
                [40000, 3, 0, 1],   # pronounced  (cond=0), word 3, ses 1
                [50000, 0, 1, 1],   # inner       (cond=1), word 0, ses 1
            ],
            dtype=np.int64,
        )
        self.tmpdir = tempfile.TemporaryDirectory()
        self.path = Path(self.tmpdir.name) / "sub-01_ses-01_events.dat"
        with self.path.open("wb") as f:
            pickle.dump(self.arr, f)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_parses_to_trial_index_list(self):
        rows = load_events_dat(self.path, subject_id="sub-01", session_id="ses-01")
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(isinstance(r, TrialIndex) for r in rows))

    def test_columns_decoded_correctly(self):
        rows = load_events_dat(self.path, subject_id="sub-01", session_id="ses-01")
        self.assertEqual(rows[0].trial_start_sample, 10000)
        self.assertEqual(rows[0].word_class, 0)
        self.assertEqual(rows[0].condition, CONDITION_PRONOUNCED)
        self.assertEqual(rows[0].session_num, 1)
        self.assertTrue(rows[0].is_pronounced)
        # Row 1 is inner (cond=1) — NOT pronounced
        self.assertFalse(rows[1].is_pronounced)

    def test_subject_and_session_passthrough(self):
        rows = load_events_dat(self.path, subject_id="sub-09", session_id="ses-03")
        self.assertEqual(rows[0].subject_id, "sub-09")
        self.assertEqual(rows[0].session_id, "ses-03")

    def test_filter_pronounced_keeps_pronounced_only(self):
        rows = load_events_dat(self.path, subject_id="sub-01", session_id="ses-01")
        pron = filter_pronounced(rows)
        # Rows 0 and 3 are pronounced (cond=0). No validity check anymore.
        self.assertEqual(len(pron), 2)
        self.assertEqual([t.trial_idx_in_session for t in pron], [0, 3])
        self.assertTrue(all(t.is_pronounced for t in pron))

    def test_wrong_shape_raises(self):
        import numpy as np
        bad = np.array([[1, 2, 3]], dtype=np.int64)  # only 3 cols
        bad_path = Path(self.tmpdir.name) / "bad_events.dat"
        with bad_path.open("wb") as f:
            pickle.dump(bad, f)
        with self.assertRaises(ValueError):
            load_events_dat(bad_path, subject_id="sub-01", session_id="ses-01")

    def test_non_array_raises(self):
        path = Path(self.tmpdir.name) / "notarr.dat"
        with path.open("wb") as f:
            pickle.dump({"some": "dict"}, f)
        with self.assertRaises(ValueError):
            load_events_dat(path, subject_id="sub-01", session_id="ses-01")


class PathHelpers(unittest.TestCase):
    """`session_files` is pure path math — no real fif files needed."""

    def test_session_files_emits_canonical_names(self):
        root = Path("/data/raw/ds003626")
        paths = session_files(root, "sub-04", "ses-02")
        self.assertEqual(
            paths["events"],
            root / "derivatives" / "sub-04" / "ses-02" / "sub-04_ses-02_events.dat",
        )
        self.assertEqual(
            paths["eeg_epo"],
            root / "derivatives" / "sub-04" / "ses-02" / "sub-04_ses-02_eeg-epo.fif",
        )
        self.assertEqual(
            paths["exg_epo"],
            root / "derivatives" / "sub-04" / "ses-02" / "sub-04_ses-02_exg-epo.fif",
        )
        self.assertEqual(
            paths["baseline_epo"],
            root / "derivatives" / "sub-04" / "ses-02" / "sub-04_ses-02_baseline-epo.fif",
        )

    def test_listers_handle_missing_root(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(list_available_subjects(Path(d)), [])
            self.assertEqual(list_available_sessions(Path(d), "sub-01"), [])

    def test_listers_walk_real_layout(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for sub in ("sub-01", "sub-02"):
                for ses in ("ses-01", "ses-02"):
                    (root / "derivatives" / sub / ses).mkdir(parents=True)
            # Throw in some non-matching siblings to make sure we filter:
            (root / "derivatives" / "README").touch()
            (root / "derivatives" / "sub-01" / "scratch").mkdir()
            self.assertEqual(list_available_subjects(root), ["sub-01", "sub-02"])
            self.assertEqual(
                list_available_sessions(root, "sub-01"), ["ses-01", "ses-02"]
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
