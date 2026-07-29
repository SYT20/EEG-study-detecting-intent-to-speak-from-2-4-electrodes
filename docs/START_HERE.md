# Start here — how to run what's built so far

**Status as of 2026-04-24:** Stages 1 and 2 are complete and approved. Stage 3 (dataset acquisition) is scripted but must run in Google Colab because it downloads ~30–60 GB into Google Drive.

## What exists right now

```
IntentToSpeak/
├── docs/
│   ├── stage1_label_definition.md   ← Stage 1: problem framing, label, leakage invariants
│   ├── stage2_dataset_shortlist.md  ← Stage 2: ranking + decision (ds006104 primary + ds003626 ablation)
│   ├── stage2_discovery_report.md   ← Stage 2 supporting evidence (verified + UNVERIFIED fields)
│   └── START_HERE.md                ← this file
├── notebooks/
│   └── stage3_acquisition.ipynb     ← Stage 3: download + BIDS integrity inspection (run in Colab)
├── src/
│   ├── config.py                    ← single source of truth for paths, datasets, window lengths
│   ├── epoching.py                  ← Stage 1 §5 invariants enforced as code
│   └── logging_utils.py             ← per-stage append-only markdown + JSONL logger
├── tests/
│   └── test_epoching.py             ← 16 stdlib-only unit tests for the leakage invariants
└── .env                             ← HF_READ_TOKEN
```

Tests pass locally with zero dependencies:
```
python3 -m unittest tests.test_epoching -v
```

## How to start Stage 3 (dataset acquisition)

1. **Copy this project to Drive.** Upload the folder to `MyDrive/IntentToSpeak/`. The notebook expects to find `MyDrive/IntentToSpeak/src/` and writes data into `MyDrive/IntentToSpeak/data/raw/…`.
2. **Open `notebooks/stage3_acquisition.ipynb` in Colab.** Runtime → change runtime type → CPU is fine (no GPU needed for downloading).
3. **Run all cells top to bottom.** Section 0 installs deps and mounts Drive; a helper cell configures `aws s3 sync` with 32 parallel workers (tune `DOWNLOAD_WORKERS` at the top of that cell — 64–128 is reasonable on a paid Colab). §1 does a two-phase pull of `ds006104`: Phase A fetches metadata only (~tens of MB), then picks `N_PRIMARY_SUBJECTS = 8` subjects (filtered to the 2021 cohort), and Phase B fetches only their `sub-XX/eeg/` folders — MRI, fMRI, derivatives, and archives are excluded globally. §3 does the same for `ds003626` with `N_ABLATION_SUBJECTS = 6`. Every download is resumable; re-running a cell skips files already on disk. Raise the `N_*_SUBJECTS` constants to scale up (16 / 10 for the full cohorts) or drop to 2 for a pipeline smoke-test.
4. **Check the gate summary at the end.** If any blocking check fails, the notebook raises `SystemExit` — fix the reported issue before moving to Stage 4.
5. **Read the generated `logs/stage3_acquisition_report.md`** on Drive. It records every trial-type distribution, column schema, channel type, and stim→phoneme latency measurement. That file is what Stage 4 planning feeds on.

## Load-bearing questions Stage 3 must close

- `ds006104`: which `trial_type` values mark **TMS-free control/catch trials**? (Paper says 40/run are non-stimulated, but the exact label string is only in `events.tsv`.)
- `ds006104`: what is the 5th-percentile stimulus→phoneme latency? Our `[−500, 0) ms` intent window overlaps the stimulus if this is `< 0.5 s`. The notebook prints this distribution.
- `ds003626`: does `channels.tsv` mark EXG7 and EXG8 as `EMG` (usable as onset proxy) or `EOG` (not useful)? This decides whether `ds003626` can contribute a real cross-language ablation or only a cue-locked side analysis.

## Low-cost first run (optional)

If you just want to smoke-test the notebook without committing to the full download:

- Comment out the full-download cells in §1 and §3.
- Uncomment the `openneuro.download(..., include=['sub-01/**', 'sub-02/**', ...])` block in §1.1.
- Do the same trick in §3 for `ds003626`.

That pulls ~5 GB and is enough to exercise every inspection cell.

## What happens after Stage 3

With the report in hand, Stage 4 becomes a short notebook:
- Load config.
- Point the data loader at ds006104 using the `trial_type` value the report identified for control trials.
- Pass the Stage 1 §5 invariants at the smoke-test level — produce one `intent` window and one `rest` window for subject 1, trial 1, and assert no leakage.

Then Stages 5 onward (frequency-range discovery, artifact control, features, baselines) follow. The pipeline order is pinned in `/Users/…/.claude/…/memory/feedback_training_order.md`.
