# Detecting Intent-to-Speak from 2–4 EEG Electrodes

**Can the 500 ms *before* someone speaks be distinguished from rest, using only 2–4 scalp electrodes?**

This repository contains a complete, leakage-audited EEG study answering that question on public
data — the full protocol, the code, the unit tests, the notebooks, the amendment trail, and the
conclusion the evidence actually supports.

[![Tests](https://img.shields.io/badge/tests-82%20passing-brightgreen)](tests/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Dataset](https://img.shields.io/badge/data-OpenNeuro%20ds003626-orange)](https://openneuro.org/datasets/ds003626)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](requirements.txt)

---

## TL;DR — what the experiments showed

> **With 2–4 EEG electrodes, a reproducible pre-speech state is detectable well above chance —
> but the dominant component is task engagement, not a sharply localized speech-intent marker.**

Three measured facts hold that sentence up:

| # | Finding | Evidence |
|---|---------|----------|
| 1 | **Something is decodable.** A 4-channel SVM-RBF reaches **bAcc 0.801 / AUC 0.874** on held-out subjects (LOSO, no per-user calibration). 2 channels cost only 0.023 bAcc. | Stage 8, Stage 11 |
| 2 | **But most of it isn't speech.** The same pipeline run on *silent inner-speech* trials reaches bAcc **0.749** — the speech-specific lift is only **+0.052**. ~94 % of the discrimination is shared with non-speech cognitive engagement. | Stage 11 ablation |
| 3 | **And it isn't in speech-motor cortex.** The discriminative channels are **right-posterior / temporal / occipital**. Forcing the classifier onto canonical left-frontal-central speech-motor channels drops bAcc to **0.650**. | Stage 6, Stage 8 |

At a deployment-realistic **FPR ≤ 5 %, recall is 42.9 %** — a solid research result, not yet a
single-modality product trigger.

This study did **not** show pure intent-to-speak detection. It showed *pre-speech-engagement-state*
detection containing a small, real, speech-specific component. The full reasoning is in
[`docs/stage12_conclusion.md`](docs/stage12_conclusion.md).

---

## System design

![System design](results/figures/system_design_full.png)

![Summary](results/figures/system_design_summary.png)

---

## Headline results

All numbers from **leakage-safe leave-one-subject-out CV** across 6 subjects — channel ranking and
per-subject z-score statistics are fit on training subjects only, *inside* each fold.

| Configuration | bAcc | AUC | FPR | Stage |
|---|---|---|---|---|
| **SVM-RBF, 4 channels (data-driven), full features** | **0.801** | **0.874** | 0.227 | 8 |
| Logistic Regression, 4 channels, full features | 0.782 | 0.860 | 0.231 | 8 |
| SVM-RBF, 2 channels (top-2 data-driven) | 0.778 | 0.857 | 0.257 | 11 |
| Inner-speech-as-intent (no audible speaking) | 0.749 | 0.819 | 0.274 | 11 |
| Theta only (4–8 Hz band power) | 0.724 | 0.794 | 0.396 | 11 |
| Forced left-motor anatomy (A1/A4/A13/A19) | 0.650 | 0.710 | 0.358 | 8 |
| ROC operating point at FPR ≤ 5 % | recall 0.429 | — | 0.049 | 11 |

<table>
<tr>
<td width="50%"><img src="results/figures/stage11_roc_curve.png" alt="ROC curve"></td>
<td width="50%"><img src="results/figures/stage6_topomap_primary_band.png" alt="Topography"></td>
</tr>
<tr>
<td><em>ROC — pronounced intent vs neutral baseline (LOSO, 6 subjects).</em></td>
<td><em>Per-channel Cohen's d at 4–8 Hz. The effect is right-posterior, not left-frontal-central.</em></td>
</tr>
</table>

More figures — per-band topographies, the pronounced-vs-inner contrast, and the intent-vs-rest
spectrum — are in [`results/`](results/RESULTS.md).

---

## Why this result is trustworthy

The headline number of a low-channel EEG study is only as good as its leakage controls. This project
pinned them **in code before any data was downloaded**, and enforced them with unit tests:

- **Half-open intent window** `[t_onset − 500 ms, t_onset)` — no sample at or after voice onset can
  ever enter a positive example.
- **Onset labels come from a non-EEG signal.** `t_onset` is derived from face/mouth EMG
  (EXG7/EXG8), never from the EEG itself, and is frozen before modeling.
- **Filter-then-epoch.** Filters run on continuous recordings, never on isolated epochs, so filter
  transients cannot carry post-onset information backwards.
- **In-fold everything.** Channel selection, normalization statistics, and artifact thresholds are
  fit on training subjects only, inside each LOSO fold. The gap between in-fold and pre-selected
  channel ranking is < 0.02 bAcc — i.e. Stage 7 did not leak into Stage 8.
- **Subject-wise splits.** Never trial-wise. No subject appears in both train and test.

These invariants live in [`src/epoching.py`](src/epoching.py) and are asserted by
[`tests/test_epoching.py`](tests/test_epoching.py).

### The protocol changed twice — both times on the record

Both amendments were triggered by a stage gate failing, filed *before* the next stage ran, and are
reproducible end-to-end. They are published here rather than quietly folded in:

- **[Amendment 001](docs/stage2_amendment_001.md) — the primary dataset was wrong.** Stage 2 chose
  `ds006104` based on the paper's claim that *"events.tsv provides a timestamp for the onset of each
  phoneme."* On-disk inspection at Stage 3 showed that sentence refers to phoneme positions **within
  the heard stimulus**, not the participant's spoken response. `trial_type` was only `{TMS,
  stimulus}`, and the dataset contained **zero** participant-audio files. `ds006104` was demoted;
  `ds003626` was promoted to primary.
- **[Amendment 002](docs/stage1_amendment_002.md) — the negative control was contaminated.** The
  first Stage 5 run found FDR-significant intent-vs-rest differences at *every* bin from 1–100 Hz.
  The cause: the "rest" window came from the pre-cue period of the same trial, so the contrast was
  measuring **cue-evoked broadband activation**, not speech intent. Rest windows now come from each
  session's neutral 15 s `*_baseline-epo.fif` block — a true negative control.

Amendment 002 is the reason the headline number is 0.80 and not a meaningless 0.99.

---

## Repository layout

```
.
├── docs/                  Protocol, amendments, and the final conclusion (read in this order)
│   ├── stage0_system_design_proposal.md   Pre-experiment design proposal
│   ├── stage1_label_definition.md         Label, windows, leakage invariants
│   ├── stage2_dataset_shortlist.md        14 datasets ranked; 6 rejected with reasons
│   ├── stage2_discovery_report.md         Raw discovery evidence (UNVERIFIED fields flagged)
│   ├── stage2_amendment_001.md            Dataset change, with the on-disk evidence
│   ├── stage1_amendment_002.md            Rest-window fix
│   ├── stage12_conclusion.md              ← the honest verdict
│   ├── future_experiment_spontaneous_speech.md  Cue-free follow-up protocol
│   └── osf_preregistration_spontaneous_speech.md  Pre-registration draft
├── src/                   Dataset-agnostic pipeline (13 modules, numpy/scipy/sklearn only)
├── tests/                 82 stdlib-only unit tests — run without MNE or any EEG data
├── notebooks/             Stage 3–11 Colab notebooks, in execution order
├── results/               Figures + RESULTS.md
└── reports/               Full written report, poster, and the original assignment brief
```

### The pipeline modules

| Module | Responsibility |
|---|---|
| [`config.py`](src/config.py) | Single source of truth — paths, dataset specs, window constants |
| [`io_ds003626.py`](src/io_ds003626.py) | Loads the non-BIDS `events.dat` + pre-epoched `.fif` derivatives |
| [`onset_detection.py`](src/onset_detection.py) | EMG voicing-onset detector (Hilbert envelope, mean+4σ) |
| [`epoching.py`](src/epoching.py) | Stage 1 §5 leakage invariants, enforced as constructors |
| [`window_extraction.py`](src/window_extraction.py) | Intent + baseline-sampled rest windows |
| [`preprocess.py`](src/preprocess.py) | Bandpass + 50 Hz notch on reflect-padded epochs |
| [`spectrum.py`](src/spectrum.py) | Welch PSD, paired subject-z-scoring, FDR + effect-size narrowing |
| [`features.py`](src/features.py) | 5 band powers + 4 ratios + 22 PSD bins = 31 features/channel |
| [`topo.py`](src/topo.py) | Per-channel Cohen's d topographies |
| [`evaluation.py`](src/evaluation.py) | LOSO CV with in-fold channel ranking and normalization |
| [`metrics.py`](src/metrics.py) | bAcc, AUC, F1, FPR, and the FPR-constrained operating point |

---

## Quick start

The unit tests need **no dependencies and no data** — they pin the leakage contracts directly:

```bash
git clone https://github.com/SYT20/EEG-study-detecting-intent-to-speak-from-2-4-electrodes.git
cd EEG-study-detecting-intent-to-speak-from-2-4-electrodes

for t in tests/test_*.py; do python3 "$t"; done
# 82 tests, all OK
```

To reproduce the numerical pipeline you need the data. `ds003626` is ~10 GB, so the notebooks are
written for Google Colab with Drive-backed storage:

1. Copy this repo to `MyDrive/IntentToSpeak/`.
2. Open [`notebooks/stage3_acquisition.ipynb`](notebooks/stage3_acquisition.ipynb) and run it — it
   pulls the dataset from OpenNeuro S3 and runs BIDS integrity checks. It raises `SystemExit` if any
   blocking check fails.
3. Run stages 4 → 11 in order. Each notebook imports from `src/`, so the constants cannot drift
   between stages.

See [`docs/START_HERE.md`](docs/START_HERE.md) for the detailed runbook.

```bash
pip install -r requirements.txt   # numpy, scipy, scikit-learn, mne, matplotlib, pandas
```

---

## Data

**[OpenNeuro ds003626](https://openneuro.org/datasets/ds003626)** — Nieto et al. 2022, *"Thinking
out loud: an open-access EEG-based BCI dataset for inner speech recognition"*, *Scientific Data*.
128-channel BioSemi + 8 external, 1024 Hz (256 Hz derivatives), Spanish, 10 subjects, inner /
pronounced / visualized conditions. 6 subjects and 631 detected pronounced trials were analysed here.

The dataset is **not** redistributed in this repository; the acquisition notebook fetches it from
OpenNeuro.

---

## Honest limitations

Stated plainly, because they bound what this result means:

- **The paradigm is cued.** Every trial follows a visual go-cue. Pronounced and inner conditions
  share that cue, which is exactly why the speech-specific lift is small. This is the single largest
  threat to the interpretation.
- **The right-posterior topography may be an artefact of the Nieto design** (visual cue → action
  interval → relax) rather than a property of pre-speech EEG.
- **6 subjects, one dataset, one language (Spanish).** Cross-language and cross-dataset replication
  has not been done.
- **Onset labels are EMG-derived, not audio-derived.** `ds003626` ships no participant audio, so the
  gold-standard acoustic onset was unavailable.
- **bAcc 0.801 is not a product number.** At FPR ≤ 5 % the system catches fewer than half the
  speech onsets.

### What comes next

Ranked by expected scientific yield per cost, and detailed in
[`docs/future_experiment_spontaneous_speech.md`](docs/future_experiment_spontaneous_speech.md):

1. **Remove the cue.** A self-paced, audio-onset-locked protocol is the only design that isolates an
   endogenous readiness signal from cue-evoked engagement. Pre-registered success criterion:
   speech-specific lift **≥ +0.10 bAcc**. Below that, the hypothesis is rejected — and that null
   result is itself the finding. An [OSF pre-registration draft](docs/osf_preregistration_spontaneous_speech.md)
   is included so the analysis cannot be tuned to a target after the fact.
2. **Replicate on a different overt-speech corpus** (KaraOne — English, 14 subjects, audio recorded).
3. **Fuse EEG with a non-EEG modality** — microphone, accelerometer. The +0.052 component is unlikely
   to be useful alone but may add predictive lead-time.
4. **Try denser arrays over speech-motor cortex** to test whether a localized μ/β signal is
   recoverable when the channels are actually there.

---

## Reports

| File | What it is |
|---|---|
| [`Detecting_Intent-to-Speak_from_EEG.pdf`](reports/Detecting_Intent-to-Speak_from_EEG.pdf) | Full written report |
| [`Intent_To_Speak_Teaching_Doc.pdf`](reports/Intent_To_Speak_Teaching_Doc.pdf) | Explainer walkthrough of the method |
| [`Interim_Report.pdf`](reports/Interim_Report.pdf) | Earlier-stage report |
| [`Assignment_Brief.pdf`](reports/Assignment_Brief.pdf) | The original task specification |
| [`poster.png`](results/figures/poster.png) | Single-page summary poster |

---

## Citation

```bibtex
@software{tiwari2026intenttospeak,
  author = {Tiwari, Suyash},
  title  = {Detecting Intent-to-Speak from 2--4 EEG Electrodes},
  year   = {2026},
  url    = {https://github.com/SYT20/EEG-study-detecting-intent-to-speak-from-2-4-electrodes}
}
```

Please also cite the underlying dataset:

> Nieto, N., Peterson, V., Rufiner, H.L., Kamienkowski, J.E., Spies, R. (2022). Thinking out loud,
> an open-access EEG-based BCI dataset for inner speech recognition. *Scientific Data* 9, 52.
> https://doi.org/10.1038/s41597-022-01147-2

---

## License

[MIT](LICENSE) © 2026 Suyash Tiwari. The `ds003626` dataset is licensed separately (CC0) by its authors.
