# Results

All figures produced by the Stage 3–11 notebooks on **OpenNeuro ds003626** (Nieto et al. 2022),
6 subjects, 631 detected pronounced trials, ~1300 inner-speech trials.

Every classification number below comes from **leakage-safe leave-one-subject-out cross-validation**:
channel ranking and per-subject z-score statistics are fit on training-fold subjects only.

---

## 1. Classification performance

| Configuration | bAcc | AUC | FPR | Stage |
|---|---|---|---|---|
| **SVM-RBF, 4 channels (data-driven), full features** | **0.801** | **0.874** | 0.227 | 8 |
| Logistic Regression, 4 channels, full features | 0.782 | 0.860 | 0.231 | 8 |
| SVM-RBF, 2 channels (top-2 data-driven) | 0.778 | 0.857 | 0.257 | 11 |
| Inner-speech-as-intent (no audible speaking) | 0.749 | 0.819 | 0.274 | 11 |
| Theta only (4–8 Hz band power) | 0.724 | 0.794 | 0.396 | 11 |
| Beta only | 0.723 | — | — | 11 |
| Forced left-motor anatomy (A1/A4/A13/A19) | 0.650 | 0.710 | 0.358 | 8 |
| **ROC operating point at FPR ≤ 5 %** | **recall 0.429** | — | 0.049 | 11 |

### ROC — pronounced intent vs neutral baseline

![ROC curve](figures/stage11_roc_curve.png)

The curve is well above chance across the whole range, but the deployment-relevant region is the far
left. At the 5 % false-positive line, recall is 42.9 % — roughly half of speech onsets are caught if
the system is tuned to almost never fire spuriously.

---

## 2. The three ablations that define the conclusion

### 2.1 Speech-specificity: **+0.052 bAcc**

Running the identical pipeline on *inner-speech* trials — silent, no audible voicing — yields bAcc
0.749 against 0.801 for pronounced speech.

```
pronounced vs baseline   0.801
inner     vs baseline    0.749
                        ------
speech-specific lift    +0.052
```

0.749 / 0.801 ≈ **94 %** of the discrimination is shared between speaking and silent inner speech.
The classifier is mostly separating *"subject is engaged in a cued task"* from *"subject is at
neutral rest"*. Speech production adds a modest component on top.

![Pronounced vs inner topography](figures/stage6_topomap_pron_vs_inner.png)

*The pronounced-vs-inner contrast at the discriminative band. The additional effect is real
(+0.075 |d|) but small — consistent with the +0.052 bAcc lift.*

### 2.2 Anatomy: the signal is **not** in speech-motor cortex

![Primary band topography](figures/stage6_topomap_primary_band.png)

Per-channel Cohen's d at 4–8 Hz (intent − neutral baseline, n=631 trials). The effect is
**right-posterior / temporal / occipital**. Forcing the classifier onto canonical left-frontal-central
speech-motor channels (A1, A4, A13, A19 in the BioSemi 128 montage) costs **15 percentage points**:

```
data-driven channels (C30, C7, C8, D7)   0.801
forced left-motor    (A1, A4, A13, A19)  0.650
```

Every LOSO fold independently selects from the same pool — {C30, C7, C8, D7, C16, C17, C29} — so the
topography is not one subject's idiosyncratic anatomy. But it is more consistent with attention and
visual-cue processing than with articulatory motor planning. This is **not** a Broca's-area
motor-readiness finding.

![Per-band topographies](figures/stage6_topomap_per_band.png)

*The pattern is broadly similar across canonical bands — further evidence against a clean,
band-specific motor rhythm.*

### 2.3 Channel count: 2 channels cost only **0.023 bAcc**

```
top-4 channels   0.801
top-2 channels   0.778
                ------
cost of halving  -0.023
```

The 2–4-electrode constraint in the original objective is satisfied. A 2-channel consumer device
could in principle replicate this number.

---

## 3. Spectral analysis — the signal is broadband

![Intent vs rest spectrum](figures/stage5_intent_vs_rest_spectrum.png)

Stage 5 found FDR-significant intent-vs-rest differences at **every bin from 2–100 Hz** (after the
Amendment 002 baseline-rest fix). Effect-size narrowing selected **4–8 Hz** as the primary band, with
peak |d| = 0.43 at 4 Hz.

No single canonical band beats the full feature vector:

| Band | bAcc |
|---|---|
| All bands (31 features/channel) | **0.801** |
| Theta (4–8 Hz) | 0.724 |
| Beta (13–30 Hz) | 0.723 |

Theta and beta tie for best single band, each ~8 points below the full vector. Together with the
broadband FDR result, this points to **broadband desynchronization**, not clean μ/β motor-rhythm
modulation.

> **Note on the first Stage 5 run.** Before Amendment 002, the analysis reported significance at
> *every* bin from 1–100 Hz. That was contamination, not signal: the rest window was drawn from the
> pre-cue period of the same trial, so the contrast measured cue-evoked broadband activation. The
> fix — sampling rest from a neutral 15 s baseline block — is documented in
> [`../docs/stage1_amendment_002.md`](../docs/stage1_amendment_002.md).

---

## 4. Per-stage evidence chain

| Stage | What it produced | What it ruled out |
|---|---|---|
| 1 | Half-open intent window, leakage invariants in code | Cue-only labels; inner speech as overt onset |
| 2 (+ amd. 001) | ds003626 primary; ds006104 demoted; Mandarin candidates rejected | Datasets without onset ground truth; non-commercial licenses |
| 3 | 6 subjects × 3 sessions × ~200 trials, BIDS + derivatives | Paper claims that don't match on-disk reality |
| 4 | 97 % EMG-onset detection rate, p50 onset 0.43 s, 0 leakage violations | Detector firing on noise (+90 pt voicing-vs-inner detection lift) |
| 5 | 4–8 Hz selected by effect-size narrowing | Broadband-FDR returning the full range; pre-cue rest contamination |
| 6 | Right-posterior topography; +0.075 |d| pron-vs-inner lift | Frontal-midline theta and localized motor-μ interpretations |
| 7 | Top-4 = C30, C7, C8, D7; smooth ranking decay | Channel selection idiosyncratic to single subjects |
| 8 | SVM-RBF bAcc 0.801 / AUC 0.874; left-motor 0.650 | Stage 7 → Stage 8 channel-selection leakage (gap < 0.02) |
| 11 | Inner-speech lift +0.052; top-2 cost 0.023; single-band ≈ 0.72 | Strong speech-specificity, single-band, and left-motor claims |
| 12 | Honest scoping + next experiments | Over-claiming on a +0.052 effect |

---

## 5. Constants that pin these numbers

- **Dataset**: ds003626 (Nieto et al. 2022), Spanish, 6 of 10 subjects analysed
- **Intent window**: half-open `[t_onset − 500 ms, t_onset)`
- **Rest window**: random 500 ms slices from per-session `*_baseline-epo.fif` (15 s neutral blocks)
- **Onset detector**: EXG7/EXG8 face-EMG, bandpass 30 Hz–Nyquist, Hilbert envelope, 25 ms smoothing,
  baseline mean + 4σ threshold, 25 ms persistence, search window `[+0.2, +2.5] s` post-cue
- **Band**: 4–8 Hz (effect-size-narrowed from the FDR-significant 4–100 Hz range)
- **Preprocessing**: bandpass + 50 Hz notch (Q=10, 2 passes) on reflect-padded epochs
- **Channels (top-4)**: C30, C7, C8, D7
- **Features per channel**: 5 canonical band powers + 4 ratios + 22 PSD bins (2–44 Hz @ 2 Hz) = 31
- **Model**: `SVC(kernel='rbf', C=1.0)`
- **CV**: leave-one-subject-out (6 folds), in-fold channel re-ranking, per-subject z-score with
  inference-time train/test asymmetry

---

## 6. Figure index

| Figure | Description |
|---|---|
| [`system_design_full.png`](figures/system_design_full.png) | End-to-end system design, all five stages |
| [`system_design_summary.png`](figures/system_design_summary.png) | Electrode configuration + performance summary |
| [`poster.png`](figures/poster.png) | Single-page summary poster |
| [`stage5_intent_vs_rest_spectrum.png`](figures/stage5_intent_vs_rest_spectrum.png) | Intent vs rest Welch PSD contrast |
| [`stage6_topomap_primary_band.png`](figures/stage6_topomap_primary_band.png) | Cohen's d topography at 4–8 Hz |
| [`stage6_topomap_per_band.png`](figures/stage6_topomap_per_band.png) | Cohen's d topography per canonical band |
| [`stage6_topomap_pron_vs_inner.png`](figures/stage6_topomap_pron_vs_inner.png) | Pronounced vs inner-speech contrast |
| [`stage11_roc_curve.png`](figures/stage11_roc_curve.png) | ROC with the 5 % FPR operating point |
| [`electrode_configuration.png`](figures/electrode_configuration.png) | Electrode placement reference |
| [`brain_regions.png`](figures/brain_regions.png) | Speech-relevant cortical regions reference |

> **Known typo in the rendered figures.** In `system_design_summary.png` and `poster.png`, the AUC
> cell for the 4-channel row reads `0.074`; the correct value is **0.874**, as reported everywhere in
> the text, in `stage11_roc_curve.png`, and in `docs/stage12_conclusion.md`. The source figures are
> preserved as-generated rather than silently edited.
