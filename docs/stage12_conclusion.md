# Stage 12 — Final evidence-based conclusion

**Project objective.** Determine, through controlled experiments only, whether intent-to-speak can be detected above noise from EEG using only 2-4 electrodes.

## TL;DR

The strongest defensible conclusion the experimental evidence supports is:

> **With 2-4 EEG electrodes, a reproducible pre-speech state can be detected above chance — but the dominant component is task engagement, not a sharply localized speech-intent marker.**

That phrasing is deliberate, and three measured facts hold it up:

1. A 2-channel SVM-RBF reaches bAcc **0.778** / AUC **0.857** on held-out subjects (LOSO, no calibration). A 4-channel version reaches bAcc **0.801** / AUC **0.874**. So *something* is decodable.
2. **The same pipeline applied to inner-speech trials** (silent, no audible speaking) reaches bAcc **0.749** — only **0.052** below pronounced. So most of what the model decodes is shared with non-speech cognitive engagement; the *speech-specific* component is real but small (~6 % of the signal).
3. The discriminative channels are **right-posterior / right-temporal / occipital**, **not** the canonical left-frontal-central speech-motor cortex you would expect for true motor-readiness signals (forcing left-motor channels drops bAcc to 0.65).

At a deployment-realistic 5 % false-positive rate, recall is **42.9 %** — usable as a research result, not yet as a single-modality product trigger.

We did not show "pure intent-to-speak detection." We showed pre-speech-engagement-state detection that contains a small speech-specific component.

---

## 1. Dataset choice — the documented amendment trail

The final analysis uses ds003626 (Nieto et al. 2022, "Thinking out loud") as the primary corpus. This is **not** the dataset Stage 2 originally chose. The protocol changed exactly twice, both via formally-filed amendments, and the change is the result of two on-disk verification failures the original Stage 2 paper-source pass could not have caught.

**Original choice (Stage 2 shortlist, before any data was downloaded):** **ds006104** (Pérez-Bellido 2025, English overt repetition) was selected as primary, with ds003626 designated as a Spanish cross-language ablation. The choice was based on a primary-source pass over the OpenNeuro dataset descriptions and the published papers — and on the paper text saying "events.tsv provides a timestamp for the onset of each phoneme." Two Mandarin candidates (T-MSPD, 3M-CPSEED) had already been rejected on license and missing-audio grounds.

**Amendment 001 (Stage 3 inspection on disk).** Once ds006104 was downloaded and we read its actual `events.tsv` files, the schema turned out to be just `{TMS, stimulus}` — no produced-speech event. The "phoneme onsets" mentioned in the paper text refer to *positions of phonemes within the heard stimulus*, not the participant's spoken response. The dataset also contained zero participant-audio files. We could verify that on the on-disk reality, not from the paper alone. Stage 1 §3 forbids cue-only labels for the primary experiment, so ds006104 was demoted to "auxiliary auditory-EEG corpus, excluded from intent-to-speak analysis," and ds003626 was promoted to primary candidate. The full evidence trail is in [`stage2_amendment_001.md`](stage2_amendment_001.md).

**Amendment 002 (Stage 5 first-pass result).** With ds003626 in place, the first Stage 5 spectrum-analysis run found FDR-significant intent-vs-rest differences at *every* frequency bin from 1-100 Hz. The diagnostic was that the original "rest" window came from the pre-cue period of the same trial as the intent window; with the intent window straddling the cue (median t_onset 0.43 s post-cue), the contrast was measuring cue-evoked broadband activity rather than speech intent. Stage 1 §2 was amended to draw the rest window from each session's `*_baseline-epo.fif` neutral 15 s pre-trial block instead — a true negative control. Full rationale and trade-offs in [`stage1_amendment_002.md`](stage1_amendment_002.md).

**Net direction of the project.** Both amendments tightened the protocol toward stricter no-leakage guarantees and a more honest negative control. Neither amendment was a change of *question*: the goal remained "intent-to-speak detection from 2-4 EEG channels under controlled conditions." The amendments only changed which dataset and which control window let us answer that question without contaminating the result.

The reader should not interpret these amendments as the project drifting. They are the gating rules working: each amendment was triggered by a Stage-N gate failing, was filed before any subsequent stage proceeded, and is reproducible end-to-end from the saved notebooks.

---

## 2. Headline numbers (leakage-safe LOSO across 6 subjects)

| Configuration | bAcc | AUC | FPR | Source |
|---|---|---|---|---|
| **SVM-RBF, 4 channels (data-driven), full features** | **0.801** | **0.874** | 0.227 | Stage 8 |
| LR, 4 channels (data-driven), full features | 0.782 | 0.860 | 0.231 | Stage 8 |
| SVM-RBF, 2 channels (top-2 data-driven) | 0.778 | 0.857 | 0.257 | Stage 11 |
| Inner-speech-as-intent (no audible speaking) | 0.749 | 0.819 | 0.274 | Stage 11 |
| Forced left-motor anatomy (A1/A4/A13/A19) | 0.650 | 0.710 | 0.358 | Stage 8 |
| Theta only (4-8 Hz band power) | 0.724 | 0.794 | 0.396 | Stage 11 |
| ROC operating point at FPR ≤ 5 % | recall 0.429 | — | 0.049 | Stage 11 |

All numbers come from leakage-safe leave-one-subject-out cross-validation — channel ranking and per-subject z-score statistics are computed on training subjects only inside each fold.

---

## 3. What the experimental evidence supports

### 3.1. A pre-speech-vs-baseline state is decodable from 2-4 channels.

bAcc 0.78-0.80 with held-out subjects, no calibration, is reproducible across 6 subjects, 631 detected pronounced trials, and ~1300 inner-speech trials. Every fold independently selects from the same set of right-posterior / right-temporal channels (C30, C7, C8, D7, C16, C17, C29) — the result is not idiosyncratic to one subject's anatomy.

### 3.2. The signal is concentrated in right-posterior / right-temporal channels, not canonical speech-motor cortex.

Forcing the classifier onto canonical left-hemisphere speech-motor channels (A1, A4, A13, A19 in the BioSemi 128 montage) drops bAcc by 15 percentage points (0.80 → 0.65). Where the discriminative information actually lives — right occipital / parietal / temporal — is more consistent with attention and visual-cue processing than with articulatory motor planning. This is not a "Broca-area motor-readiness" finding.

### 3.3. The signal is broadband, not band-specific.

No single canonical band beats the full feature vector. Theta (0.724) and beta (0.723) are tied as the best single-band result; the all-bands feature vector (0.801) outperforms each by ~8 percentage points. Stage 5 spectrum discovery already showed FDR-significant differences at every bin from 2-100 Hz (after the baseline-rest contamination fix in amendment 002). Together these point to broadband desynchronization, not a clean μ/β motor-rhythm modulation.

### 3.4. The dominant component is task engagement, not speech production.

The pronounced-vs-baseline contrast yields bAcc 0.801. The same pipeline applied to **inner-speech trials** — which have no audible voicing whatsoever — yields bAcc 0.749. The speech-specific lift is therefore **+0.052 bAcc**: real but small. Roughly, the model's bAcc 0.749 / 0.801 ≈ 94 % of its discrimination is shared between pronounced and inner conditions, leaving ~6 % attributable to speech-specific information. The classifier mostly distinguishes "subject is engaged in a cued task" from "subject is at neutral pre-trial rest"; speech production adds a modest additional component on top.

### 3.5. 2 channels are nearly as good as 4.

Top-2 (C30, C7) gives bAcc 0.778 vs top-4 at 0.801 — a cost of only 0.023 bAcc. The 2-4-electrode constraint of the original project objective is satisfied; a 2-channel consumer device could in principle replicate this number.

### 3.6. The deployment-realistic operating point is the sobering number.

A BCI speech trigger needs low false-positive rate (accidental firing is worse than missed firing). At FPR ≤ 5 %, recall is 42.9 %. Roughly half the times the user is about to speak, the system fires correctly; the other half it stays silent. That is a usable research result but not yet a product-grade one.

---

## 4. What the experimental evidence does NOT support

- **A claim that we have decoded "intent to speak" specifically.** The +0.052 speech lift is real but small. Most of the decodable signal is shared with non-speech cognitive engagement, including silent inner speech.
- **A claim of localized speech-motor cortex involvement.** The channels carrying the signal are right-posterior, not left-frontal-central. The data does not match the canonical anatomy of speech-motor preparation.
- **A claim of clean band-specific neural rhythm modulation.** The discrimination is broadband; no canonical band wins on its own.
- **A claim of immediate product readiness.** At FPR ≤ 5 %, recall is 43 % — usable as research evidence, not yet as a deployed trigger.

---

## 5. Honest scoped product framing for Stimuler

What this study legitimately supports for a Stimuler product roadmap:

- **2 right-posterior scalp electrodes** (around occipital-parietal-temporal regions, near where commercial in-ear or behind-ear EEG dry sensors typically sit) **can detect a pre-task engagement state** with bAcc ≈ 0.78 across subjects without per-user calibration.
- This is **not the same as speech intent**. The system would fire as well during silent inner monologue or visualized imagery as during overt speaking.
- Combined with other cues (microphone audio onset, accelerometer for jaw motion, posture/orientation), the EEG component could plausibly contribute meaningful predictive lead-time to a multimodal speech-trigger system. As a **single-modality** speech trigger from EEG alone, the evidence does not justify deployment.
- A clean μ/β motor-readiness signal — the kind that would make this a true "speech intent BCI" — is not present in the recorded data at the channels available to consumer hardware. Either it requires denser arrays, or invasive recording, or the signal at scalp is genuinely too weak in 2-4 channels to extract.

---

## 6. Recommended next experiments

Ordered by expected scientific yield per cost:

1. **Replicate on a different overt-speech dataset.** The right-posterior pattern we see may be an artefact of the Nieto experimental design (visual cue → action interval → relax) rather than a property of pre-speech EEG. KaraOne (English, 14 subjects, audio-recorded) would test whether the result holds.
2. **Validate the 2-channel result with a *spontaneous* speech paradigm** (no external cue). Most of our decoded signal is cue-evoked engagement; spontaneous speech removes the cue and isolates whatever endogenous pre-speech signal exists.
3. **Combine EEG with a non-EEG modality** (microphone, accelerometer). The +0.052 speech-specific component is unlikely to be useful alone but might fuse usefully with audio-onset prediction.
4. **Try denser arrays (16-32 channels) over speech-motor cortex** to test whether a localized μ/β signal is recoverable when given the channels — informs the channel-count vs. signal-quality trade-off for hardware design.

---

## 7. Per-stage evidence chain (what was actually shown, where)

| Stage | What it produced | What it ruled out |
|---|---|---|
| 1 | Half-open intent window `[t_onset−500ms, t_onset)`, leakage invariants in code | Cue-locked-only labels; inner/imagined speech treated as overt onset |
| 2 (+ amend. 001) | ds003626 chosen as primary; ds006104 demoted (no produced-speech events); Mandarin candidates rejected (license / no audio) | Datasets without onset ground truth; non-commercial licenses |
| 3 | 6 subjects × 3 sessions × ~200 trials, BIDS+derivatives on Drive | Mismatch between paper claims and on-disk reality |
| 4 | 97 % EMG-onset detection rate, p50 onset 0.43 s, 0 leakage violations | Detector firing on noise (verified +90 pt voicing-vs-inner lift in detection-rate sweep) |
| 5 | 4-8 Hz band selected via effect-size narrowing on paired-subject-z-scored Welch PSDs | Broadband-FDR returning the full search range; pre-cue rest contamination (amend. 002) |
| 6 | Right-posterior topography; per-band similar; +0.075 |d| pron-vs-inner lift | Frontal-midline cortical theta interpretation; localized motor-mu interpretation |
| 7 | Top-4 = C30, C7, C8, D7; smooth ranking decay (no sharp anatomical cluster) | Channel selection idiosyncratic to single subjects |
| 8 | SVM-RBF leakage-safe bAcc 0.80 / AUC 0.87; left-motor 0.65 | Channel-selection leakage from Stage 7 (gap < 0.02) |
| 11 | Inner-speech ablation lift +0.052; top-2 cost 0.023; theta-or-beta ≈ 0.72 single-band | Strong speech-specificity claim; single-band claim; left-motor claim |
| 12 | Honest scoping of the result and recommended next experiments | Over-claiming on a +0.052 effect |

---

## 8. Reproducibility

All code under `src/` is unit-tested (82 tests passing locally without MNE; full numerical pipeline reproducible via Colab notebooks `stage3..stage11`). All decisions and amendments are journaled in `docs/` and `logs/`. The `BandDecision` JSON, channel selections, and feature tensor are persisted to Drive. The Colab notebooks rerun end-to-end from raw OpenNeuro pulls.

**Constants that pin the result:**
- Dataset: ds003626 (Nieto et al. 2022, "Thinking out loud"), Spanish, 6 subjects analysed of 10 available.
- Intent window: half-open `[t_onset − 500 ms, t_onset)`.
- Rest window: random 500 ms slices from per-session `*_baseline-epo.fif` (15 s neutral pre-trial blocks).
- Onset detector: EXG7/EXG8 face-EMG bandpass 30-Nyquist, Hilbert envelope, 25 ms smoothing, baseline mean+4σ threshold, 25 ms persistence, search window [+0.2, +2.5] s post-cue.
- Band: 4-8 Hz (effect-size-narrowed from the FDR-significant 4-100 Hz range; peak |d|=0.43 at 4 Hz).
- Preprocessor: bandpass (config band) + 50 Hz notch (Q=10, 2 passes) on reflect-padded epochs.
- Channels (top-4 data-driven): C30, C7, C8, D7 — every fold independently selects from {C30, C7, C8, D7, C16, C17, C29}.
- Features (per channel): 5 canonical band powers (delta/theta/alpha/beta/gamma) + 4 ratios + 22 PSD bins (2-44 Hz at 2 Hz spacing) = 31 features; flattened across selected channels.
- Model (best): SVC(kernel='rbf', C=1.0).
- Cross-validation: leave-one-subject-out (6 folds), in-fold channel re-ranking on training subjects only, per-subject z-score with the inference-time train/test asymmetry.

Final author: research agent, 2026-04-26.
