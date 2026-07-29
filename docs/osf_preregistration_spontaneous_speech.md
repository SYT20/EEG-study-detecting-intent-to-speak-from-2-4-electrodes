# OSF pre-registration draft — Spontaneous self-paced speech, no cue

**Purpose of this document.** A pre-registration template the Stimuler PI can adapt and file at osf.io/registries before any data collection begins. Submitting it locks in the analysis plan and decision criteria so the team cannot retroactively tune the analysis to a target result.

**Filing instructions for the PI:**
1. Create an OSF project, then a new registration under that project using the "Pre-Registration" or "OSF Standard Pre-Data Collection Registration" template.
2. Copy each numbered section below into the matching OSF field.
3. Add the protocol PDF (`future_experiment_spontaneous_speech.md` exported) and this Stage 12 conclusion as supplementary materials.
4. Submit *before* the first subject is recorded. Once submitted, the registration is timestamped and immutable.

---

## 1. Title

**Endogenous pre-speech readiness from low-channel scalp EEG: a cue-free, self-paced, audio-onset-locked replication study**

## 2. Authors

[Stimuler PI], [collaborators], [research agent contribution]

## 3. Description (≤ 1000 chars)

We test whether a 2-4-electrode scalp EEG can detect an endogenous pre-speech readiness signal in a strictly cue-free, self-paced overt-speech paradigm. A prior cued study (ds003626, Nieto et al. 2022) yielded leave-one-subject-out balanced accuracy 0.801, but the speech-specific component over silent inner-speech trials was only +0.052 bAcc and the discriminative channels were right-posterior, not canonical speech-motor. We hypothesize that under cue-free conditions the discriminative signal will be either (a) larger and more left-frontal-central, supporting an endogenous-readiness interpretation, or (b) absent, supporting the conclusion that low-channel scalp EEG cannot decode pre-speech intent without cued attention. Either outcome is publishable and constitutes the experiment's verdict.

## 4. Hypotheses

**H1 (primary).** With 2-4 scalp EEG channels, a *speech-specific* lift of at least **+0.10 balanced accuracy** is observed when comparing the SVM-RBF classifier of pronounced-vs-baseline against the same classifier of silent-attempt-vs-baseline, both trials being self-paced and un-cued, evaluated by leave-one-subject-out cross-validation across 12-15 subjects.

**H0 (we accept this if H1 fails).** No speech-specific lift ≥ +0.10 bAcc is observed. We interpret this as evidence that the bAcc 0.80 result on cued ds003626 was driven by cue-evoked engagement rather than endogenous speech-motor readiness, and that low-channel scalp EEG does not detect pre-speech intent in cue-free spontaneous production.

## 5. Design plan

### 5.1. Study type
Within-subject 2 × 1 design (condition: pronounced vs silent-attempt) with cross-subject generalization tested via leave-one-subject-out CV. No experimental manipulation beyond instruction.

### 5.2. Blinding
None. Subjects are aware of the condition. Analysts are not blinded to condition labels (impossible in a within-subject contrast). Pre-registration of the analysis plan, decision threshold, and channel-selection rule substitutes for analyst blinding.

### 5.3. Study design (full procedure)

Each session contains two blocks in counterbalanced order:

- **Pronounced block (60 trials).** Subject is instructed: "When you feel ready, speak one of these four words: [up / down / left / right]. After you speak, take at least 20 seconds before the next one." A close-talk microphone records audio. Subjects are explicitly instructed there is no go-cue and no rhythm; rest periods between trials are intentionally variable. A post-response tone marks trial-end.
- **Silent-attempt block (60 trials).** Same instruction except the subject thinks the word silently without voicing. The microphone confirms silence; trials with detected audio are dropped.

Inter-trial intervals are constrained ≥ 20 s and ≤ 60 s. Total session length: ~35 minutes including breaks. Two sessions per subject, separated by ≥ 24 hours.

### 5.4. Randomization
Block order (pronounced-first vs silent-first) counterbalanced across subjects. Word order within block at participant's discretion (no predetermined sequence — they choose which of the 4 words to say each trial).

## 6. Sampling plan

### 6.1. Existing data
**None.** This is a fully prospective registration. No data has been collected at the time of registration. Authors confirm no pilot data informs hypotheses or analysis choices except for the audio-onset-detector threshold, which is set on a single (N=1) sync-rig pilot before main recruitment per protocol §5.1; that threshold is then frozen.

### 6.2. Data collection procedures
Recruitment from a healthy adult population (18-50). Inclusion: native English speaker, right-handed, normal hearing, no diagnosed speech / language disorder, no neurological condition. Compensation per local IRB-approved rate. Two sessions per subject within a 14-day window.

### 6.3. Sample size
**Target N = 12 subjects, with ability to extend to N = 15 if mid-study quality control rejects > 20 % of trials in any subject.** All collected subjects analyzed; no removal post-hoc.

### 6.4. Sample size rationale
The sample size is matched to ds003626 (10 subjects analyzed) plus headroom for the leave-one-subject-out fold structure. Powering for the +0.10 bAcc lift criterion: with 60 trials per condition per subject and 12 subjects, the leave-one-subject-out test has ≈ 720 trials pooled, sufficient to resolve a +0.10 bAcc difference with > 0.85 power at α = 0.05 by binomial-test approximation. Below 12 subjects we lack the cross-subject generalization argument; above 15 we accept diminishing returns versus participant cost.

### 6.5. Stopping rule
Recruitment stops at N = 12 if all subjects pass QC, or N = 15 maximum. No mid-study peeking at H1; the analysis is run exactly once after the last subject's data is locked.

## 7. Variables

### 7.1. Manipulated variables
**Condition** (between-trial, within-subject): pronounced overt speech vs silent attempt. No experimenter-imposed variables beyond instruction.

### 7.2. Measured variables

| Variable | Operationalization |
|---|---|
| `t_onset` | First sample of the audio short-time-energy envelope exceeding mean + Kσ of pre-trial baseline noise, where K is the threshold frozen from the N=1 sync-rig pilot. EMG-onset on EXG7/EXG8 is a backup / latency-gradient signal but not the primary label. |
| Intent EEG window | `[t_onset − 500 ms, t_onset)` — half-open, identical to Stage 1 §2 of the prior project. |
| Rest EEG window | Random 500 ms slice from inter-trial-rest periods, sampled at least 5 s before any onset. |
| Per-channel band power | Welch PSD on each window, averaged within the canonical bands (δ, θ, α, β, γ) and within the Stage-5-discovered band on this dataset (re-discovered, not inherited from ds003626). |
| Decision-function score | SVC(kernel='rbf', C=1.0) decision_function output. |
| `y_pred` | Decision-function score thresholded at 0 (default scikit-learn convention). |

### 7.3. Indices (composites)
Per-channel per-band log-power and ratios as in `src/features.py:CANONICAL_BANDS` and the Stage 7 ratio pairs `(theta/alpha, alpha/beta, theta/beta, beta/gamma)`.

## 8. Analysis plan

### 8.1. Statistical model
Per-fold (leave-one-subject-out) leakage-safe pipeline as in `src/evaluation.py:loso_cv`:

1. Channels are re-ranked on the training-fold subjects only by mean per-subject |Cohen's d| of log band power at the locally-discovered band; top-2 and top-4 are reported.
2. Features for the chosen channels (5 band powers + 4 ratios + Welch PSD bins) are flattened to a per-trial feature vector.
3. Per-subject z-score is fit on training-fold subjects (one mean/std per training subject) and applied to test-subject trials using the test subject's own statistics — matches inference-time normalization.
4. SVC(kernel='rbf', C=1.0) is trained on the training fold and evaluated on the held-out subject.

The headline metric is **balanced accuracy** pooled across folds. Secondary: ROC AUC, F1, FPR.

### 8.2. Transformations
Welch PSD with `nperseg = min(256 samples, window length)` and 50 % overlap. `log10(power + 1e-30)` for all band-power features. Ratios computed in linear power then logged.

### 8.3. Inference criteria

**Primary success criterion (pre-registered):** speech-specific bAcc lift ≥ +0.10 between pronounced-vs-baseline and silent-attempt-vs-baseline LOSO CV. Below this, H1 is rejected.

**Secondary criteria for interpreting H1 if achieved:**
- Topographic concentration shifts toward left-frontal-central channels in the new dataset (compared to right-posterior in ds003626).
- Discriminative band is more localized — theta-only or beta-only matches the all-bands feature vector within 0.02 bAcc.

### 8.4. Data exclusion

- Trials with no detected voice onset within `[+0.5, +20] s` of the trial-start tone are dropped.
- Trials with audio onset SNR below the pilot-derived threshold are dropped.
- Trials with < 5 s of clean inter-trial-rest before onset are dropped.
- Subjects with > 20 % of trials dropped under the above are flagged for sensitivity analysis but **not** excluded from the primary report; an additional analysis without flagged subjects is reported as supplementary.

### 8.5. Missing data
Sessions interrupted by hardware failure are re-recorded if within 14 days. If a subject completes only 1 of 2 sessions, that single session is included.

### 8.6. Exploratory analyses (clearly labeled, not part of H1 verdict)

- Per-frequency-band sweep (theta / alpha / beta / gamma).
- 2 vs 4 channel ablation.
- Latency gradient between EMG-onset, audio-onset, and the first significant EEG-feature deviation.
- Sex / age covariate effects on bAcc.

These do not influence the H1 verdict.

## 9. Other

This pre-registration accompanies an open-data commitment: per Council ruling Q3, the resulting dataset will be deposited on OpenNeuro under CC-BY 4.0 once de-identified, in BIDS-EEG format with synchronized audio. The analysis code (the existing `src/` modules, plus a new `src/io_spontaneous.py` loader to be added once the data format is finalised) will be released on a public repository before the H1 verdict is reported.

The protocol document `docs/future_experiment_spontaneous_speech.md` and the prior project's Stage 12 conclusion `docs/stage12_conclusion.md` are submitted as supplementary materials.

---

**Authors of this draft:** research agent, 2026-04-27. **Status:** ready for PI review and OSF submission. **Submission gate:** must be filed before the first main-study session is recorded; pilot N=1 may precede submission.
