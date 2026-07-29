# Stage 1 — Problem Framing and Label Definition

**Status:** DRAFT — awaiting user sign-off before Stage 2.
**Scientific rule:** Conclusions may only come from experimental results produced by the pipeline we build. This document fixes the target so downstream stages cannot silently redefine it.

---

## 1. Scientific question

> Using only 2–4 EEG electrodes, can **intent-to-speak** be detected above chance **before** speech onset, under controlled single-language conditions, with artifact contamination explicitly bounded?

The question is deliberately narrow. We are not asking:
- whether speech content can be decoded,
- whether imagined/inner speech can be decoded,
- whether the model generalizes across subjects without calibration,
- whether dense-array (32–128 ch) results translate to low-channel hardware.

Each of those is a separate question; mixing them here would confound the measurement.

---

## 2. Primary label definition

Let `t_onset` be the **speech-onset time** for a trial — the first sample at which the subject begins overt speech production (audible voicing, or the first articulatory movement if an EMG/accelerometer channel is available and validated).

Define the **intent window** as:

```
intent_window(trial) = EEG[t_onset - 500 ms  ,  t_onset - 0 ms)
```

- Left edge: `t_onset − 500 ms` (inclusive)
- Right edge: `t_onset − 0 ms` (exclusive — strict inequality, see §5)
- Duration: 500 ms
- Label: `y = 1` ("intent")

The **baseline / rest** window (label `y = 0`, "no intent") is:

```
rest_window(trial) = EEG[t_rest_start , t_rest_start + 500 ms)
```

drawn from a quiet fixation/rest period at least **2 seconds** before `t_onset` and at least **2 seconds** after the previous trial's offset, to avoid contamination by motor-planning rebound or the previous utterance's post-speech activity.

### Why 500 ms?

- Readiness-potential and pre-speech negativity literature puts the bulk of pre-motor cortical activity in the ~500–1000 ms pre-onset range. 500 ms is a conservative window that minimizes overlap with overt speech EMG while preserving neural precursors.
- This is a **hypothesis for Stage 5**, not a final decision: Stage 5 must re-derive the useful window length from data (e.g., by sweeping 100, 250, 500, 750, 1000 ms and measuring separability). If the data says 250 ms is better, we update this doc.

### Why strict inequality at the right edge?

See §5 (leakage).

---

## 3. Speech onset source — hierarchy of validity

`t_onset` must come from a signal that is **not the EEG itself**. Preferred sources, in order:

1. **Audio envelope** with a documented onset-detection algorithm (e.g., threshold on short-time energy or a published VAD). Gold standard.
2. **Manually annotated audio** with timestamps from the dataset curators.
3. **EMG / accelerometer** from face or throat if present and validated against audio.
4. **Cue-locked stimulus onset** (e.g., "speak now" beep) — *acceptable only if* the dataset reports a tight, measured cue-to-speech latency distribution, and trials with outlier latencies are excluded. Cue-locked labels alone risk labeling preparation that never produced speech.

**Rejected:** any label derived from the EEG itself, any label derived from keypress without a simultaneous audio check, and any inner/imagined-speech label treated as overt onset.

Stage 2 must verify which of the above the candidate dataset provides.

### 3.1. Concrete source for the chosen primary dataset (ds003626) — amendment 001

After Stage 2 amendment 001 (see [`stage2_amendment_001.md`](stage2_amendment_001.md)) the chosen primary dataset is **ds003626 (Nieto et al. 2022)**. ds003626 has neither a published audio envelope nor manually annotated speech timestamps. The route used is therefore §3 item **(3) EMG**, with the following concrete recipe:

- **Channels.** EXG7 and EXG8 (BioSemi external bipolar pair) placed on the face/mouth per Nieto 2022. Note: the fif metadata reports these as `kind=FIFFV_EEG_CH`; at load time we re-type them to `'emg'` via `mne.Raw.set_channel_types({'EXG7': 'emg', 'EXG8': 'emg'})` before any spatial filter or normalization touches them.
- **Pre-epoching frame.** The dataset is delivered pre-epoched in `derivatives/sub-XX/ses-Y/*_exg-epo.fif`, time-locked to the cue, `tmin=-0.5 s, tmax=+4.0 s`, sfreq 256 Hz.
- **Per-epoch onset detection.** For each pronounced-condition epoch (events.dat col 2 == 1):
  1. Take the bipolar EXG7−EXG8 derivative (or each channel separately, then OR the detections).
  2. Bandpass 30–250 Hz (or to Nyquist if below) to isolate motor-unit activity.
  3. Compute the rectified Hilbert envelope, smooth with a 25 ms moving average.
  4. Detect the first sample where the smoothed envelope exceeds **mean + 4·std** of the pre-cue baseline (`[−0.5, 0] s` segment), persisting for ≥ 25 ms.
  5. Reject the trial if no detection within `[+0.2, +2.5] s` post-cue (no/late voicing).
- **`t_onset` = the detected sample mapped back to recording time.** All Stage 1 §5 invariants then apply: the intent window is `[t_onset − 500 ms, t_onset)`, strictly within the pre-epoched `[−0.5, +4.0] s` frame.
- **Validation.** Plot a histogram of cue-to-`t_onset` latencies per subject and compare to Nieto's published trial timing. Reject subjects whose latency distribution has > 10 % zero-detection rate.

This source is acceptable per §3 item (3) because it is non-EEG and physiologically grounded, and the per-trial detection rate is itself a measurable quality metric — subjects with too few detections are flagged at Stage 3 and excluded from the primary analysis.

---

## 4. Balanced class handling

- For every trial we produce **one `intent` window and one `rest` window**, yielding a 1:1 class ratio at the window level.
- If the dataset has unequal trial counts per subject (e.g., some subjects dropped trials), we downsample to the subject's minimum class size before modeling. No upsampling/SMOTE in the primary pipeline — it distorts the evaluation.
- Class balance is reported **per subject and per split**, not just globally. A globally balanced dataset with per-subject imbalance still leaks a subject prior.

---

## 5. No-future-leakage invariants

Every stage must honor these. Violating any one invalidates the result.

1. **Temporal:** the intent window ends **strictly before** `t_onset`. No sample at or after `t_onset` may enter `X` for `y=1`. This is why §2 uses a half-open interval.
2. **Filter edge effects:** bandpass/notch filters have transient responses. We filter on **continuous raw recordings**, then epoch. We never filter an epoch in isolation — the filter's internal state would carry post-onset information backward via phase response on short segments.
3. **Normalization:** any per-channel z-score, robust scaler, or CSP-like spatial filter is fit on **training data only** within the evaluation protocol (Stage 9). A normalizer fit on the whole dataset, then used to epoch, leaks.
4. **Artifact rejection:** rejection thresholds (Stage 6) are computed from training data only, applied identically to test. ICA/ASR, if used, is fit on training data only.
5. **Rest window provenance:** the rest window must not come from inside another trial's intent window, nor from the 2-second post-speech period.
6. **Label provenance:** `t_onset` is computed from the non-EEG signal (§3) once, up front, and frozen. It is not recomputed from EEG features downstream.

---

## 6. Consistent labeling across subjects

- The **same onset-detection procedure** is applied to every subject with the same parameters (thresholds, smoothing, minimum duration). If a subject requires a different parameter, that subject is flagged and excluded from the primary analysis, then revisited as a sensitivity check.
- The **same window length, stride, and rest-window policy** are applied to every subject.
- Subject IDs are preserved end-to-end; evaluation splits (Stage 9) are subject-wise.
- Per-subject quality metrics (trial count after rejection, SNR estimate, onset-label confidence) are logged before any modeling. If a subject's post-QC trial count falls below a threshold (default: 40 trials per class), they are excluded from the primary analysis and reported separately.

---

## 7. Stage 1 gate tests

Stage 2 may begin only if every item below is "yes":

| # | Test | Pass criterion |
|---|------|----------------|
| T1 | Is the intent window defined without ambiguity? | Yes — §2 specifies edges, duration, and half-open semantics. |
| T2 | Is there a single, non-EEG source for `t_onset`? | Yes — §3 hierarchy. Stage 2 verifies which source the chosen dataset provides. |
| T3 | Can a future-leakage violation be stated as a concrete assertion in code? | Yes — §5 invariants are each a one-line check. |
| T4 | Is class balance defined per subject, not just globally? | Yes — §4. |
| T5 | Is the labeling procedure parameter-identical across subjects? | Yes — §6. |
| T6 | Is inner/imagined speech excluded from the primary label? | Yes — it is a Stage 11 ablation only, not primary. |
| T7 | Is language fixed as a controlled variable? | Yes — primary experiment uses one language; cross-language is a Stage 11 ablation. |

---

## 8. Open items explicitly deferred

These are **not** decided here. They are pinned to later stages so no one silently assumes an answer.

- **Window length and stride:** final values chosen in Stage 5 from data.
- **Frequency bands:** chosen in Stage 5.
- **Channel subset (which 2–4 of the available electrodes):** chosen in Stage 5/7 by measured separability, not by literature alone. 2 vs. 4 channels is an explicit Stage 11 ablation.
- **Reference scheme (average, mastoid, Laplacian):** chosen in Stage 5 after comparison.
- **Whether to include a third class (e.g., "listening" or "silent reading"):** deferred. Primary pipeline is binary (intent vs. rest). A three-class variant is a Stage 11 ablation.

---

## 9. What this document does *not* claim

- It does not claim intent-to-speak is detectable. That is the question the whole pipeline answers.
- It does not claim the 500 ms window is optimal. That is an empirical question for Stage 5.
- It does not claim the rest window is free of neural activity — only that it is far enough from speech events to be a defensible contrast class.

---

## 10. Sign-off

- **Author:** research agent, 2026-04-24.
- **Blocker for Stage 2:** user review of §2, §3, §5, §7.
- **Action on sign-off:** proceed to Stage 2 dataset discovery with this label definition frozen. Any change post-Stage-2 must be logged as a protocol amendment with a reason.
