# Future experiment — Spontaneous self-paced speech, no cue

**Status.** **GREEN-LIT (Council, 2026-04-26).** Approved for commissioning. Open questions in §8 are now resolved; concrete pre-data-collection actions in §9.

**One-line motivation.** Every result in the current project comes from a *cued* paradigm (ds003626's visual go-cue + fixed action interval). The +0.052 speech-specific lift over inner-speech is small precisely because pronounced and inner conditions share the cue. Removing the cue is the only experimental design that isolates an endogenous pre-speech readiness signal from cue-evoked engagement.

---

## 1. Hypothesis

**H1.** A pre-speech endogenous readiness signal is detectable from 2-4 scalp EEG channels in the 500 ms before voice onset of a self-paced spoken word, *above* the chance-level noise floor of a matched silent-rest control. The signal is not a fluke of cued attention.

**H0 (we accept this if H1 fails).** When the cue is removed, the bAcc 0.80 result we obtained on cued ds003626 collapses to chance, confirming that what the current pipeline decodes is cue-evoked engagement, not intent-to-speak.

The experiment will provide a quantitative answer either way.

---

## 2. Why a *new* dataset is required

We can't subset our way out of this from ds003626. Inner-speech and pronounced trials in Nieto's protocol BOTH have the cue; KaraOne is also cued. Every public overt-speech EEG dataset we surveyed in Stage 2 uses cued paradigms because cued onset is *easy* to time-lock. A genuinely cue-free design needs us to record it.

---

## 3. Protocol sketch

### 3.1. Per-trial structure

```
   [...20-60 s self-paced rest...]   ⤵   onset of speech (audio detected)
   ────────────────────────────────────●─────────────────────►
                                        |  word ("yes" or any
                                        |   item from a fixed list)
```

The participant decides when to speak. Inter-trial intervals must be ≥ 20 s and < 60 s. A timer prompts a meta-trial-end (e.g. tone) only AFTER the response, never before. There is no go-cue, no stimulus, no rhythm.

### 3.2. Vocabulary

Closed list of 4 words, matched to ds003626 in count for cross-dataset comparability — e.g., English ["up", "down", "left", "right"] or whatever the target product language is. Closed list keeps the speech-onset acoustics consistent.

### 3.3. Trials per subject

- Target: 60 valid spoken trials per subject (15 min of recording at ~15 s/trial) — gives ≥ 50 after onset-detection QC, well above the Stage 1 §6 floor of 40/class.
- Plus a matched 60 *attempted-not-spoken* control trials: participant is instructed to think the word silently, on the same self-paced schedule, no audio output. Microphone confirms silence. This is the equivalent of inner-speech but **also** un-cued, so the "cued engagement" component cancels in the comparison.
- Per subject session ~ 35 min including breaks. Two sessions per subject preferred for within-subject reliability.

### 3.4. Subjects

- N = 12-15 (ds003626 had 10; we want a bit more headroom for held-out folds).
- Right-handed, native speaker of the target language, 18-50, normal hearing, no diagnosed speech / language disorder, no neurological conditions.

### 3.5. Equipment

- **EEG**: a 16-32-channel research cap is preferred (gives us channels to subselect 2-4 from), at 256+ Hz sampling. The product-relevant 2-4-channel subset can then be evaluated as an ablation. If we are confident in channel placement, a 4-channel dry-electrode setup is acceptable but loses the data-driven channel-selection step.
- **Microphone**: close-talk or headworn mic, recorded simultaneously with EEG via a hardware sync (TTL trigger or shared clock). Sample at ≥ 16 kHz. **Audio-derived voice-onset is the gold-standard `t_onset`** — replaces the EMG-derived onset we had to use for ds003626 because that dataset shipped no audio.
- **EMG (optional but valuable)**: face-mouth EMG on EXG7/EXG8-equivalent positions as a redundant onset source. Lets us validate audio-onset against muscle-onset.
- **Trigger box**: a deterministic event-marker channel that records the audio-VAD-detected onset, the inter-trial-tone (post-response only), and any session-control events.

### 3.6. Onset detection

`t_onset` is defined as the audio voice-onset detected by short-time energy thresholding on the recorded mic, validated trial-by-trial. Stage 4's EMG-based detector becomes a backup / cross-check rather than the primary, because we now have direct acoustic evidence.

---

## 4. Analysis plan (mostly inherits from current pipeline)

The Stage 5-12 pipeline transfers wholesale. Specific differences:

| Step | ds003626 (current) | Spontaneous-speech (new) |
|---|---|---|
| `t_onset` source | EXG7/EXG8 EMG envelope | audio voice-onset |
| Intent window | `[t_onset − 500 ms, t_onset)` | unchanged |
| Rest window | random 500 ms slice from 15 s neutral baseline | random 500 ms slice from inter-trial-rest periods, sampled at least 5 s before any onset |
| Inner control | inner-speech trials (cued) | silent-attempt trials (un-cued) — the key contrast |
| Speech-specific lift | +0.052 bAcc | **target ≥ +0.10 bAcc to support H1** |

The Stage 11 ablation comparing pronounced-vs-baseline against inner-vs-baseline is the headline analysis here, not a side-experiment. If lift ≥ +0.10, we have evidence for an endogenous readiness signal independent of cued engagement.

---

## 5. Pre-registered decision criteria

To avoid the "tune it until it works" failure mode, the project commits **before data collection** to:

1. **Onset QC threshold.** Trials with audio-onset SNR below a fixed threshold (set on a pilot of 1 subject) are dropped uniformly; the threshold is not retuned post-hoc.
2. **Channel selection rule.** Same Stage 7 algorithm — top-K by per-subject |Cohen's d| at the Stage 5 band, ranked on training-fold subjects only inside each LOSO fold. K ∈ {2, 4} reported.
3. **Primary success criterion.** Speech-specific lift (pronounced vs silent-attempt) ≥ +0.10 bAcc with held-out-subject LOSO. Below this, H1 is rejected.
4. **Secondary criteria.** Topographic concentration shifts toward left-frontal-central (the canonical speech-motor signature) compared to ds003626's right-posterior result, and the discriminative band is more localized (theta or beta dominance, not flat broadband).
5. **Failure honesty.** A null result here (lift < +0.10) becomes the publishable finding: "low-channel scalp EEG does not detect endogenous pre-speech readiness in spontaneous production." That is a useful negative result; it is not a "we should keep tuning."

---

## 6. Risks and likely failure modes

- **Subjects unconsciously create their own internal cue** (a swallow, an inhalation, an eye-blink). These could become hidden onset predictors that look like neural readiness. Mitigation: monitor EOG/EMG and exclude trials where any of these precede the speech onset by < 1 s.
- **Audio onset is noisier than EMG onset for whispered or quiet productions.** Mitigation: instructed clear-voice production; pilot to validate SNR.
- **Sample size.** 12-15 subjects is small; if the true effect is ~+0.05 lift, we won't reach significance. Mitigation: pre-registered effect-size target of +0.10; below that we report null and stop.
- **Equipment / IRB / cost.** A custom data collection has hardware, ethics-approval, and recruitment overhead. Estimate: 6-12 weeks from green-light to first data; $5-25 k depending on EEG hardware and participant compensation.

---

## 7. Sequencing relative to the current pipeline

- The existing `src/` modules (epoching, onset detection, window extraction, preprocess, spectrum, features, evaluation, metrics) all transfer unchanged. The pipeline is dataset-agnostic by design.
- A new `src/io_spontaneous.py` module loads the new recordings (audio + EEG synchronized) and produces the same `TrialEEG` interface that `pipeline_ds003626.build_windows_for_session` returns. After that, every Stage 5-11 notebook runs as-is.
- Stage 12 conclusion gets a §9 amendment when results land.

---

## 8. Decisions resolved by the Council (2026-04-26)

The three open questions are now closed. Council rulings:

| Q | Council ruling | Reasoning summary |
|---|---|---|
| **Language** | **English** | Largest participant pool, easiest peer replication. Targeted Hindi collection follows once the foundational science is established. |
| **EEG hardware** | **Research cap (16-32 channels)** | Required to satisfy pre-registered criterion #4 (verifying the topographic shift toward left-frontal-central μ/β). Dry-electrode comes later, derived computationally from the research recording. |
| **Public release** | **Yes, on OpenNeuro** | Fills a real gap in the BCI literature; establishes external credibility; locks in protocol adherence. |

The Council additionally endorsed:
- The +0.10 bAcc lift pre-registration as a guard against tuning-to-success.
- Keeping EXG7/EXG8 face EMG as a *backup / latency-gradient* signal alongside audio voice-onset (not as the primary onset label).
- The matched silent-attempt control as the analytically isolating contrast.

---

## 9. Approved — concrete pre-data-collection actions

Now that the protocol is green-lit, the following are the actual unblockers before the first session is recorded. Listed in dependency order; each one can start as soon as its predecessors are complete or in flight.

| # | Action | Owner | Rough lead time |
|---|---|---|---|
| 1 | **IRB / ethics submission.** Adult-only consent; audio recording with destruction policy; EEG; participant compensation rate. | Stimuler PI | 4-8 weeks (IRB-dependent) |
| 2 | **Hardware procurement.** 16-32-channel research cap (BioSemi, Neuroscan, or g.tec; whichever the lab already operates). Close-talk microphone with deterministic timestamping. Hardware sync (TTL trigger box or shared word-clock). | Hardware lead | 2-6 weeks (lead time + delivery) |
| 3 | **Sync-rig validation pilot (N=1).** Record one practice session: confirm sub-millisecond audio↔EEG sync; measure audio-onset SNR; freeze the onset-detector threshold from this pilot only (per pre-registration §5). | Engineering lead | 1 week after hardware arrival |
| 4 | **Recruitment.** 12-15 right-handed native-English speakers, 18-50, normal hearing, no neurological / speech-language conditions. Two sessions per subject. | Study coordinator | 4-8 weeks rolling |
| 5 | **Stub `src/io_spontaneous.py`.** Placeholder loader with a typed interface matching `pipeline_ds003626.build_windows_for_session` so Stages 5-12 transfer the moment real data lands. *Defer until pilot recording exists* — the actual file format may not be known until then; speculating costs rework. | Research agent | 1 week after pilot recording |
| 6 | **Pre-registration on OSF.** File the protocol + hypotheses + decision criteria publicly *before* full data collection begins. Locks in §5 commitments. | Stimuler PI | 1-2 weeks (concurrent with action 4) |
| 7 | **Public dataset deposit plan.** Identify OpenNeuro contact, agree on metadata schema, draft README. Per Council ruling Q3, this is a deliverable not a maybe. | Study coordinator + research agent | week of first data |

A reasonable T+0 → T+12 weeks calendar:

```
T+0    : Council green-light (now)
T+0-2  : IRB drafting begins; hardware procurement initiated; OSF pre-registration drafting
T+2-6  : IRB review / hardware delivery / recruitment opens
T+6    : pilot N=1 sync-rig validation
T+7-12 : main data collection (12-15 subjects × 2 sessions)
T+13   : analysis using the existing Stage 5-12 pipeline (≤ 1 week given pipeline already exists)
T+14   : verdict on H1; conclusion update
```

The 13-week point is when this branch of the project produces its honest verdict. Until then, no further productisation work on the current bAcc 0.80 number — the council was explicit that the current result must not be released as "speech intent" without the cue-free replication.

---

Authors: research agent, 2026-04-26.
Status: **Council-approved**, awaiting IRB and hardware procurement to enter the recording phase.
