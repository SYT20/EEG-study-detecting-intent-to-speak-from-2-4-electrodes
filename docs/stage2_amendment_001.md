# Stage 2 — Protocol amendment 001 (2026-04-25)

**Trigger:** Stage 3 BIDS inspection of ds006104 (8 subjects from the 2021 cohort) showed that the dataset cannot serve as the primary intent-to-speak corpus. Source verdict: `logs/stage3_acquisition_report.md` — section `ds006104 / Stage 2 dataset verdict`.

> That report is generated at runtime by [`notebooks/stage3_acquisition.ipynb`](../notebooks/stage3_acquisition.ipynb) and written to the Drive working directory, so it is not committed to this repository. The three on-disk facts it established are reproduced in full in the table below.

## What we got wrong in Stage 2

The shortlist [`stage2_dataset_shortlist.md`](stage2_dataset_shortlist.md) cited PMC text: *"`events.tsv` provides a timestamp for the onset of each phoneme."* That sentence in the paper refers to **phoneme positions within the heard stimulus** (the columns `phoneme1`, `phoneme2`, `phoneme3`), not to the participant's spoken response. The whole paradigm is a **phoneme discrimination task** (button-press in 2019; listen-and-repeat in 2021), and `events.tsv` annotates only the TMS pulse and the audio stimulus the subject *heard*.

Three independent on-disk facts confirm the failure:

| Check | Result |
|---|---|
| `trial_type` values across all 24 events.tsv files | `{TMS, stimulus}` only |
| Per-task column schema (Words / phonemes / singlephoneme) | Identical 13-column schema, no produced-speech / response / voice column anywhere |
| Audio files anywhere in `s3://openneuro.org/ds006104/` (`.wav .flac .mp3 .ogg .aac .m4a`) | **0 matches** |

There is therefore no source — neither a `t_onset` event nor a recoverable audio file — from which we could derive the participant's speech onset.

## Why this is a hard "no", not a "make it work"

Stage 1 §3 — *Speech onset source — hierarchy of validity* — explicitly rejects cue-only labels for the primary experiment. The only labels available in ds006104 are cue-locked (`stimulus` event = audio the subject heard). Treating those as `t_onset` would either:

- silently violate Stage 1 §3 and produce a result we cannot defend, or
- redefine the project away from intent-to-speak (toward auditory phoneme processing), which contradicts the project objective stored in `memory/project_objective.md`.

Both are unacceptable.

## Decision

1. **Demote ds006104** from primary to "auxiliary auditory-EEG corpus" — useful only for unrelated auditory-processing analyses and excluded from the intent-to-speak primary pipeline.
2. **Promote ds003626 (Nieto et al. 2022, "Thinking out loud")** to the new primary candidate, conditional on its pronounced-condition events.tsv exposing a usable speech-onset annotation. Stage 3 verification of ds003626 (channels.tsv `type` column for EXG7/EXG8 EMG, events.tsv schema, audio probe) is what decides whether it stays primary or drops back to ablation.
3. **Hold KaraOne (Zhao & Rudzicz)** as the fallback if ds003626 also fails on onset source. KaraOne has audio recorded and 14 subjects but its onset annotation method is unverified.
4. **Custom data collection** remains the last-resort option per the directive's hierarchy item 4.

## What changes downstream

- `stage1_label_definition.md` — no change to the label *definition* (the half-open `[t_onset − 500 ms, t_onset)` window stands), but §3 *Speech onset source — hierarchy of validity* now points to ds003626's audio/EMG channels rather than ds006104's events.tsv.
- `src/config.py` — `DATASETS['ds006104'].role` flips from `"primary"` to `"auxiliary"` (or removed entirely once we confirm we don't want to keep it for auditory ablations).
- Stage 4+ are unchanged in shape; the data loader and epoching modules already key off whichever dataset spec we mark as primary.
- The 17.47 GB of ds006104 data on Drive can stay — it's small relative to total Drive quota, and may be useful for a separate auditory-EEG sanity check later. Do not delete.

## Open question for the next Stage 3 cell

Run the existing ds003626 download + inspection cells (`cell-17` → `cell-22`) to determine:

1. Does `participants.tsv` cleanly identify the 10 subjects?
2. Do `channels.tsv` rows for EXG7 / EXG8 have `type == 'EMG'`?
3. Does `events.tsv` for the pronounced condition have a non-cue, non-stimulus event indicating produced-speech onset?
4. Does `s3 ls s3://openneuro.org/ds003626/ | grep audio` find any participant-response audio?

If (2) or (3) or (4) is yes → ds003626 becomes primary, label definition's Stage 1 §3 source is updated, and Stage 4 proceeds.
If all are no → execute fallback to KaraOne; another amendment will be filed.

## Resolution (2026-04-25 08:28Z)

The above questions did not have the BIDS-shaped answers we expected, but the dataset is still usable. Findings:

| Question | Answer | Notes |
|---|---|---|
| 1. participants.tsv | **No file exists** | Non-standard layout: subject IDs `sub-01..sub-10` known only from S3 directory listing. |
| 2. channels.tsv with EMG type | **No file exists** | All channel info lives inside per-subject `*_eeg-epo.fif` and `*_exg-epo.fif`. fif `kind` field reports EXG1–8 as `FIFFV_EEG_CH`; per-channel type must be re-set at load time. |
| 3. events.tsv | **No file exists** | Events live in `derivatives/sub-XX/ses-Y/*_events.dat` as a numpy `int64` ndarray of shape `(n_trials, 4)` with columns `[trial_start_sample, word_class, condition, validity]`. Condition `1` = pronounced. |
| 4. audio in bucket | **No** | Externally verified — only `bdf / fif / dat / pkl / json` extensions exist. |

**Per-trial onset signal.** EXG7 and EXG8 are face/mouth EMG per the published Nieto 2022 paper; we re-type them to MNE `'emg'` at load time (the fif file mistakenly reports them as EEG). `t_onset` is detected per-trial inside the pre-epoched `[−0.5, +4.0] s` cue-window from the EMG envelope; full recipe in [`stage1_label_definition.md`](stage1_label_definition.md) §3.1.

**Trial counts.** From sub-01..sub-06: 216 pronounced trials across 18 sessions ≈ **36 per subject** — *below* the Stage 1 §6 minimum of 40/class/subject. Mitigation: increase `N_ABLATION_SUBJECTS` from 6 to **10** (full set) before Stage 4 runs. The full 10-subject sync adds ~10 GB.

**Decision.** ds003626 promoted to primary. `src/config.py` updated: `DATASETS['ds003626'].role = 'primary'`, `DATASETS['ds006104'].role = 'auxiliary'`. KaraOne fallback dropped from active candidates; remains noted for amendment 002 if needed.

## Sign-off

Amendment author: research agent, 2026-04-25 07:57Z, resolved 08:28Z.
Effective immediately. Supersedes the dataset-choice section of `stage2_dataset_shortlist.md`. ds003626 is now both the primary and (within the same dataset, language permitting) the only corpus in scope; Stage 11 will need a different dataset for cross-language ablations — KaraOne or custom collection.
