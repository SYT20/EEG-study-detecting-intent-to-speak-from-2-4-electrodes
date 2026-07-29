# Stage 2 — Dataset Discovery, Ranking, and Validation

**Status:** **AMENDED 2026-04-25.** Original verdict (ds006104 primary + ds003626 ablation) is superseded by [`stage2_amendment_001.md`](stage2_amendment_001.md) — ds006104 turned out to have no produced-speech annotation and no participant-response audio when inspected on disk (Stage 3 verdict). New primary candidate is **ds003626**, conditional on its pronounced-condition having a usable onset signal; **KaraOne** is the fallback.
**Gate rule:** Stage 3 begins only after Stage 2 passes its tests (§7) AND the user selects a primary dataset.

---

## 1. Candidates discovered

Full shortlist, with primary-source links, in [the agent research report embedded below](#appendix-a--full-discovery-report). Summary of what passed initial filtering:

| Rank | Dataset | Task | Onset source | Ch | Fs (Hz) | Lang | Subj | License | Tier |
|------|---------|------|--------------|----|---------|------|------|---------|------|
| 1 | **ds006104** — Pérez-Bellido 2025 | Overt phoneme repetition | **Audio-aligned phoneme onsets** in BIDS `events.tsv` | 64 (62 analyzed) | 2000 (raw) / 256 (proc) | English | 24 (2 cohorts: 8+16) | CC-BY 4.0 | **TIER 1** |
| 2 | **ds003626** — Nieto 2022 "Thinking out loud" | Inner / Pronounced / Visualized | EXG7+EXG8 are face/mouth EMG (per README-adjacent docs) → physiological onset possible; audio-recording status **UNVERIFIED** | 128 EEG + 8 EXG | 1024 → 256 | Spanish | 10 | Open (OpenNeuro) | **TIER 1.5** |
| 3 | ~~T-MSPD "Pragmatic Mandarin" (s41597-025-06213-z)~~ | Overt + silent + imagined with sEMG + audio | Audio spectrogram energy thresholding + sEMG, hardware-synced @ 0.23 ms | 64, 10-20, NeuroScan SynAmps2 | 1000 | Mandarin | 30 | **CC BY-NC-ND 4.0** (Science Data Bank, `cstr.cn/31253.11.sciencedb.2441644`) | **REJECT** — non-commercial no-derivs license |
| 4 | ~~3M-CPSEED (s41597-025-06346-1)~~ | Overt + mouthed + imagined Pinyin | **Cue onset only — "no audio or video was recorded"** | Heterogeneous: 32-ch Enobio (S1–15) / 128-ch Neuracle (S16–20) | 500 / 1000→500 | Mandarin (10 Pinyin syllables) | 20 | CC-BY 4.0 likely | **REJECT** — no acoustic onset means the pre-onset-500 ms window we need is not reconstructible |
| 5 | KaraOne (Zhao & Rudzicz 2015) | Imagined + overt phonemes | Cue-locked state transitions; Kinect audio present but onset-annotation method **UNVERIFIED** | 64 (62 usable) | 1000 | English | 14 | Academic-free | TIER 1.5 |
| 6 | FEIS (Zenodo 3554128) | Listen + imagined + spoken phonemes | UNVERIFIED | **14** (Emotiv EPOC+) | UNVERIFIED | English + Mandarin | 23 | ODC-By 1.0 | TIER 2 (borderline — channels thin) |

Rejected as not fit for purpose: Broderick (listening-only), BCI Competition IV (motor imagery), Verwoert / VocalMind (invasive iEEG/sEEG), Chisco (imagined-only).

---

## 2. Why ds006104 is the recommended primary

Verified against the Pérez-Bellido 2025 paper [PMC12174370](https://pmc.ncbi.nlm.nih.gov/articles/PMC12174370/):

- **Events exposed in BIDS `events.tsv`** (quoted from the paper):
  - "second (final) TMS pulse of the pair"
  - "sound stimulus onset"
  - "subsequent phoneme onsets"
  - "presented (true) and identified sound stimuli"
  - control-vs-TMS trial condition tag (LipM1 / TongueM1 / BA44 / BA6 / Control)
  - articulatory features per consonant
- **TMS is a complication**, not a blocker. The paper documents **40 random catch trials per run** that are **non-stimulated controls**, plus a 2021 sub-protocol in which participants "listen to single phonemes without TMS and to repeat the sound they heard." Those repetition trials are **exactly** the speech-production events we need, and the `events.tsv` exposes a control trial label so we can subset cleanly to TMS-free speech.
- **Onset source = audio-aligned phoneme onsets**, i.e., the top tier of §3 in [stage1_label_definition.md](stage1_label_definition.md). `t_onset` comes from the phoneme-onset timestamp, not a cue.
- **62 analyzed channels on a 10-20 montage** (CPz reference, AFz ground, 2000 Hz). This gives more than enough coverage to subselect 2–4 electrodes over speech-motor cortex (e.g., C3/C4/Cz/FC3/FC4) for the primary experiment and to run a 2-vs-4 ablation in Stage 11.
- **24 subjects across two cohorts (8 + 16)**. Cohort structure is itself useful — the pipeline can be developed on cohort 1 and held-out-tested on cohort 2 as an external validation.
- **License: CC-BY 4.0, no gating.** Downloadable directly from OpenNeuro `ds006104` and OSF `3ZFKU`.
- **Code reference:** `github.com/mcjpedro/speech_decoding` from the authors — useful for cross-checking preprocessing but NOT adopted as a dependency (we implement our own pipeline to avoid inherited bugs).

### Known weaknesses of ds006104 we will document

- **Cued repetition, not spontaneous speech.** Every intent window is time-locked to an external stimulus + an instruction to repeat. This biases the pre-onset EEG toward auditory-processing and task-preparation activity rather than endogenous intent. Our conclusion must explicitly scope to "cued speech-production intent" unless we add a spontaneous condition later (Stage 11 ablation or a custom collection).
- **English only.** A Mandarin or Spanish replication would require switching to candidate #3 or #2. Per the language-controlled-variable policy, this is acceptable for the primary experiment.
- **TMS trials require filtering.** Catch/control trial selection must be verified empirically in Stage 4 by inspecting the `events.tsv` before any epoching. A simple pre-flight check: count trials with `trial_type == 'control'` (or whatever the exact column is) per subject — it should be roughly 40 × number_of_runs.
- **Two cohorts collected on different years (2019, 2021) with different protocols.** The 2019 cohort is button-press discrimination only (no overt speech) — we must **exclude cohort 2019** from the primary speech-production experiment and use only the 2021 cohort's repetition trials. This drops effective N from 24 to 16.

---

## 3. Why ds003626 (Nieto) is #2, not #1

- **Pro:** dense 128-ch BioSemi, Spanish, 10 subjects, widely reproduced in the literature. EXG7/EXG8 appear to be face/mouth EMG (per the README and associated docs) — this opens a route to EMG-derived onset.
- **Con (load-bearing):** primary-source confirmation of whether **audio is recorded during the pronounced condition** could not be obtained via WebFetch (Nature Sci Data page returns 303 redirects; bioRxiv preprint returns 403). Without that confirmation, the onset label for the pronounced condition would be either cue-locked (weak) or EMG-derived (stronger but requires us to validate the EMG → onset pipeline against audio we do not have).
- **Verdict:** usable as a **Stage 11 cross-language ablation** (Spanish vs. English) once the primary pipeline is proven on ds006104, provided we either (a) extract onset from EXG7/EXG8 EMG and validate it against a subset with known cue-to-speech latency, or (b) accept cue-locked onset with a documented latency distribution.

---

## 4. Datasets we are not picking and why

- **T-MSPD "Pragmatic Mandarin" (s41597-025-06213-z):** *(verified 2026-04-24)* technically the most methodologically ideal candidate — 64-ch NeuroScan at 1 kHz, simultaneous sEMG + audio, hardware sync at 0.23 ms, audio-spectrogram-thresholded onsets, 30 subjects. **Rejected on license:** CC BY-NC-ND 4.0 (non-commercial, no-derivatives), which conflicts with Stimuler product use and the "derivatives" needed for any downstream model work. Pin for possible revisit only if (a) authors grant a research/commercial exception, or (b) the project scope shifts to pure research.
- **3M-CPSEED (s41597-025-06346-1):** *(verified 2026-04-24)* **Rejected on ground truth.** Quoted from the paper: *"no audio or video was recorded during the experiment"* and *"a trigger event marker was set at the onset of each trial to record its precise start time."* Only cue-onset triggers are available — there is no acoustic or physiological marker of voice onset, so the `[t_onset − 500 ms, t_onset)` intent window defined in Stage 1 cannot be constructed from this dataset. Also uses two different amplifiers (32-ch Enobio for S1–15, 128-ch Neuracle for S16–20), which would require careful subject-aware normalization.
- **KaraOne:** cue-locked onset, ~132 trials/subject — on the low side for subject-specific training with our leakage constraints. Acceptable fallback.
- **FEIS:** 14 Emotiv channels is the minimum the dataset offers; it's a usable **low-channel-reality-check** — if a pipeline that works on ds006104's 62 channels also works after restricting to FEIS's 14, that's evidence the signal survives sparse montages. Keep for Stage 11.
- **Chisco, Verwoert, VocalMind, Broderick, BCI-IV:** rejected for the reasons in §1.

---

## 5. Confounds introduced by the chosen dataset

Called out now so they do not become surprises later.

1. **TMS artifact carryover.** Even on control trials, the subject sits in a TMS setup; expect higher-than-usual muscle tension baselines. Mitigation: compare control-trial resting EEG spectra to a published non-TMS resting-EEG baseline in Stage 5, and flag if 50/100 Hz envelope is elevated.
2. **Cue-induced activity in the -500 ms window.** The audio stimulus ends before the repetition; our -500 ms intent window sits in the gap. We must verify from `events.tsv` that stimulus offset is at least ~500 ms before phoneme onset, otherwise the intent window will overlap stimulus-processing activity. If it does overlap, the window must be shortened (documented as a Stage 5 decision).
3. **Articulatory planning leakage into overt-speech EMG.** The final 50–100 ms before phoneme onset often carries articulator pre-positioning muscle activity. Our Stage 6 artifact-control must test sensitivity to this: model performance on windows `[−500, 0) ms` vs. `[−500, −100) ms` — if dropping the last 100 ms collapses accuracy, we are reading EMG, not intent.
4. **Cohort 2021 vs. cohort 2019 mismatch.** Documented in §2; we will subset to 2021-cohort repetition trials only.

---

## 6. Stage 2 gate tests (status)

| # | Test | Status |
|---|------|--------|
| T1 | Task type of chosen dataset is intent-to-speak / overt-speech, not a proxy | **PASS** for ds006104 (overt repetition with phoneme-onset timestamps) |
| T2 | Speech-onset labeling method is verified from primary sources | **PASS** — audio-aligned phoneme onsets per the paper |
| T3 | Channel count and sampling rate verified | **PASS** — 64-ch cap, 62 analyzed, 2000 Hz raw |
| T4 | Language verified and fixed | **PASS** — English; primary experiment stays English |
| T5 | Accessibility verified (no gating) | **PASS** — CC-BY 4.0, OpenNeuro + OSF |
| T6 | Known confounds explicitly documented | **PASS** — §5 |
| T7 | User has approved the primary dataset choice | **PASS** — ds006104 primary, ds003626 ablation (user decision 2026-04-24) |

---

## 7. Proposed Stage 3 acquisition plan (contingent on approval)

1. Provision Drive layout `/data/raw`, `/data/processed`, `/features`, `/models`, `/results`, `/logs`, `/optuna` (paths fixed in Stage 4 config).
2. Download ds006104 via OpenNeuro `aws s3 sync s3://openneuro.org/ds006104 ...` or `openneuro-cli`. Verify integrity via OpenNeuro's published MD5/SHA sidecars.
3. Inspect `participants.tsv`, `events.tsv` samples from 2 subjects to confirm (a) the control-trial label, (b) the phoneme-onset event column, (c) the stimulus-to-phoneme latency distribution in §5-2.
4. Log any mismatch between paper description and on-disk reality before proceeding.
5. Stage 3 gate: on-disk reality matches the paper; we can deterministically produce `(subject_id, trial_idx, t_onset_seconds, trial_type)` rows for every valid 2021-cohort repetition trial. If any mismatch, stop and resolve before Stage 4.

---

## 8. Decision required

Choose **one** primary dataset to acquire in Stage 3. Ablation datasets (Stage 11) can be added later without re-gating.

Recommended: **ds006104** (English, audio-aligned onsets, 16 usable subjects in 2021 cohort, CC-BY 4.0).

---

## Appendix A — Full discovery report

Produced by a research subagent on 2026-04-24, verified against primary sources where accessible. Unverified fields are labelled `UNVERIFIED` and must not be cited as fact.

*(Agent output preserved in [stage2_discovery_report.md](stage2_discovery_report.md).)*

## Appendix B — Primary sources cited

- Pérez-Bellido et al. 2025, *Scientific Data* — [nature.com/articles/s41597-025-05187-2](https://www.nature.com/articles/s41597-025-05187-2) ; [PMC12174370](https://pmc.ncbi.nlm.nih.gov/articles/PMC12174370/) ; OpenNeuro [ds006104](https://openneuro.org/datasets/ds006104) ; code [github.com/mcjpedro/speech_decoding](https://github.com/mcjpedro/speech_decoding)
- Nieto et al. 2022, *Scientific Data* — [nature.com/articles/s41597-022-01147-2](https://www.nature.com/articles/s41597-022-01147-2) ; [PubMed 35165308](https://pubmed.ncbi.nlm.nih.gov/35165308/) ; OpenNeuro ds003626 ; [github.com/N-Nieto/Inner_Speech_Dataset](https://github.com/N-Nieto/Inner_Speech_Dataset)
- KaraOne (Zhao & Rudzicz) — [cs.toronto.edu/~complingweb/data/karaOne/karaOne.html](http://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html)
- FEIS — [Zenodo 3554128](https://zenodo.org/records/3554128) ; [github.com/scottwellington/FEIS](https://github.com/scottwellington/FEIS)
- Pragmatic Mandarin — [nature.com/articles/s41597-025-06213-z](https://www.nature.com/articles/s41597-025-06213-z)
- 3M-CPSEED — [nature.com/articles/s41597-025-06346-1](https://www.nature.com/articles/s41597-025-06346-1)
- Rejected: Chisco [nature.com/articles/s41597-024-04114-1](https://www.nature.com/articles/s41597-024-04114-1); Verwoert iEEG [nature.com/articles/s41597-022-01542-9](https://www.nature.com/articles/s41597-022-01542-9); VocalMind [nature.com/articles/s41597-025-04741-2](https://www.nature.com/articles/s41597-025-04741-2); Broderick listening [datadryad.org/stash/dataset/doi:10.5061/dryad.070jc](https://datadryad.org/stash/dataset/doi:10.5061/dryad.070jc); BCI Competition IV [bbci.de/competition/iv](https://www.bbci.de/competition/iv/).
