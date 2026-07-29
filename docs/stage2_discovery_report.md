# Stage 2 — Full Discovery Report (research subagent output, 2026-04-24)

> Preserved verbatim for audit. All `UNVERIFIED` fields must not be cited as fact. See [stage2_dataset_shortlist.md](stage2_dataset_shortlist.md) for the synthesized ranking.

---

## Summary Table

| # | Dataset | Task type | Onset source | Channels | Fs (Hz) | Language | Subj / Trials | Access | Tier |
|---|---------|-----------|--------------|----------|---------|----------|---------------|--------|------|
| 1 | ds006104 "EEG for speech decoding" (Pérez-Bellido et al., 2025) | Overt repetition of phonemes/CV/words | Audio timestamps for phoneme onset in events.tsv | 64 EEG (62 processed), 10-20 | 2000 (raw), 256 (proc) | English | 8 + 16 subj; 476–920 trials | OpenNeuro ds006104 + OSF 3ZFKU, CC-BY 4.0 | **TIER 1** |
| 2 | Nieto et al. 2022 "Thinking out loud" (ds003626) | Inner, **Pronounced (overt)**, Visualized | UNVERIFIED — paper text suggests cue-locked trial structure; audio recording during pronounced condition UNVERIFIED | 128 EEG + 8 EOG/EMG (BioSemi ActiveTwo) | 1024 | Spanish (4 words: arriba/abajo/derecha/izquierda) | 10 subj; ~560 trials total, subset pronounced | OpenNeuro ds003626, open | **TIER 1.5** |
| 3 | 3M-CPSEED (Wang et al., 2025) | Overt + mouthed + imagined Chinese Pinyin | UNVERIFIED (paywalled body, abstract cites "synchronous three-paradigm") | UNVERIFIED (high-density, exact count UNVERIFIED) | UNVERIFIED | Mandarin Pinyin syllables | 20 subj; 1800 validated trials | Scientific Data 2025, repository UNVERIFIED | **TIER 1 (candidate)** |
| 4 | Pragmatic Mandarin multimodal (2025, s41597-025-06213-z) | Overt + silent + imagined WITH simultaneous sEMG + audio | Audio + sEMG available for precise onset | UNVERIFIED exact EEG count | UNVERIFIED | Mandarin | 30 subj | Nature Sci Data 2025, open | **TIER 1 (candidate)** |
| 5 | ds007602 "EEG-Speech Brain Decoding" | Overt `speechopen` task, WAV files recorded | Audio WAVs present; explicit onset annotation UNVERIFIED | UNVERIFIED (EDF) | UNVERIFIED | UNVERIFIED | 3 subj | OpenNeuro ds007602 | **TIER 1 (small)** |
| 6 | KaraOne (Zhao & Rudzicz 2015) | Imagined + overt ("speaking state") phonemes/words | Cue-based state transitions; audio via Kinect but onset labeling method UNVERIFIED (appears cue-based) | 64 ch (62 usable, 10-20) | 1000 | English | 14 subj; ~132 trials | U. Toronto site, academic-free, ~24 GB | **TIER 1.5** |
| 7 | FEIS (Wellington/Clayton 2019) | Listen + imagined + spoken phonemes | Onset labeling UNVERIFIED in documentation | **14 ch** (Emotiv EPOC+) | UNVERIFIED | 21 English + 2 Mandarin | 23 subj | Zenodo 3554128, ODC-By 1.0, ~1.6 GB | **TIER 2 (borderline)** |
| 8 | Chisco (Zhang et al., 2024) | Imagined only (reading then imagined) | N/A (imagined) | 128 (125 EEG analyzed) Quik-Cap | 1000→500 | Mandarin | 5 subj; 6681 trials each | OpenNeuro, CC0 | **TIER 2 (proxy)** |
| 9 | Verwoert 2022 Speech Production in iEEG | Overt (reading aloud), audio aligned | Audio-aligned (iBIDS/NWB) | **Intracranial sEEG** (1103 total) | — | Dutch | 10 patients; 100 words | Available | **REJECT** (invasive, not scalp) |
| 10 | VocalMind 2025 (Zenodo 14696348) | Vocalized/mimed/imagined Mandarin | Audio WAVs for vocalized | **Intracranial sEEG** | — | Mandarin | 1 subj, 67.85 min | Zenodo CC-BY | **REJECT** (invasive) |
| 11 | Broderick et al. (Dryad 10.5061/dryad.070jc) | Listening to audiobook | N/A | 128 | — | English | 19 | Dryad | **REJECT** (listening only) |
| 12 | BCI Competition IV | Motor imagery (hand/foot/tongue) | — | 64 | 1000 | — | 7 | bbci.de | **REJECT** (no speech production) |
| 13 | Chinese spoken word production (s41597-025-05671-9) | Overt picture naming | **Voice key** latencies via PST Serial Response Box; no raw audio files in records | 64 EEG + EOG | 500 | Mandarin | 87 | OSF NMKE5, CC-BY-NC-ND | **TIER 1.5** |
| 14 | CIRE Chinese EEG speech intention with prosodic emotion | UNVERIFIED (speech intention paradigm) | UNVERIFIED | UNVERIFIED | UNVERIFIED | Mandarin | UNVERIFIED | Sci Data 2025 | UNVERIFIED |

## Per-candidate verified facts

**1. ds006104 / Pérez-Bellido 2025 (TIER 1)** — "An open-access EEG dataset for speech decoding: Exploring the role of articulation and coarticulation" (Sci Data 2025, s41597-025-05187-2). Overt: "subjects listened to and repeated six consonants and five vowels" in CV/real/pseudo-word contexts. Events file provides "a timestamp for the onset of each phoneme" and the final TMS pulse. 64-ch 10-20 cap, CPz reference, AFz ground, 2000 Hz raw (256 Hz processed). Two cohorts (N=8, N=16); 476–920 trials/subj. Hosted at OpenNeuro ds006104 + OSF 3ZFKU, CC-BY 4.0.

**2. Nieto 2022 "Thinking out loud" / ds003626 (TIER 1.5)** — Confirmed from Sci Data 2022 that the dataset DOES include a pronounced (overt) condition alongside inner and visualized conditions. 10 subjects, BioSemi ActiveTwo 128 active EEG + 8 external EOG/EMG channels, 1024 Hz sampling (decimated to 256 Hz in preprocessed derivatives). Spanish command words (arriba/abajo/derecha/izquierda). Open via OpenNeuro ds003626. **Critical gap**: I could not confirm from primary sources whether the pronounced condition includes synchronized audio or audio-derived onsets, or whether it is purely cue-locked. Multiple fetch attempts to the Nature paper and OpenNeuro page failed (303 redirects). The 8 external channels likely include EMG which *could* provide onset, but this is UNVERIFIED. This is the strongest gap to close in Stage 2.

**3. 3M-CPSEED (TIER 1 candidate)** — Sci Data 2025 s41597-025-06346-1. First public EEG dataset explicitly comparing overt, mouthed, and imagined Chinese Pinyin in the same subjects. 20 participants, 1800 validated trials. Full channel count, sampling rate, onset labeling, and repository URL are UNVERIFIED (paper body was paywalled to WebFetch; only abstract accessible).

**4. Pragmatic Mandarin multimodal (TIER 1 candidate)** — Sci Data 2025 s41597-025-06213-z. 30 subjects, simultaneous EEG + sEMG + audio across overt/silent/imagined. The sEMG stream directly enables EMG-based speech onset labeling. Exact channel count and repository URL UNVERIFIED. If confirmed dense-array, this is the most methodologically ideal dataset in the shortlist because it gives you independent onset ground truth from both audio and sEMG.

**5. ds007602 "EEG-Speech Brain Decoding"** — OpenNeuro. Task `speechopen` = "participants vocalize visually presented text"; vocal recordings stored as WAV in `beh/`. Only 3 subjects visible in folder structure. Sampling rate, channel count, onset event annotation UNVERIFIED (EDF files, README thin).

**6. KaraOne (TIER 1.5)** — U. Toronto CompLing site. 14 subj, 64-ch Neuroscan (62 non-ocular), 1000 Hz, English. Trial structure is stimulus → thinking → speaking states with 2 s articulator-positioning buffer; **state transitions appear cue-locked, not audio-aligned** (Kinect records audio and face but no mention of envelope/manual annotation in the public doc). ~132 trials/subj, ~24 GB, academic free with citation required.

**7. FEIS (TIER 2 borderline)** — Zenodo 3554128. Overt "speaking" phase exists alongside listen+imagined; audio is included. However, only **14 channels** (Emotiv EPOC+: F3 FC5 AF3 F7 T7 P7 O1 O2 P8 T8 F8 AF4 FC6 F4) — this is the minimum raw count but gives only ~4 useful frontal/central electrodes for pre-motor/speech-motor signals. 23 subj, 16 phonemes or Mandarin syllables, 1.6 GB, ODC-By 1.0. Onset labeling method UNVERIFIED.

**8. Chisco** — Imagined-only, not overt. TIER 2 proxy; useful only as transfer-learning pretraining source.

**9–12. REJECTS** — Verwoert (iEEG invasive), VocalMind (sEEG invasive, N=1), Broderick (listening only), BCI Competition IV (motor imagery).

**13. Chinese spoken word production (s41597-025-05671-9)** — 87 Mandarin speakers, overt picture naming, 64-ch EEG, 500 Hz. Onset via **voice key** (PST Serial Response Box) from target onset — this gives reaction time but raw audio files do not appear to be in the data records, so onset precision is voice-key-hardware limited (~ms-scale but no envelope realignment possible). CC-BY-NC-ND limits commercial use.

## Key unresolved questions closed in main document

1. **ds003626 Nieto** — partially closed via a web-search pull that surfaced: EXG7/EXG8 are treated as face/mouth EMG in the README-adjacent docs (bandpass 1–20 Hz for EMG control, correlated against EEG to remove blink/gaze/mouth). Whether an audio channel is co-recorded during the pronounced condition remains UNVERIFIED — the Nature and bioRxiv landing pages block WebFetch.
2. **T-MSPD / 3M-CPSEED** — closed on 2026-04-24 via a second research pass (PMC + ResearchGate + Science Data Bank routes). Findings:
   - **T-MSPD (s41597-025-06213-z):** 64-ch NeuroScan SynAmps2 @ 1000 Hz, audio spectrogram-energy-thresholded onset + sEMG, 30 subjects, hosted at `cstr.cn/31253.11.sciencedb.2441644`. **License CC BY-NC-ND 4.0 → dealbreaker for Stimuler product use.** REJECT.
   - **3M-CPSEED (s41597-025-06346-1):** quote from paper: *"no audio or video was recorded during the experiment"* → only cue-onset triggers, no acoustic/physiological voice-onset ground truth. REJECT on ground truth. Amplifier also varies across subjects (Enobio 32-ch @ 500 Hz for S1–15, Neuracle 128-ch @ 1000→500 Hz for S16–20).
3. **ds007602** — not closed. Small (N=3); parked, not critical.
