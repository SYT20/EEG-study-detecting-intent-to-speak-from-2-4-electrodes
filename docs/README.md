# Documentation index

These documents are the project's decision record. They were written **as the work progressed**, not
reconstructed afterwards — including the two amendments where a stage gate caught a mistake and the
protocol had to change.

Read them in this order.

| # | Document | What it settles |
|---|---|---|
| 0 | [`stage0_system_design_proposal.md`](stage0_system_design_proposal.md) | The **pre-experiment design proposal**: paradigm, electrode placement, Riemannian vs EEGNet modelling, and predicted accuracy — written before any data was touched. Useful as a record of what was expected. |
| 1 | [`stage1_label_definition.md`](stage1_label_definition.md) | The scientific question, the half-open intent window `[t_onset − 500 ms, t_onset)`, the onset-source validity hierarchy, and the six no-future-leakage invariants. Everything downstream imports these constants. |
| 2 | [`stage2_dataset_shortlist.md`](stage2_dataset_shortlist.md) | 14 candidate datasets ranked; rejections justified on license, missing audio, or absent onset ground truth. |
| 3 | [`stage2_discovery_report.md`](stage2_discovery_report.md) | Raw discovery evidence, preserved verbatim for audit. Fields that could not be confirmed from primary sources are explicitly marked `UNVERIFIED`. |
| 4 | [`stage2_amendment_001.md`](stage2_amendment_001.md) | **The primary dataset was wrong.** On-disk inspection showed `ds006104` has no produced-speech event and no participant audio. Demoted; `ds003626` promoted. |
| 5 | [`stage1_amendment_002.md`](stage1_amendment_002.md) | **The negative control was contaminated.** Rest windows moved from the pre-cue period to a neutral 15 s baseline block. This is why the headline number is 0.80 rather than a meaningless 0.99. |
| 6 | [`stage12_conclusion.md`](stage12_conclusion.md) | **The verdict.** What the evidence supports, what it does not, headline numbers, and honest product scoping. |
| 7 | [`future_experiment_spontaneous_speech.md`](future_experiment_spontaneous_speech.md) | The cue-free follow-up protocol — the only design that can separate endogenous readiness from cue-evoked engagement. Pre-registered success criterion: **≥ +0.10 bAcc** speech-specific lift. |
| 8 | [`osf_preregistration_spontaneous_speech.md`](osf_preregistration_spontaneous_speech.md) | An OSF pre-registration draft for that follow-up, so the analysis cannot be tuned to a target after the fact. |
| — | [`START_HERE.md`](START_HERE.md) | Practical runbook for executing the notebooks. |

---

## The short version

**Question.** Using only 2–4 EEG electrodes, can intent-to-speak be detected above chance *before*
speech onset, with artifact contamination explicitly bounded?

**Answer.** A pre-speech state is decodable at bAcc 0.801 / AUC 0.874 (LOSO, held-out subjects), and
2 channels cost only 0.023 bAcc. But the speech-*specific* component is just **+0.052** over silent
inner speech, and the discriminative channels are right-posterior rather than left-frontal-central.
The honest claim is **pre-speech-engagement-state detection with a small speech-specific component**,
not intent-to-speak decoding.

Full reasoning: [`stage12_conclusion.md`](stage12_conclusion.md). Numbers and figures:
[`../results/RESULTS.md`](../results/RESULTS.md).

---

## A note on the amendments

Two protocol changes appear in this record. Neither was a change of *question* — the goal stayed
"intent-to-speak detection from 2–4 EEG channels under controlled conditions" throughout. Each was
triggered by a stage gate failing, filed before any subsequent stage proceeded, and both tightened
the protocol toward stricter leakage guarantees and a more honest negative control.

They are published rather than folded in silently, because a study whose protocol never changed on
contact with real data is usually one that wasn't checking.
