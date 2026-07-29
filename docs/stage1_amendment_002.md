# Stage 1 — Amendment 002 (2026-04-26): rest-window source

**Trigger.** Stage 5 first-pass returned a "band" of 1–100 Hz with significant intent-vs-rest differences at every frequency bin. Investigation showed the cause: the rest window was contaminated.

## What was wrong

Stage 1 §2 originally placed both windows inside the same trial epoch:

- **Intent**: `[t_onset − 500 ms, t_onset)` — with median `t_onset = 0.43 s` post-cue, this window is `[−0.07 s, +0.43 s]` relative to cue, i.e. it straddles the cue and is **mostly post-cue**.
- **Rest** (original definition): `[−0.6, −0.1] s` (clipped to `[−0.5, −0.1] s` to fit inside the pre-epoched window) — entirely **pre-cue**.

Comparing those two windows is *not* "intent vs rest" — it is **cue-evoked broadband activation vs pre-cue baseline**. Of course the difference is huge and broadband. The speech-intent-specific signal is in there but is overwhelmed by visual / auditory cue-evoked activity, motor-readiness ramping, and the start of articulator pre-positioning.

## What changed

Rest windows are now sampled from each session's `*_baseline-epo.fif` — a single 15-second pre-trial neutral block per session, recorded before the participant begins any cued trials. No cue, no task, no speech. This is a true negative control.

### Implementation

`src/window_extraction.py` :
- New function `sample_baseline_windows(baseline_data, length_samples, n_windows, rng)` — returns N non-overlapping (or evenly spaced if N > 30) 500 ms slices from a 15 s baseline epoch.
- `extract_session_trials(...)` gains optional `baseline_epochs` and `rng` parameters. When `baseline_epochs` is provided, it overrides the per-trial pre-cue rest with a baseline-sampled rest of the same length. When omitted, the legacy pre-cue rest is used (kept as a fallback only).

`tests/test_window_extraction.py` :
- 4 new tests pin the contract: non-overlapping when capacity allows, evenly-spaced fallback when over-crowded, shape assertions, error on bad inputs.

## What does NOT change

- Stage 1 §2 intent-window definition (`[t_onset − 500 ms, t_onset)`) is unchanged.
- All Stage 1 §5 leakage invariants still hold — the constructors in `epoching.py` enforce them on every produced Window.
- The rest window length stays at 500 ms, so intent and rest tensors remain shape-aligned for every downstream stage.

## Trade-offs explicitly noted

- **Lost pairing.** With the old definition, every trial had intent and rest from the same recording moments — paired in the strict statistical sense. Now they're paired by index but drawn from independent times. The paired sign test is still valid (each trial is i.i.d. from its respective distribution), but a within-trial paired analysis is no longer possible. We accept this because the alternative — confounding cue-evoked activity with intent — is worse.
- **Per-session n cap.** A 15 s baseline at 256 Hz holds 30 non-overlapping 500 ms windows. Sessions with > 30 detected trials (none observed in the current 6-subject set) would use evenly-spaced overlapping starts. Not a problem in practice given ds003626's per-session pronounced-trial counts.
- **Subject-level baseline length variance.** All 18 sessions inspected so far have exactly one 15 s baseline epoch. If any session has fewer baseline samples than the intent-window length, `sample_baseline_windows` will raise — caught loudly, not silently.

## Sign-off

Author: research agent, 2026-04-26.
Effective immediately. Supersedes the rest-window placement guidance in `stage1_label_definition.md` §2 (the intent-window placement is unchanged). Stage 5 notebook re-run pending.
