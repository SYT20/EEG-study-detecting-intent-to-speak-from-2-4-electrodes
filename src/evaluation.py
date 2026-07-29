"""Stage 8 evaluation framework — leakage-safe leave-one-subject-out CV
with in-fold channel re-ranking and in-fold per-subject normalization.

Why this lives in one place: any deviation from this contract (e.g. a
notebook that fits a scaler on the whole dataset, or selects channels
on all subjects) is a leakage bug. By having ONE function that owns the
fold structure, Stage 9 only needs to verify this function's invariants
to certify the protocol.

The training data inside a fold is the union of all trials from
training subjects; the held-out subject's trials are the test set.
This is a strict speaker-out protocol — the subject-wise generalization
question, which is the relevant one for a BCI: can we decode a *new*
person's intent without re-calibration?

Channel re-ranking (optional but on by default): when `n_select` is
provided, channels are ranked using the training subjects' trials only,
inside each fold. This guarantees test-subject information cannot
influence channel choice.

Per-subject z-score (optional but on by default): each subject's feature
distributions are centred to zero mean / unit std *within the fold's
training subjects only*. The held-out subject's features are z-scored
against THE HELD-OUT SUBJECT's own statistics computed across only their
own trials — this is the inference-time analogue (a new user always
gets normalised against their own running statistics).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from features import select_channels
from metrics import summary


@dataclass(frozen=True)
class FoldResult:
    """One fold's outcome."""
    held_out_subject: str
    n_train_trials: int
    n_test_trials: int
    selected_channels: tuple[str, ...]
    metrics: dict
    y_true: tuple[int, ...]
    y_score: tuple[float, ...]
    y_pred: tuple[int, ...]


@dataclass(frozen=True)
class CVResult:
    """Aggregate over all LOSO folds."""
    model_name: str
    feature_name: str
    n_select: int
    folds: tuple[FoldResult, ...]
    pooled_metrics: dict
    note: str = ""


def _per_subject_zscore_train(
    X: np.ndarray, sids: np.ndarray
) -> tuple[np.ndarray, dict]:
    """Z-score each training trial against its own subject's mean+std.
    Returns (z, stats) where stats[sub] = (mean, std) for re-using on test.
    """
    out = np.empty_like(X, dtype=np.float64)
    stats: dict = {}
    for s in np.unique(sids):
        idx = sids == s
        m = X[idx].mean(axis=0, keepdims=True)
        sd = np.maximum(X[idx].std(axis=0, keepdims=True), 1e-12)
        out[idx] = (X[idx] - m) / sd
        stats[str(s)] = (m, sd)
    return out, stats


def _per_subject_zscore_test(X_test: np.ndarray) -> np.ndarray:
    """Z-score the held-out subject against THEIR OWN statistics. This
    matches inference-time behaviour where each new user normalises against
    their own observed activity, not against unseen training subjects.
    """
    m = X_test.mean(axis=0, keepdims=True)
    sd = np.maximum(X_test.std(axis=0, keepdims=True), 1e-12)
    return (X_test - m) / sd


def loso_cv(
    *,
    X_intent_features: np.ndarray,   # (n_trials, n_channels, n_features)
    X_rest_features: np.ndarray,     # same shape
    X_intent_raw: np.ndarray,        # (n_trials, n_channels, n_samples) for channel ranking
    X_rest_raw: np.ndarray,
    sfreq: float,
    band: tuple[float, float],
    channel_names: Sequence[str],
    subject_ids: Sequence[str],
    model_factory: Callable,
    n_select: int | None = 4,
    forced_channels: Sequence[int] | None = None,
    apply_zscore: bool = True,
    model_name: str = "model",
    feature_name: str = "all_features",
) -> CVResult:
    """Run leave-one-subject-out CV.

    Steps inside each fold:
      1. Identify train (all subjects except held-out) vs test (held-out).
      2. Channel selection: if `forced_channels` is given, use them; else
         rank channels via `features.select_channels` on training subjects
         only and take the top `n_select`.
      3. Build (n_trials, n_features_selected) matrices for train and
         test by indexing the pre-computed feature tensors at the
         selected channels and flattening (channel × feature).
      4. Build labels: 1 = intent, 0 = rest. Each pair (intent, rest)
         contributes 2 rows with shared subject_id.
      5. Per-subject z-score with the train/test asymmetry described
         above (training stats per subject; test stats from held-out
         subject's own trials).
      6. Fit the model on training data; predict on test.

    Returns a CVResult with per-fold metrics + pooled metrics.
    """
    sids_arr = np.asarray(subject_ids)
    unique_subs = np.unique(sids_arr).tolist()

    fold_results: list[FoldResult] = []
    pooled_y_true, pooled_y_score, pooled_y_pred = [], [], []

    for held in unique_subs:
        train_mask = sids_arr != held
        test_mask = ~train_mask

        # Channel selection — fit on training subjects only.
        if forced_channels is not None:
            sel_idx = list(forced_channels)
            sel_names = [channel_names[i] for i in sel_idx]
        else:
            assert n_select is not None
            sel = select_channels(
                x_intent=X_intent_raw[train_mask],
                x_rest=X_rest_raw[train_mask],
                sfreq=sfreq,
                band=band,
                channel_names=list(channel_names),
                subject_ids=sids_arr[train_mask].tolist(),
                n_select=n_select,
                train_subject_ids=sids_arr[train_mask].tolist(),
            )
            sel_idx = list(sel.selected_indices)
            sel_names = list(sel.selected_channels)

        # Slice features to selected channels and flatten (chan × feat).
        feat_int_train = X_intent_features[train_mask][:, sel_idx, :].reshape(
            train_mask.sum(), -1
        )
        feat_rest_train = X_rest_features[train_mask][:, sel_idx, :].reshape(
            train_mask.sum(), -1
        )
        feat_int_test = X_intent_features[test_mask][:, sel_idx, :].reshape(
            test_mask.sum(), -1
        )
        feat_rest_test = X_rest_features[test_mask][:, sel_idx, :].reshape(
            test_mask.sum(), -1
        )

        # Stack intent (label 1) + rest (label 0). Subject IDs are repeated.
        X_train = np.concatenate([feat_int_train, feat_rest_train], axis=0)
        y_train = np.concatenate([
            np.ones(feat_int_train.shape[0], dtype=int),
            np.zeros(feat_rest_train.shape[0], dtype=int),
        ])
        sids_train = np.concatenate([sids_arr[train_mask], sids_arr[train_mask]])

        X_test = np.concatenate([feat_int_test, feat_rest_test], axis=0)
        y_test = np.concatenate([
            np.ones(feat_int_test.shape[0], dtype=int),
            np.zeros(feat_rest_test.shape[0], dtype=int),
        ])

        if apply_zscore:
            X_train, _ = _per_subject_zscore_train(X_train, sids_train)
            X_test = _per_subject_zscore_test(X_test)

        clf = model_factory()
        clf.fit(X_train, y_train)
        if hasattr(clf, "decision_function"):
            y_score = clf.decision_function(X_test)
        elif hasattr(clf, "predict_proba"):
            y_score = clf.predict_proba(X_test)[:, 1]
        else:
            y_score = clf.predict(X_test).astype(float)
        y_pred = clf.predict(X_test)

        m = summary(y_test, y_score, y_pred)
        fold_results.append(FoldResult(
            held_out_subject=held,
            n_train_trials=int(X_train.shape[0]),
            n_test_trials=int(X_test.shape[0]),
            selected_channels=tuple(sel_names),
            metrics=m,
            y_true=tuple(int(v) for v in y_test),
            y_score=tuple(float(v) for v in y_score),
            y_pred=tuple(int(v) for v in y_pred),
        ))
        pooled_y_true.extend(y_test.tolist())
        pooled_y_score.extend(y_score.tolist())
        pooled_y_pred.extend(y_pred.tolist())

    pooled = summary(
        np.asarray(pooled_y_true),
        np.asarray(pooled_y_score),
        np.asarray(pooled_y_pred),
    )

    return CVResult(
        model_name=model_name,
        feature_name=feature_name,
        n_select=n_select if forced_channels is None else len(list(forced_channels)),
        folds=tuple(fold_results),
        pooled_metrics=pooled,
        note=(
            f"LOSO CV across {len(unique_subs)} subjects. "
            f"{'Forced channels: ' + str(list(forced_channels)) if forced_channels is not None else 'In-fold channel re-ranking on training subjects only.'} "
            f"Per-subject z-score: {'on' if apply_zscore else 'off'}."
        ),
    )
