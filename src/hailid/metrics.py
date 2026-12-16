"""Verification metrics.

Contingency notation: a = hits, b = false alarms, c = misses, d = correct negatives.
All functions accept scalars or NumPy arrays (used by the bootstrap).

Note: models trained with ``scale_pos_weight`` output scores, not calibrated
probabilities. Brier scores of raw scores are only for comparison between
models; reliability is assessed on isotonically recalibrated scores.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import average_precision_score, roc_auc_score

CATEGORICAL = ("pod", "far", "precision", "csi", "hss", "bias", "f1", "accuracy", "pofd")
CONTINUOUS = ("auc_roc", "ap", "brier", "bss")


def contingency(y_true: ArrayLike, y_pred: ArrayLike, weights: ArrayLike | None = None) -> tuple[float, float, float, float]:
    """Weighted 2x2 contingency counts.

    Parameters
    ----------
    y_true, y_pred : array-like of bool or {0, 1}
        Observed and predicted classes.
    weights : array-like, optional
        Row weights (e.g. bootstrap multiplicities).

    Returns
    -------
    tuple of float
        (hits, false alarms, misses, correct negatives).
    """
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(y_pred).astype(bool)
    w = np.ones(y.shape, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    return float(w[y & p].sum()), float(w[~y & p].sum()), float(w[y & ~p].sum()), float(w[~y & ~p].sum())


def _div(num: ArrayLike, den: ArrayLike) -> NDArray:
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def scores_from_counts(a: ArrayLike, b: ArrayLike, c: ArrayLike, d: ArrayLike) -> dict[str, NDArray]:
    """Categorical scores from contingency counts.

    Returns
    -------
    dict
        ``pod`` (recall), ``far`` (false alarm ratio), ``precision``, ``csi``,
        ``hss`` (Heidke skill score), ``bias`` (frequency bias), ``f1``,
        ``accuracy``, ``pofd`` (probability of false detection). Undefined
        ratios are NaN.
    """
    a, b, c, d = (np.asarray(x, dtype=float) for x in (a, b, c, d))
    hss_den = (a + c) * (c + d) + (a + b) * (b + d)
    return {
        "pod": _div(a, a + c),
        "far": _div(b, a + b),
        "precision": _div(a, a + b),
        "csi": _div(a, a + b + c),
        "hss": _div(2.0 * (a * d - b * c), hss_den),
        "bias": _div(a + b, a + c),
        "f1": _div(2.0 * a, 2.0 * a + b + c),
        "accuracy": _div(a + d, a + b + c + d),
        "pofd": _div(b, b + d),
    }


def categorical_scores(y_true: ArrayLike, score: ArrayLike, threshold: float, weights: ArrayLike | None = None) -> dict[str, float]:
    """Scores for the decision ``score >= threshold``, plus the contingency counts."""
    a, b, c, d = contingency(y_true, np.asarray(score) >= threshold, weights)
    out = {k: float(v) for k, v in scores_from_counts(a, b, c, d).items()}
    out.update({"hits": a, "false_alarms": b, "misses": c, "correct_negatives": d})
    return out


def continuous_scores(y_true: ArrayLike, score: ArrayLike, weights: ArrayLike | None = None,
                      base_rate: float | None = None) -> dict[str, float]:
    """Threshold-independent scores.

    Parameters
    ----------
    y_true : array-like
        Observed classes.
    score : array-like
        Model score (larger = more hail-like).
    weights : array-like, optional
        Row weights.
    base_rate : float, optional
        Climatological hail frequency (from the training years) used as the
        reference forecast of the Brier skill score.

    Returns
    -------
    dict
        ``auc_roc``, ``ap`` (average precision, area under the precision-recall
        curve), ``brier`` and ``bss`` (Brier skill score vs. ``base_rate``).
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(score, dtype=float)
    w = None if weights is None else np.asarray(weights, dtype=float)
    yy = y if w is None else y[w > 0]
    if len(np.unique(yy)) < 2:
        return dict.fromkeys(CONTINUOUS, np.nan)
    brier = float(np.average((p - y) ** 2, weights=w))
    bss = np.nan
    if base_rate is not None:
        ref = float(np.average((base_rate - y) ** 2, weights=w))
        bss = 1.0 - brier / ref if ref > 0 else np.nan
    return {
        "auc_roc": float(roc_auc_score(y, p, sample_weight=w)),
        "ap": float(average_precision_score(y, p, sample_weight=w)),
        "brier": brier,
        "bss": float(bss),
    }


def threshold_curve(y_true: ArrayLike, score: ArrayLike, grid: NDArray) -> dict[str, NDArray]:
    """Categorical scores for every threshold in ``grid`` (vectorised)."""
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(score, dtype=float)
    pred = p[None, :] >= grid[:, None]
    out = scores_from_counts((pred & y).sum(1), (pred & ~y).sum(1), (~pred & y).sum(1), (~pred & ~y).sum(1))
    out["threshold"] = grid
    return out


def reliability_table(y_true: ArrayLike, prob: ArrayLike, n_bins: int = 10) -> list[dict[str, float]]:
    """Observed frequency per equal-width probability bin (reliability diagram data)."""
    y = np.asarray(y_true).astype(float)
    p = np.asarray(prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for k in range(n_bins):
        m = idx == k
        rows.append({"bin_low": float(edges[k]), "bin_high": float(edges[k + 1]), "n": int(m.sum()),
                     "mean_forecast": float(p[m].mean()) if m.any() else None,
                     "observed_frequency": float(y[m].mean()) if m.any() else None})
    return rows
