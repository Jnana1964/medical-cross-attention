"""Scores, calibration, uncertainty and patient-level confidence intervals."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score,
)

from .data import CANCER_IDX, CLASSES, MEL_IDX


def softmax(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = z / temperature
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def entropy(p: np.ndarray) -> np.ndarray:
    """Predictive entropy scaled to 0 (certain) .. 1 (no idea)."""
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1) / np.log(p.shape[-1])


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017), fitted on validation patients."""
    def nll(log_t):
        p = softmax(logits, np.exp(log_t))
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-2.5, 2.5), method="bounded").x))


def calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, hit = p.max(1), p.argmax(1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(
        (which == b).mean() * abs(conf[which == b].mean() - hit[which == b].mean())
        for b in np.unique(which)
    ))


def risk_coverage(uncertainty: np.ndarray, wrong: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Error rate among the most certain share of cases, for every share, and its average."""
    order = np.argsort(uncertainty, kind="stable")
    n = np.arange(1, len(order) + 1)
    risk = np.cumsum(wrong[order]) / n
    return n / len(order), risk, float(risk.mean())


def scores(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred, present = p.argmax(1), np.unique(y)
    one_vs_rest = [(y == c, p[:, c]) for c in present]
    cancer, called = np.isin(y, CANCER_IDX), np.isin(pred, CANCER_IDX)
    return {
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, labels=present, average="macro", zero_division=0),
        "auroc": float(np.mean([roc_auc_score(t, s) for t, s in one_vs_rest])),
        "pr_auc": float(np.mean([average_precision_score(t, s) for t, s in one_vs_rest])),
        "melanoma_sensitivity": recall_score(y == MEL_IDX, pred == MEL_IDX, zero_division=0),
        "melanoma_specificity": float((pred[y != MEL_IDX] != MEL_IDX).mean()),
        "cancer_sensitivity": float(called[cancer].mean()),
        "cancer_specificity": float((~called[~cancer]).mean()),
        "calibration_error": calibration_error(p, y),
    }


def per_class_recall(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = p.argmax(1)
    return {c: float((pred[y == i] == i).mean()) for i, c in enumerate(CLASSES) if (y == i).any()}


def _balanced_accuracy(pred, y, k):
    n = np.bincount(y, minlength=k)
    hit = np.bincount(y[pred == y], minlength=k)
    return (hit[n > 0] / n[n > 0]).mean()


def bootstrap_difference(pa, pb, y, patients, n: int = 2000, seed: int = 0) -> dict[str, float]:
    """Balanced accuracy of A minus B, resampling whole patients (95% interval)."""
    rng = np.random.default_rng(seed)
    a, b, k = pa.argmax(1), pb.argmax(1), pa.shape[1]
    _, code = np.unique(patients, return_inverse=True)
    rows = [np.flatnonzero(code == g) for g in range(code.max() + 1)]
    diffs = []
    for _ in range(n):
        i = np.concatenate([rows[g] for g in rng.integers(0, len(rows), len(rows))])
        diffs.append(_balanced_accuracy(a[i], y[i], k) - _balanced_accuracy(b[i], y[i], k))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "difference": float(_balanced_accuracy(a, y, k) - _balanced_accuracy(b, y, k)),
        "low": float(low), "high": float(high),
    }
