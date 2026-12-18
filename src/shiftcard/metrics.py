"""Classification, calibration and selective-prediction metrics (NumPy only)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def confusion_matrix(y: np.ndarray, pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


def accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(y == pred))


def balanced_accuracy(y: np.ndarray, pred: np.ndarray, num_classes: int) -> float:
    """Mean recall over the classes present in ``y``."""
    cm = confusion_matrix(y, pred, num_classes)
    support = cm.sum(axis=1)
    present = support > 0
    recall = np.diag(cm)[present] / support[present]
    return float(recall.mean())


def macro_f1(y: np.ndarray, pred: np.ndarray, num_classes: int) -> float:
    """Unweighted mean F1 over classes that appear in ``y`` or ``pred``."""
    cm = confusion_matrix(y, pred, num_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    used = (cm.sum(axis=0) + cm.sum(axis=1)) > 0
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1[used].mean())


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE with equal-width confidence bins."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Error rate among the most confident k predictions, for every k."""
    order = np.argsort(-conf, kind="stable")
    errors = np.cumsum(~correct[order])
    k = np.arange(1, len(conf) + 1)
    return k / len(conf), errors / k


def aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    _, risks = risk_coverage(conf, correct)
    return float(risks.mean())


def threshold_for_risk(conf: np.ndarray, correct: np.ndarray, target_risk: float) -> Optional[float]:
    """Lowest confidence threshold whose accepted predictions have error <= ``target_risk``.

    Returns None when no threshold reaches the target.
    """
    order = np.argsort(-conf, kind="stable")
    sorted_conf = conf[order]
    risks = np.cumsum(~correct[order]) / np.arange(1, len(conf) + 1)
    # Only cut between distinct confidence values, so ties are accepted together.
    last_of_value = np.r_[sorted_conf[1:] != sorted_conf[:-1], True]
    ok = np.where((risks <= target_risk) & last_of_value)[0]
    if ok.size == 0:
        return None
    return float(sorted_conf[ok[-1]])


def selective(conf: np.ndarray, correct: np.ndarray, threshold: Optional[float]) -> Tuple[float, float]:
    """Coverage and error rate when predictions below ``threshold`` are refused."""
    if threshold is None:
        return 0.0, float("nan")
    accepted = conf >= threshold
    if not accepted.any():
        return 0.0, float("nan")
    return float(accepted.mean()), float(1.0 - correct[accepted].mean())
