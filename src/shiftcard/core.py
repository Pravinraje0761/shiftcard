"""The main entry point: run a model through every shift and score it."""

from __future__ import annotations

import sys
from typing import Callable, Dict, Iterable, Optional, Sequence

import numpy as np

from . import metrics as M
from .report import Report
from .shifts import Shift, get_shifts

Predict = Callable[[np.ndarray], np.ndarray]


def as_float_images(images) -> np.ndarray:
    """Convert images to a float32 array of shape (N, H, W, C) with values in [0, 1].

    Accepts a list or array of (H, W), (H, W, C) or (N, H, W[, C]) images, as
    uint8 (0-255) or float (0-1).
    """
    if isinstance(images, (list, tuple)):
        images = np.stack([np.asarray(im) for im in images])
    x = np.asarray(images)
    if x.ndim == 3:
        x = x[..., None]
    if x.ndim != 4:
        raise ValueError(f"expected images shaped (N, H, W) or (N, H, W, C), got {x.shape}")
    if x.shape[-1] not in (1, 3):
        hint = ""
        if x.shape[1] in (1, 3):
            hint = " These look channels-first; use images.transpose(0, 2, 3, 1)."
        raise ValueError(
            f"expected 1 or 3 channels in the last axis, got {x.shape[-1]}; "
            f"pass channels-last images (N, H, W, C).{hint}"
        )
    if x.dtype == np.uint8:
        return x.astype(np.float32) / 255.0
    x = x.astype(np.float32)
    if x.min() < -1e-6 or x.max() > 1.0 + 1e-6:
        raise ValueError(
            f"float images must be in [0, 1], got range [{x.min():.3g}, {x.max():.3g}]; "
            "pass uint8 images or divide by 255, and normalise inside your predict function"
        )
    return np.clip(x, 0.0, 1.0)


def _to_probs(out) -> np.ndarray:
    p = np.asarray(out, dtype=np.float64)
    if p.ndim == 1:  # probability of the positive class
        p = np.stack([1.0 - p, p], axis=1)
    if p.ndim != 2:
        raise ValueError(f"predict must return (N, num_classes) scores, got shape {p.shape}")
    rows_are_probs = (p >= 0).all() and np.allclose(p.sum(axis=1), 1.0, atol=1e-3)
    if not rows_are_probs:  # treat as logits
        p = p - p.max(axis=1, keepdims=True)
        p = np.exp(p)
        p /= p.sum(axis=1, keepdims=True)
    return p


def _predict_all(predict: Predict, x: np.ndarray, batch_size: int) -> np.ndarray:
    parts = [_to_probs(predict(x[i : i + batch_size])) for i in range(0, len(x), batch_size)]
    return np.concatenate(parts, axis=0)


def _score(probs: np.ndarray, y: np.ndarray, k: int, threshold: Optional[float]) -> Dict[str, float]:
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = pred == y
    coverage, sel_err = M.selective(conf, correct, threshold)
    return {
        "accuracy": M.accuracy(y, pred),
        "balanced_accuracy": M.balanced_accuracy(y, pred, k),
        "macro_f1": M.macro_f1(y, pred, k),
        "ece": M.expected_calibration_error(probs, y),
        "aurc": M.aurc(conf, correct),
        "coverage": coverage,
        "selective_error": sel_err,
    }


def _thumbnail(img: np.ndarray, size: int = 112) -> np.ndarray:
    from PIL import Image

    arr = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    pil = Image.fromarray(arr[:, :, 0] if arr.shape[2] == 1 else arr)
    pil.thumbnail((size, size))
    return np.asarray(pil)


def stress_test(
    predict: Predict,
    images,
    labels,
    *,
    shifts: Optional[Iterable] = None,
    severities: Sequence[int] = (1, 2, 3, 4, 5),
    batch_size: int = 64,
    target_risk: float = 0.05,
    seed: int = 0,
    class_names: Optional[Sequence[str]] = None,
    model_name: str = "model",
    verbose: bool = False,
) -> Report:
    """Score ``predict`` on clean images and on every shift at every severity.

    Parameters
    ----------
    predict:
        Function that takes a float32 batch shaped (B, H, W, C) with values in
        [0, 1] and returns (B, num_classes) probabilities or logits. Do any
        resizing or normalisation your model needs inside this function.
    images, labels:
        The test set. Integer labels from 0 to num_classes - 1.
    shifts:
        Shift names (see ``shiftcard.SHIFTS``) or ``Shift`` objects. Default: all.
    target_risk:
        Error rate you would accept on clean data. shiftcard finds the
        confidence threshold that achieves it, then reports how coverage and
        error change at that same threshold under each shift.
    """
    x = as_float_images(images)
    y = np.asarray(labels).astype(np.int64).ravel()
    if len(x) != len(y):
        raise ValueError(f"got {len(x)} images but {len(y)} labels")
    if len(y) == 0:
        raise ValueError("the test set is empty")
    if y.min() < 0:
        raise ValueError("labels must be integers from 0 to num_classes - 1")
    severities = [int(s) for s in severities]
    if not severities:
        raise ValueError("severities must contain at least one value from 1 to 5")
    bad = [s for s in severities if s not in (1, 2, 3, 4, 5)]
    if bad:
        raise ValueError(f"severities must be from 1 to 5, got {bad}")
    shift_list = get_shifts(shifts)

    clean_probs = _predict_all(predict, x, batch_size)
    k = clean_probs.shape[1]
    if y.max() >= k:
        raise ValueError(
            f"labels go up to {int(y.max())} but predict returns {k} class scores; "
            "labels must be integers from 0 to num_classes - 1"
        )
    clean_conf = clean_probs.max(axis=1)
    clean_correct = clean_probs.argmax(axis=1) == y
    threshold = M.threshold_for_risk(clean_conf, clean_correct, target_risk)
    clean = _score(clean_probs, y, k, threshold)

    results, skipped, examples = [], [], {}
    example_index = 0
    mid = sorted(severities)[len(severities) // 2]
    for shift_id, shift in enumerate(shift_list):
        if not isinstance(shift, Shift):
            raise TypeError(f"expected a Shift, got {type(shift).__name__}")
        if shift.needs_color and x.shape[-1] != 3:
            skipped.append(shift.name)
            continue
        for severity in severities:
            rng = np.random.default_rng([seed, shift_id, severity])
            shifted = np.stack([shift(img, severity, rng) for img in x])
            probs = _predict_all(predict, shifted, batch_size)
            results.append({"shift": shift.name, "severity": int(severity), **_score(probs, y, k, threshold)})
            if severity == mid:
                examples[shift.name] = _thumbnail(shifted[example_index])
        if verbose:
            worst = min(r["macro_f1"] for r in results if r["shift"] == shift.name)
            print(f"  {shift.name:<16} worst macro-F1 {worst:.3f}", file=sys.stderr)

    return Report(
        model_name=model_name,
        n_images=len(y),
        num_classes=k,
        class_names=list(class_names) if class_names is not None else None,
        clean=clean,
        results=results,
        skipped=skipped,
        target_risk=target_risk,
        threshold=threshold,
        severities=severities,
        descriptions={s.name: s.description for s in shift_list},
        clean_example=_thumbnail(x[example_index]),
        examples=examples,
        example_severity=int(mid),
    )
