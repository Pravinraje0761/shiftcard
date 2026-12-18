"""Helpers that turn common model types into a shiftcard ``predict`` function."""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple

import numpy as np


def torch_predictor(
    model,
    *,
    device=None,
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
    size: Optional[Tuple[int, int]] = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a PyTorch classifier that takes (B, C, H, W) tensors and returns logits.

    ``mean``/``std`` apply the usual channel normalisation (for ImageNet weights use
    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)). ``size`` resizes the
    batch to (H, W) before the forward pass.
    """
    import torch
    import torch.nn.functional as F

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    model.eval()
    m = torch.tensor(mean, dtype=torch.float32, device=device).view(1, -1, 1, 1) if mean is not None else None
    s = torch.tensor(std, dtype=torch.float32, device=device).view(1, -1, 1, 1) if std is not None else None

    def predict(batch: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 3, 1, 2))).to(device=device, dtype=torch.float32)
        if size is not None:
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        if m is not None:
            x = x - m
        if s is not None:
            x = x / s
        with torch.no_grad():
            out = model(x)
        return torch.softmax(out.float(), dim=1).cpu().numpy()

    return predict


def sklearn_predictor(estimator, featurize: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a scikit-learn classifier with ``predict_proba`` and a feature function."""

    def predict(batch: np.ndarray) -> np.ndarray:
        return estimator.predict_proba(featurize(batch))

    return predict
