"""Realistic image shifts for stress-testing medical image models.

Each shift takes one float32 image in [0, 1] with shape (H, W, C) and returns an
image with the same shape, dtype and range. Severity runs from 1 (mild) to 5
(severe). The shifts mimic what changes between hospitals, devices and
pipelines: sensor noise, focus, exposure, tone curves, white balance,
colour normalisation, compression, resolution and field of view.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageFilter

ShiftFn = Callable[[np.ndarray, int, np.random.Generator], np.ndarray]
_BILINEAR = Image.Resampling.BILINEAR


@dataclass(frozen=True)
class Shift:
    """A named, severity-controlled image transformation."""

    name: str
    description: str
    fn: ShiftFn
    needs_color: bool = False

    def __call__(
        self,
        image: np.ndarray,
        severity: int,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        if severity not in (1, 2, 3, 4, 5):
            raise ValueError(f"severity must be an integer from 1 to 5, got {severity!r}")
        if image.ndim != 3:
            raise ValueError(f"expected an (H, W, C) image, got shape {image.shape}")
        if rng is None:
            rng = np.random.default_rng(0)
        out = self.fn(image.astype(np.float32, copy=False), severity, rng)
        return np.clip(out, 0.0, 1.0).astype(np.float32)


def _level(values: Sequence, severity: int):
    return values[severity - 1]


def _to_pil(img: np.ndarray) -> Image.Image:
    arr = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if arr.shape[2] == 1:
        return Image.fromarray(arr[:, :, 0])
    return Image.fromarray(arr)


def _from_pil(pil: Image.Image) -> np.ndarray:
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return arr


def _gaussian_noise(img, s, rng):
    sigma = _level([0.02, 0.04, 0.06, 0.09, 0.12], s)
    return img + rng.normal(0.0, sigma, img.shape).astype(np.float32)


def _gaussian_blur(img, s, rng):
    radius = _level([0.5, 1.0, 1.5, 2.5, 3.5], s) * min(img.shape[:2]) / 224.0
    return _from_pil(_to_pil(img).filter(ImageFilter.GaussianBlur(radius)))


def _underexposure(img, s, rng):
    return img * _level([0.85, 0.7, 0.55, 0.45, 0.35], s)


def _low_contrast(img, s, rng):
    factor = _level([0.8, 0.65, 0.5, 0.4, 0.3], s)
    mean = img.mean(axis=(0, 1), keepdims=True)
    return mean + (img - mean) * factor


def _gamma(img, s, rng):
    return np.power(np.clip(img, 0.0, 1.0), _level([1.2, 1.4, 1.7, 2.0, 2.5], s))


def _color_cast(img, s, rng):
    a = _level([0.05, 0.1, 0.15, 0.2, 0.3], s)
    return img * np.array([1.0 + a, 1.0, 1.0 - a], dtype=np.float32)


def _gray_world(img, s, rng):
    weight = _level([0.2, 0.4, 0.6, 0.8, 1.0], s)
    means = img.mean(axis=(0, 1), keepdims=True)
    gain = means.mean() / np.maximum(means, 1e-6)
    return (1.0 - weight) * img + weight * img * gain


def _jpeg(img, s, rng):
    quality = _level([80, 60, 40, 25, 10], s)
    buf = io.BytesIO()
    _to_pil(img).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as decoded:
        decoded.load()
        return _from_pil(decoded)


def _low_resolution(img, s, rng):
    factor = _level([0.8, 0.6, 0.45, 0.3, 0.2], s)
    h, w = img.shape[:2]
    small = _to_pil(img).resize((max(1, round(w * factor)), max(1, round(h * factor))), _BILINEAR)
    return _from_pil(small.resize((w, h), _BILINEAR))


def _zoom_crop(img, s, rng):
    factor = _level([0.9, 0.8, 0.7, 0.6, 0.5], s)
    h, w = img.shape[:2]
    ch, cw = max(1, round(h * factor)), max(1, round(w * factor))
    top, left = (h - ch) // 2, (w - cw) // 2
    crop = img[top : top + ch, left : left + cw]
    return _from_pil(_to_pil(crop).resize((w, h), _BILINEAR))


_ALL: List[Shift] = [
    Shift("gaussian_noise", "Sensor noise: low dose, small sensors, poor light", _gaussian_noise),
    Shift("gaussian_blur", "Defocus, motion or a softer lens", _gaussian_blur),
    Shift("underexposure", "Darker acquisition", _underexposure),
    Shift("low_contrast", "Washed-out images", _low_contrast),
    Shift("gamma", "A different scanner or display tone curve", _gamma),
    Shift("color_cast", "A camera with a different white balance", _color_cast, needs_color=True),
    Shift("gray_world", "Gray-world colour normalisation, a common preprocessing step", _gray_world, needs_color=True),
    Shift("jpeg", "Compression in PACS exports, telehealth or messaging apps", _jpeg),
    Shift("low_resolution", "A lower-resolution device or a downsampled export", _low_resolution),
    Shift("zoom_crop", "A different field of view", _zoom_crop),
]

SHIFTS: Dict[str, Shift] = {shift.name: shift for shift in _ALL}


def get_shifts(names: Optional[Iterable[str]] = None) -> List[Shift]:
    """Return shifts by name, or every built-in shift when ``names`` is None."""
    if names is None:
        return list(_ALL)
    out = []
    for name in names:
        if isinstance(name, Shift):
            out.append(name)
            continue
        if name not in SHIFTS:
            raise KeyError(f"unknown shift {name!r}; choose from {sorted(SHIFTS)}")
        out.append(SHIFTS[name])
    return out
