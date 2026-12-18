"""A self-contained demo: a model that quietly learned a colour shortcut.

We make synthetic "tissue" images. Lesions are reddish blobs. A small
logistic-regression model is trained on colour features, scores very well on
clean test data, and then fails under a white-balance change: the same story
as many real medical imaging models. Needs only NumPy and Pillow.
"""

from __future__ import annotations

import argparse
from typing import Tuple

import numpy as np

from .core import stress_test


def make_images(n: int, size: int = 64, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    images = np.empty((n, size, size, 3), dtype=np.float32)
    labels = rng.integers(0, 2, n)
    for i in range(n):
        base = np.array([0.86, 0.62, 0.70]) + rng.normal(0, 0.03, 3)  # pink tissue
        img = np.ones((size, size, 3)) * base
        for _ in range(6):  # glands / texture
            cy, cx, r = rng.uniform(0, size, 2).tolist() + [rng.uniform(3, 7)]
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 < r**2
            img[mask] *= np.array([0.92, 0.88, 0.95])
        if labels[i] == 1:  # lesion: a redder, slightly darker blob
            cy, cx = rng.uniform(16, size - 16, 2)
            r = rng.uniform(7, 13)
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 < r**2
            img[mask] = img[mask] * np.array([1.0, 0.72, 0.80])
        img += rng.normal(0, 0.02, img.shape)
        images[i] = np.clip(img, 0, 1)
    return images, labels


def colour_features(batch: np.ndarray) -> np.ndarray:
    n, h, w, _ = batch.shape
    pooled = batch[:, : h // 4 * 4, : w // 4 * 4].reshape(n, h // 4, 4, w // 4, 4, 3).mean(axis=(2, 4))
    r, g, b = pooled[..., 0], pooled[..., 1], pooled[..., 2]
    redness = r - g
    return np.stack(
        [
            (redness > 0.30).mean(axis=(1, 2)),
            (redness > 0.36).mean(axis=(1, 2)),
            r.mean(axis=(1, 2)),
            g.mean(axis=(1, 2)),
            b.mean(axis=(1, 2)),
        ],
        axis=1,
    )


class ColourShortcutModel:
    """Logistic regression on fixed-threshold colour features."""

    def fit(self, images: np.ndarray, labels: np.ndarray, steps: int = 3000, lr: float = 0.5):
        f = colour_features(images)
        self.mu, self.sd = f.mean(0), f.std(0) + 1e-8
        z = (f - self.mu) / self.sd
        self.w, self.b = np.zeros(z.shape[1]), 0.0
        for _ in range(steps):
            p = 1 / (1 + np.exp(-(z @ self.w + self.b)))
            g = p - labels
            self.w -= lr * (z.T @ g / len(z) + 1e-3 * self.w)
            self.b -= lr * g.mean()
        return self

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        z = (colour_features(batch) - self.mu) / self.sd
        p = 1 / (1 + np.exp(-(z @ self.w + self.b)))
        return np.stack([1 - p, p], axis=1)


def run(out: str = "shiftcard_demo.html", n_train: int = 600, n_test: int = 400, verbose: bool = True):
    train_x, train_y = make_images(n_train, seed=1)
    test_x, test_y = make_images(n_test, seed=2)
    model = ColourShortcutModel().fit(train_x, train_y)
    report = stress_test(
        model.predict_proba,
        test_x,
        test_y,
        class_names=["normal", "lesion"],
        model_name="Demo: colour-feature lesion classifier",
        target_risk=0.02,
        verbose=verbose,
    )
    report.save_html(out)
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run the shiftcard demo and write an HTML report card.")
    parser.add_argument("--out", default="shiftcard_demo.html", help="where to write the report")
    args = parser.parse_args(argv)
    report = run(args.out)
    print(report.summary())
    print(f"\nreport card written to {args.out}")


if __name__ == "__main__":
    main()
