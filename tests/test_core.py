import json

import numpy as np
import pytest

from shiftcard import as_float_images, stress_test
from shiftcard.demo import ColourShortcutModel, make_images


def test_as_float_images_converts_uint8_and_adds_channel():
    x = as_float_images(np.full((2, 8, 8), 255, dtype=np.uint8))
    assert x.shape == (2, 8, 8, 1) and x.dtype == np.float32 and x.max() == 1.0


def test_as_float_images_rejects_unscaled_floats():
    with pytest.raises(ValueError):
        as_float_images(np.full((1, 4, 4, 3), 200.0))


def test_logits_are_softmaxed():
    x = np.zeros((4, 8, 8, 3), dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    report = stress_test(lambda b: np.tile([[5.0, -5.0]], (len(b), 1)), x, y, shifts=["jpeg"], severities=[1])
    assert report.clean["accuracy"] == 0.5


def test_constant_model_scores_and_report():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (20, 16, 16, 3)).astype(np.float32)
    y = rng.integers(0, 2, 20)
    report = stress_test(lambda b: np.tile([0.3, 0.7], (len(b), 1)), x, y, severities=[1, 5])
    assert len(report.results) == 10 * 2
    assert report.shift_names[0] == "gaussian_noise"
    assert set(report.drop()) == set(report.shift_names)


def test_grayscale_skips_colour_shifts(tmp_path):
    x = np.random.default_rng(0).uniform(0, 1, (6, 16, 16)).astype(np.float32)
    y = np.array([0, 1] * 3)
    report = stress_test(lambda b: np.tile([0.5, 0.5], (len(b), 1)), x, y, severities=[2])
    assert set(report.skipped) == {"color_cast", "gray_world"}
    assert "color_cast" not in report.shift_names
    html = open(report.save_html(str(tmp_path / "r.html")), encoding="utf-8").read()
    assert "Skipped because the images are grayscale" in html


def test_label_count_mismatch():
    with pytest.raises(ValueError):
        stress_test(lambda b: np.ones((len(b), 2)) / 2, np.zeros((3, 4, 4, 3)), [0, 1])


def test_demo_model_is_fragile_to_colour(tmp_path):
    train_x, train_y = make_images(300, seed=1)
    test_x, test_y = make_images(200, seed=2)
    model = ColourShortcutModel().fit(train_x, train_y)
    report = stress_test(model.predict_proba, test_x, test_y, shifts=["color_cast", "jpeg"], severities=[1, 5])
    assert report.clean["macro_f1"] > 0.9
    assert report.value("color_cast", 5) < report.clean["macro_f1"] - 0.2

    out = tmp_path / "card.html"
    report.save_html(str(out))
    text = out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in text and "color_cast" in text and "data:image/png;base64" in text

    data = json.loads(report.to_json())
    assert data["n_images"] == 200 and len(data["results"]) == 4
    assert "color_cast" in report.summary()
