import numpy as np
import pytest

torch = pytest.importorskip("torch")

from shiftcard import stress_test  # noqa: E402
from shiftcard.adapters import torch_predictor  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.fc = torch.nn.Linear(channels, 2)

    def forward(self, x):
        return self.fc(self.pool(x).flatten(1))


def test_torch_predictor_shapes_and_probabilities():
    predict = torch_predictor(Tiny(), mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25), size=(16, 16))
    out = predict(np.random.default_rng(0).uniform(0, 1, (5, 24, 20, 3)).astype(np.float32))
    assert out.shape == (5, 2)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)


def test_torch_predictor_grayscale_and_stress_test():
    predict = torch_predictor(Tiny(channels=1))
    x = np.random.default_rng(0).uniform(0, 1, (6, 12, 12)).astype(np.float32)
    report = stress_test(predict, x, [0, 1] * 3, shifts=["jpeg", "gaussian_noise"], severities=[1, 5])
    assert len(report.results) == 4


def test_parameterless_model_defaults_to_cpu():
    predict = torch_predictor(torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()))
    assert predict(np.zeros((2, 8, 8, 3), dtype=np.float32)).shape == (2, 3)
