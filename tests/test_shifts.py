import numpy as np
import pytest

from shiftcard import SHIFTS, get_shifts


@pytest.fixture
def rgb():
    rng = np.random.default_rng(0)
    return rng.uniform(0.2, 0.8, (48, 40, 3)).astype(np.float32)


@pytest.mark.parametrize("name", sorted(SHIFTS))
@pytest.mark.parametrize("severity", [1, 3, 5])
def test_shift_keeps_shape_dtype_range(rgb, name, severity):
    out = SHIFTS[name](rgb, severity, np.random.default_rng(1))
    assert out.shape == rgb.shape
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


@pytest.mark.parametrize("name", sorted(SHIFTS))
def test_higher_severity_changes_more(rgb, name):
    mild = SHIFTS[name](rgb, 1, np.random.default_rng(1))
    severe = SHIFTS[name](rgb, 5, np.random.default_rng(1))
    assert np.abs(severe - rgb).mean() > np.abs(mild - rgb).mean()


@pytest.mark.parametrize("name", sorted(SHIFTS))
def test_shift_is_deterministic(rgb, name):
    a = SHIFTS[name](rgb, 3, np.random.default_rng(7))
    b = SHIFTS[name](rgb, 3, np.random.default_rng(7))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name", [n for n, s in SHIFTS.items() if not s.needs_color])
def test_grayscale_shifts(name):
    gray = np.random.default_rng(0).uniform(0.2, 0.8, (32, 32, 1)).astype(np.float32)
    assert SHIFTS[name](gray, 4).shape == gray.shape


def test_bad_severity(rgb):
    with pytest.raises(ValueError):
        SHIFTS["jpeg"](rgb, 6)


def test_get_shifts_unknown():
    with pytest.raises(KeyError):
        get_shifts(["not_a_shift"])
