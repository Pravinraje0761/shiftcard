import numpy as np
import pytest

from shiftcard import metrics as M


def test_perfect_predictions():
    y = np.array([0, 1, 2, 1])
    assert M.accuracy(y, y) == 1.0
    assert M.macro_f1(y, y, 3) == 1.0
    assert M.balanced_accuracy(y, y, 3) == 1.0


def test_macro_f1_known_value():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    # class 0: P=1, R=0.5 -> F1=2/3 ; class 1: P=2/3, R=1 -> F1=0.8
    assert M.macro_f1(y, pred, 2) == pytest.approx((2 / 3 + 0.8) / 2)


def test_balanced_accuracy_ignores_imbalance():
    y = np.array([0] * 9 + [1])
    pred = np.zeros(10, dtype=int)
    assert M.accuracy(y, pred) == 0.9
    assert M.balanced_accuracy(y, pred, 2) == 0.5


def test_ece_perfectly_calibrated():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert M.expected_calibration_error(probs, np.array([0, 1])) == 0.0


def test_ece_overconfident():
    probs = np.array([[0.9, 0.1]] * 10)
    y = np.array([0] * 5 + [1] * 5)
    assert M.expected_calibration_error(probs, y) == pytest.approx(0.4)


def test_threshold_for_risk_and_selective():
    conf = np.array([0.99, 0.95, 0.9, 0.8, 0.6, 0.55])
    correct = np.array([True, True, True, False, True, False])
    t = M.threshold_for_risk(conf, correct, 0.0)
    assert t == 0.9
    coverage, err = M.selective(conf, correct, t)
    assert coverage == 0.5 and err == 0.0


def test_threshold_unreachable():
    conf = np.array([0.9, 0.8])
    correct = np.array([False, False])
    assert M.threshold_for_risk(conf, correct, 0.1) is None
    coverage, err = M.selective(conf, correct, None)
    assert coverage == 0.0 and np.isnan(err)


def test_aurc_perfect_ranking_is_lower():
    correct = np.array([True, True, False, False])
    good = M.aurc(np.array([0.9, 0.8, 0.2, 0.1]), correct)
    bad = M.aurc(np.array([0.1, 0.2, 0.8, 0.9]), correct)
    assert good < bad
