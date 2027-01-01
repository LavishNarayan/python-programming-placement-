"""Pytest verification suite for Module 03, Topic 01 (`checkpoint.py`)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoint import make_drift_detector


@pytest.mark.parametrize("bad_window", [0, -1, -100, 2.5, "3", None, True])
def test_invalid_window_size_raises_value_error(bad_window: object) -> None:
    with pytest.raises(ValueError):
        make_drift_detector(window_size=bad_window)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_mult", [0, 0.0, -1.5, float("nan"), float("inf"), float("-inf")])
def test_invalid_threshold_multiplier_raises_value_error(bad_mult: float) -> None:
    with pytest.raises(ValueError):
        make_drift_detector(window_size=3, threshold_multiplier=bad_mult)


def test_warmup_never_flags_until_window_is_full() -> None:
    detect = make_drift_detector(window_size=3, threshold_multiplier=2.0)

    # Huge spike on the very first call must not be flagged (no baseline yet).
    flag, mean = detect(1000.0)
    assert flag is False and mean == pytest.approx(1000.0)

    flag, mean = detect(1.0)
    assert flag is False and mean == pytest.approx(500.5)

    flag, mean = detect(1_000_000.0)  # third observation: still warmup (window not full before)
    assert flag is False
    assert mean == pytest.approx((1000.0 + 1.0 + 1_000_000.0) / 3)


def test_anomaly_uses_prior_rolling_mean() -> None:
    detect = make_drift_detector(window_size=3, threshold_multiplier=2.0)
    for v in (10.0, 10.0, 10.0):
        assert detect(v)[0] is False

    # prior mean = 10 -> threshold 20. 25 > 20 is an anomaly even though including 25
    # would lift the mean to 15 (threshold 30), which would wrongly hide it.
    flag, mean = detect(25.0)
    assert flag is True
    assert mean == pytest.approx((10.0 + 10.0 + 25.0) / 3)

    # Exactly at the threshold is not an anomaly (strictly greater required).
    detect2 = make_drift_detector(window_size=2, threshold_multiplier=2.0)
    detect2(5.0)
    detect2(5.0)
    assert detect2(10.0)[0] is False

    # Anomalous value is evaluated against prior mean of the *current* window.
    flag, _ = detect(1.0)  # prior window [10, 10, 25] mean 15 -> threshold 30
    assert flag is False


def test_rolling_sum_accuracy_across_many_evictions() -> None:
    window = 5
    detect = make_drift_detector(window_size=window, threshold_multiplier=1e9)
    values = [float((i * 37) % 101) + 0.25 for i in range(2_000)]

    for i, v in enumerate(values):
        flag, mean = detect(v)
        assert flag is False
        expected = sum(values[max(0, i - window + 1) : i + 1]) / min(i + 1, window)
        assert mean == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_window_size_one_behaves_like_previous_value_comparison() -> None:
    detect = make_drift_detector(window_size=1, threshold_multiplier=3.0)
    assert detect(4.0) == (False, pytest.approx(4.0))
    assert detect(12.0)[0] is False  # 12 > 3 * 4 is False (12 == 12)
    assert detect(37.0)[0] is True  # 37 > 3 * 12
    assert detect(1.0) == (False, pytest.approx(1.0))


def test_detector_instances_are_strictly_isolated() -> None:
    a = make_drift_detector(window_size=2, threshold_multiplier=2.0)
    b = make_drift_detector(window_size=2, threshold_multiplier=2.0)

    a(100.0)
    a(100.0)
    b(1.0)
    b(1.0)

    # a's baseline is 100: 150 is normal; b's baseline is 1: 150 is anomalous.
    assert a(150.0)[0] is False
    assert b(150.0)[0] is True

    # Feeding one detector never moves the other's mean.
    _, mean_b_before = b(1.0)
    for _ in range(50):
        a(1e6)
    _, mean_b_after = b(1.0)
    assert mean_b_after == pytest.approx(1.0)
    assert mean_b_before == pytest.approx((150.0 + 1.0) / 2)
