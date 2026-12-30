"""Comprehensive pytest suite for LeetCode 42: Trapping Rain Water."""

from __future__ import annotations

from pathlib import Path
import random
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trapping_rain_water import trap_rain_water, trap_rain_water_brute_force


@pytest.mark.parametrize(
    ("height", "expected"),
    [
        ([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1], 6),
        ([4, 2, 0, 3, 2, 5], 9),
        ([3, 0, 2, 0, 4], 7),
        ([2, 0, 2], 2),
        ([5, 2, 1, 2, 1, 5], 14),
        ([0, 7, 1, 4, 6], 7),
        ((4, 1, 3, 1, 5), 7),
    ],
)
def test_normal_elevation_maps(height: list[int] | tuple[int, ...], expected: int) -> None:
    snapshot = list(height)
    assert trap_rain_water(height) == expected
    assert trap_rain_water_brute_force(height) == expected
    if isinstance(height, list):
        assert height == snapshot


def test_empty_input() -> None:
    assert trap_rain_water([]) == 0
    assert trap_rain_water(()) == 0
    assert trap_rain_water_brute_force([]) == 0


@pytest.mark.parametrize("single", [[0], [1], [42], (10_000,)])
def test_single_element_input(single: list[int] | tuple[int, ...]) -> None:
    assert trap_rain_water(single) == 0
    assert trap_rain_water_brute_force(single) == 0


@pytest.mark.parametrize(
    "heights",
    [
        [5, 10],
        [10, 5],
        [0, 0, 0, 0],
        [4, 4, 4, 4],
        [1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1],
        [1, 3, 6, 4, 2],
    ],
)
def test_boundary_and_zero_trap_profiles(heights: list[int]) -> None:
    assert trap_rain_water(heights) == 0
    assert trap_rain_water_brute_force(heights) == 0


def test_optimal_matches_brute_force_on_random_profiles() -> None:
    rng = random.Random(42)
    for length in range(0, 60):
        profile = [rng.randint(0, 25) for _ in range(length)]
        assert trap_rain_water(profile) == trap_rain_water_brute_force(profile)


def test_large_input_accuracy_and_linear_performance() -> None:
    # Wide reservoir: 100,000 bars -> 99,998 interior zeros bounded by 10,000 walls
    reservoir = [10_000] + [0] * 99_998 + [10_000]
    t0 = time.perf_counter()
    reservoir_water = trap_rain_water(reservoir)
    elapsed_reservoir = time.perf_counter() - t0

    assert reservoir_water == 99_998 * 10_000
    assert elapsed_reservoir < 1.0

    # Sawtooth profile: 100,001 bars alternating [1000, 0, 1000, ..., 1000]
    sawtooth = [1_000, 0] * 50_000 + [1_000]
    t1 = time.perf_counter()
    sawtooth_water = trap_rain_water(sawtooth)
    elapsed_sawtooth = time.perf_counter() - t1

    assert sawtooth_water == 50_000 * 1_000
    assert elapsed_sawtooth < 1.0


def test_input_validation_errors() -> None:
    for invalid_seq in ("101", b"101", bytearray(b"101"), 123, None):
        with pytest.raises(TypeError):
            trap_rain_water(invalid_seq)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            trap_rain_water_brute_force(invalid_seq)  # type: ignore[arg-type]

    for invalid_item in ([1, True, 2], [False], [1, 2.5, 3], [1, "2", 3]):
        with pytest.raises(TypeError):
            trap_rain_water(invalid_item)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            trap_rain_water_brute_force(invalid_item)  # type: ignore[arg-type]

    for negative_heights in ([-1], [3, -2, 4], [0, 1, -5]):
        with pytest.raises(ValueError):
            trap_rain_water(negative_heights)
        with pytest.raises(ValueError):
            trap_rain_water_brute_force(negative_heights)
