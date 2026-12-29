"""Pytest verification suite for Module 01, Topic 03 (`checkpoint.py`)."""

from __future__ import annotations

from collections.abc import Iterator
import itertools
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoint import stream_valid_latencies


def test_exact_output_types_and_whitespace_normalization() -> None:
    raw_lines = [
        "req-001:12.5\n",
        "  req-002 :  0.75 \r\n",
        "\treq-003\t:\t40\n",
    ]

    result = list(stream_valid_latencies(raw_lines, max_latency=50.0))

    assert result == [
        ("req-001", 12.5),
        ("req-002", 0.75),
        ("req-003", 40.0),
    ]
    for req_id, latency in result:
        assert isinstance(req_id, str)
        assert isinstance(latency, float)


def test_lazy_streaming_o1_consumption_on_next_with_counting_generator() -> None:
    consumed_lines = 0

    def tracked_source() -> Iterator[str]:
        nonlocal consumed_lines
        entries = [
            "   \n",  # 1: blank -> ignored
            "corrupt_log_without_colon",  # 2: malformed (no ':') -> ignored
            "req-neg:-3.5",  # 3: negative -> ignored
            "req-first: 14.25",  # 4: VALID (1st next() must stop right here)
            "req-slow: 250.0",  # 5: exceeds max_latency -> skipped on 2nd next()
            "req-second: 100.0",  # 6: VALID at inclusive upper bound (2nd next() stops here)
            "req-unread: 5.0",  # 7: must NOT be consumed if caller stops after 2 items
        ]
        for line in entries:
            consumed_lines += 1
            yield line

    stream = stream_valid_latencies(tracked_source(), max_latency=100.0)

    # Must return a true lazy Iterator and consume 0 lines prior to the first next()
    assert isinstance(stream, Iterator)
    assert iter(stream) is stream
    assert consumed_lines == 0

    # First next() pulls only lines 1..4
    assert next(stream) == ("req-first", 14.25)
    assert consumed_lines == 4

    # Second next() pulls only lines 5..6, leaving line 7 untouched
    assert next(stream) == ("req-second", 100.0)
    assert consumed_lines == 6


def test_lazy_streaming_over_infinite_generator() -> None:
    pulled = 0

    def infinite_telemetry() -> Iterator[str]:
        nonlocal pulled
        seq = 1
        while True:
            pulled += 1
            yield ""  # blank noise
            pulled += 1
            yield f"malformed-{seq}"  # missing ':' noise
            pulled += 1
            yield f"req-neg-{seq}:-1.0"  # negative noise
            pulled += 1
            yield f"req-ok-{seq}:{float(seq * 10)}"  # valid if seq * 10 <= max_latency
            seq += 1

    stream = stream_valid_latencies(infinite_telemetry(), max_latency=100.0)
    assert pulled == 0

    first_three = list(itertools.islice(stream, 3))
    assert first_three == [
        ("req-ok-1", 10.0),
        ("req-ok-2", 20.0),
        ("req-ok-3", 30.0),
    ]
    # Exactly 4 raw lines per cycle * 3 cycles = 12 raw lines pulled from infinite stream
    assert pulled == 12


def test_filters_malformed_blank_non_finite_and_negative_lines() -> None:
    noisy_lines = [
        "",
        "    ",
        "\t\r\n",
        "no_delimiter_at_all",
        "req-space 15.0",
        "req-comma,15.0",
        "req-too-many:15.0:extra",
        "a:b:c:d",
        ":25.0",
        "   : 25.0",
        "req-missing-lat:",
        "req-space-lat:   ",
        "req-alpha:timeout",
        "req-units:12ms",
        "req-nan:nan",
        "req-inf:inf",
        "req-neginf:-inf",
        "req-neg-small:-0.0001",
        "req-neg-int:-42",
        "req-valid-1: 8.5",
        "req-over: 50.01",
        "req-valid-2: 19.0",
    ]

    assert list(stream_valid_latencies(noisy_lines, max_latency=50.0)) == [
        ("req-valid-1", 8.5),
        ("req-valid-2", 19.0),
    ]


def test_inclusive_bounds_at_zero_and_max_latency() -> None:
    boundary_lines = [
        "req-below-zero:-0.000001",
        "req-zero-int:0",
        "req-zero-float:0.0",
        "req-neg-zero:-0.0",
        "req-mid:25.5",
        "req-exact-max:50.0",
        "req-above-max:50.000001",
    ]

    assert list(stream_valid_latencies(boundary_lines, max_latency=50.0)) == [
        ("req-zero-int", 0.0),
        ("req-zero-float", 0.0),
        ("req-neg-zero", 0.0),
        ("req-mid", 25.5),
        ("req-exact-max", 50.0),
    ]

    # Edge case: max_latency == 0.0 still admits exact 0.0 latencies
    assert list(stream_valid_latencies(["r0:0.0", "r1:0.001", "r2:-0.001"], max_latency=0.0)) == [
        ("r0", 0.0),
    ]


def test_empty_input_and_single_pass_exhaustion() -> None:
    assert list(stream_valid_latencies([], max_latency=100.0)) == []

    stream = stream_valid_latencies(["req-1:10.0", "req-2:20.0"], max_latency=30.0)
    assert list(stream) == [("req-1", 10.0), ("req-2", 20.0)]
    assert list(stream) == []
    with pytest.raises(StopIteration):
        next(stream)
