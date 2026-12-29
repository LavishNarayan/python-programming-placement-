"""Module 01, Topic 03 Checkpoint: Lazy Walrus Streaming Telemetry Filter."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import math


def _parse_latency_line(raw_line: str) -> tuple[str, float] | None:
    """Parse a single `"<request_id>:<latency>"` log line in a single pass.

    Returns `(request_id, latency)` when structurally valid, finite, and
    non-negative; otherwise returns `None`.
    """
    if not (stripped := raw_line.strip()):
        return None

    raw_id, sep, raw_value = stripped.partition(":")
    if not sep or not (request_id := raw_id.strip()):
        return None

    try:
        latency = float(raw_value.strip())
    except ValueError:
        return None

    if not math.isfinite(latency) or latency < 0.0:
        return None

    # Normalize IEEE-754 `-0.0` to `+0.0` while preserving positive values.
    return request_id, latency + 0.0


def stream_valid_latencies(
    lines: Iterable[str],
    max_latency: float,
) -> Iterator[tuple[str, float]]:
    """Lazily parse and filter raw `"<request_id>:<latency>"` log lines in O(1) memory.

    Ignores blank lines, malformed lines without `:`, empty `request_id` entries,
    non-float values, non-finite floats (`NaN`, `inf`, `-inf`), and negative
    latencies, yielding `(request_id, latency)` for `0.0 <= latency <= max_latency`.
    """
    return (
        record
        for line in lines
        if (record := _parse_latency_line(line)) is not None
        and 0.0 <= record[1] <= max_latency
    )
