"""Module 01, Topic 03 Checkpoint: Lazy Walrus Streaming Telemetry Filter."""

from __future__ import annotations

from collections.abc import Iterable, Iterator


def stream_valid_latencies(
    lines: Iterable[str],
    max_latency: float,
) -> Iterator[tuple[str, float]]:
    """Lazily parse and filter raw `"<request_id>,<latency>"` log lines in O(1) memory.

    Each raw line in `lines` is expected to contain two comma-separated fields:
    `"<request_id>,<latency>"` (with optional surrounding whitespace/newlines,
    such as `"  req-101 , 42.5 \\n"`).

    Filtering & Validation Rules:
    1. Skip blank or whitespace-only lines.
    2. Skip malformed lines that do not contain **exactly two** comma-separated fields
       (e.g., missing comma `"req-1 10.0"` or extra commas `"req-1,10.0,200"`).
    3. Strip whitespace from `request_id` and skip lines where `request_id` is empty.
    4. Parse the second field as a `float` `latency`; skip lines with non-numeric
       values or non-finite floats (`NaN`, `inf`, `-inf`).
    5. Yield `(request_id, latency)` only when `0.0 <= latency <= max_latency`
       (both `0.0` and `max_latency` are inclusive; negative latencies are skipped).

    Streaming Contract:
    - Return a lazy `Iterator[tuple[str, float]]` (e.g., a generator expression
      using `:=` with a small line-parser helper, or a `yield` generator using `:=`).
    - Do NOT materialize `lines` into a `list` or consume records ahead of `next()`.
      It must operate in O(1) auxiliary space even on an infinite `lines` stream.

    TODO:
    - Parse each raw line once without double-parsing (consider `:=` assignment expressions).
    - Filter out blank, malformed, empty-ID, non-numeric, non-finite, negative,
      and over-threshold (`latency > max_latency`) entries.
    - Return a lazy iterator yielding `(request_id, latency)` tuples on demand.
    """
    raise NotImplementedError("Complete stream_valid_latencies in checkpoint.py")
