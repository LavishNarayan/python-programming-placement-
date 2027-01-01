"""Day 6 Checkpoint: PyObject vs. C Arrays & Production stdlib.

Complete each stub using Python 3.12+ stdlib (`array`, `collections`, `heapq`,
`bisect`, `hashlib`, `math`). Do not import third-party packages.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence


class FloatBuffer:
    """Contiguous C double buffer backed by `array('d')` with zero-copy slicing."""

    def __init__(self, initial: Iterable[float] = ()) -> None:
        """Initialize buffer with optional finite floats.

        Raises:
            ValueError: If any initial value is not finite (NaN/inf/-inf).
        """
        # TODO: Initialize an `array('d')` and extend it with validated floats.
        raise NotImplementedError("Complete this checkpoint")

    def append(self, value: float) -> None:
        """Append a single finite float to the contiguous buffer.

        Raises:
            ValueError: If `value` is not finite.
            BufferError: If an external `memoryview` is currently exported.
        """
        # TODO: Validate finiteness and append to internal `array('d')`.
        raise NotImplementedError("Complete this checkpoint")

    def extend(self, values: Iterable[float]) -> None:
        """Append multiple finite floats atomically.

        Raises:
            ValueError: If any value is not finite.
            BufferError: If an external `memoryview` is currently exported.
        """
        # TODO: Validate all values before mutating internal buffer (atomic on error).
        raise NotImplementedError("Complete this checkpoint")

    def slice_view(self, start: int = 0, stop: int | None = None) -> memoryview:
        """Return a zero-copy `memoryview` over `[start:stop]`.

        Callers must call `.release()` on the returned view before calling
        `append()` or `extend()`.
        """
        # TODO: Return `memoryview(self._data)[start:stop]`.
        raise NotImplementedError("Complete this checkpoint")

    def to_list(self) -> list[float]:
        """Return an independent `list[float]` copy of buffer contents."""
        # TODO: Return a snapshot list copy.
        raise NotImplementedError("Complete this checkpoint")

    def __len__(self) -> int:
        """Return number of stored doubles."""
        # TODO: Return buffer length.
        raise NotImplementedError("Complete this checkpoint")

    def __getitem__(self, index: int) -> float:
        """Return double at `index`."""
        # TODO: Delegate indexing to internal `array('d')`.
        raise NotImplementedError("Complete this checkpoint")

    @property
    def memory_bytes(self) -> int:
        """Return exact raw C payload bytes (`len(self) * itemsize`)."""
        # TODO: Return exact contiguous payload size in bytes.
        raise NotImplementedError("Complete this checkpoint")


class SlidingWindowStats:
    """O(1) amortized sliding-window aggregator backed by `collections.deque`.

    Active window at time `now` is half-open: `(now - window_seconds, now]`.
    Timestamps must be monotonically non-decreasing.
    """

    def __init__(self, window_seconds: float) -> None:
        """Initialize a sliding window.

        Raises:
            ValueError: If `window_seconds` is not finite or `<= 0`.
        """
        # TODO: Validate window_seconds and initialize deque + running sum + last_timestamp.
        raise NotImplementedError("Complete this checkpoint")

    def record(self, timestamp: float, value: float) -> None:
        """Record a finite sample at monotonic `timestamp` and evict expired entries.

        Raises:
            ValueError: If `timestamp` or `value` is not finite, or if
                `timestamp < last_timestamp`.
        """
        # TODO: Validate inputs, append to deque, update running sum, evict expired entries.
        raise NotImplementedError("Complete this checkpoint")

    def count_at(self, now: float) -> int:
        """Evict entries expired at `now` and return active sample count.

        Raises:
            ValueError: If `now` is not finite or `now < last_timestamp`.
        """
        # TODO: Validate `now`, evict expired entries, return deque length.
        raise NotImplementedError("Complete this checkpoint")

    def mean_at(self, now: float) -> float | None:
        """Evict entries expired at `now` and return active mean, or `None` if empty.

        Raises:
            ValueError: If `now` is not finite or `now < last_timestamp`.
        """
        # TODO: Validate `now`, evict expired entries, return None if empty else mean.
        raise NotImplementedError("Complete this checkpoint")

    @property
    def window_seconds(self) -> float:
        """Return configured window duration in seconds."""
        # TODO: Return window duration.
        raise NotImplementedError("Complete this checkpoint")


class BoundedTopK[T]:
    """Deterministic Top-K selector backed by a bounded `heapq` min-heap.

    Higher scores win. On equal scores, earlier-inserted items win both
    retention during eviction and ordering in `top_items()`. Payloads `T`
    are never compared.
    """

    def __init__(self, k: int) -> None:
        """Initialize selector with fixed capacity `k`.

        Raises:
            ValueError: If `k <= 0`.
        """
        # TODO: Validate k and initialize heap list + monotonic sequence counter.
        raise NotImplementedError("Complete this checkpoint")

    def push(self, score: float, item: T) -> None:
        """Consider `(score, item)` for the Top-K set in O(log K) time.

        Raises:
            ValueError: If `score` is not finite (NaN/inf/-inf).
        """
        # TODO: Validate score and push `(score, -seq, item)` using heappush/heappushpop.
        raise NotImplementedError("Complete this checkpoint")

    def top_items(self) -> list[tuple[float, T]]:
        """Return a fresh list of `(score, item)` sorted descending by score.

        Equal scores are ordered earliest-inserted first. Does not mutate heap.
        """
        # TODO: Sort a snapshot of internal entries by `(score, -seq)` descending.
        raise NotImplementedError("Complete this checkpoint")

    def __len__(self) -> int:
        """Return current number of retained items (`<= capacity`)."""
        # TODO: Return current heap size.
        raise NotImplementedError("Complete this checkpoint")

    @property
    def capacity(self) -> int:
        """Return maximum number of retained items (`k`)."""
        # TODO: Return capacity.
        raise NotImplementedError("Complete this checkpoint")


class ConsistentHashRing:
    """Virtual-node consistent hash ring backed by sorted `array('Q')` + `bisect_right`."""

    def __init__(self, nodes: Iterable[str] = (), *, replicas: int = 64) -> None:
        """Initialize consistent hash ring with deterministic 64-bit blake2b hashes.

        Raises:
            ValueError: If `replicas <= 0` or any node name is empty.
        """
        # TODO: Validate replicas, initialize parallel `array('Q')` and `list[str]`,
        # and populate unique initial nodes in sorted order.
        raise NotImplementedError("Complete this checkpoint")

    def add_node(self, node: str) -> None:
        """Add `node` and its virtual replicas to the ring (idempotent if present).

        Raises:
            ValueError: If `node` is empty.
        """
        # TODO: Insert `replicas` virtual hashes keeping parallel arrays sorted.
        raise NotImplementedError("Complete this checkpoint")

    def remove_node(self, node: str) -> None:
        """Remove `node` and all of its virtual replicas from the ring.

        Raises:
            KeyError: If `node` is not currently in the ring.
        """
        # TODO: Remove node cleanly and rebuild parallel arrays without that node.
        raise NotImplementedError("Complete this checkpoint")

    def get_node(self, key: str) -> str:
        """Return the node responsible for `key` using clockwise `bisect_right`.

        Raises:
            ValueError: If the ring is empty.
        """
        # TODO: Hash key, bisect_right into ring hashes, wrap around with modulo.
        raise NotImplementedError("Complete this checkpoint")

    @property
    def node_count(self) -> int:
        """Return number of distinct physical nodes in the ring."""
        # TODO: Return physical node count.
        raise NotImplementedError("Complete this checkpoint")

    @property
    def ring_size(self) -> int:
        """Return total number of virtual node positions on the ring."""
        # TODO: Return length of sorted hash array.
        raise NotImplementedError("Complete this checkpoint")


def assign_latency_buckets(
    latencies_ms: Sequence[float],
    boundaries_ms: Sequence[float],
) -> Counter[int]:
    """Classify latencies into half-open buckets `[0, b0), [b0, b1), ..., [bn-1, +inf)`.

    Uses `bisect_right` over a contiguous `array('d')` of bucket boundaries.

    Raises:
        ValueError: If any boundary is not finite, if `boundaries_ms` is not
            strictly increasing, or if any latency is negative or not finite.
    """
    # TODO: Validate boundaries, pack into array('d'), validate each latency,
    # and tally bucket indices in a collections.Counter.
    raise NotImplementedError("Complete this checkpoint")
