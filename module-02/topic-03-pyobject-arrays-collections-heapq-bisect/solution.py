"""Day 6 Reference Solution: PyObject vs. C Arrays & Production stdlib.

Pure Python 3.12+ stdlib implementation demonstrating contiguous C buffers,
zero-copy `memoryview`, `collections.deque`, bounded `heapq`, `bisect_right`,
and `collections.Counter`.
"""

from __future__ import annotations

from array import array
import bisect
from collections import Counter, deque
from collections.abc import Iterable, Sequence
import hashlib
import heapq
import math


def _validate_finite(value: float, label: str = "value") -> float:
    """Validate that `value` is a finite floating-point number."""
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return fval

def _hash64(token: str) -> int:
    """Compute deterministic unsigned 64-bit hash using blake2b."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


class FloatBuffer:
    """Contiguous C double buffer backed by `array('d')` with zero-copy slicing."""

    def __init__(self, initial: Iterable[float] = ()) -> None:
        """Initialize buffer with optional finite floats.

        Raises:
            ValueError: If any initial value is not finite (NaN/inf/-inf).
        """
        self._data: array = array("d")
        self.extend(initial)

    def append(self, value: float) -> None:
        """Append a single finite float to the contiguous buffer.

        Raises:
            ValueError: If `value` is not finite.
            BufferError: If an external `memoryview` is currently exported.
        """
        self._data.append(_validate_finite(value, "value"))

    def extend(self, values: Iterable[float]) -> None:
        """Append multiple finite floats atomically.

        Raises:
            ValueError: If any value is not finite.
            BufferError: If an external `memoryview` is currently exported.
        """
        staged = array("d", (_validate_finite(v, "value") for v in values))
        if staged:
            self._data.extend(staged)

    def slice_view(self, start: int = 0, stop: int | None = None) -> memoryview:
        """Return a zero-copy `memoryview` over `[start:stop]`.

        Callers must call `.release()` on the returned view before calling
        `append()` or `extend()`.
        """
        return memoryview(self._data)[start:stop]

    def to_list(self) -> list[float]:
        """Return an independent `list[float]` copy of buffer contents."""
        return self._data.tolist()

    def __len__(self) -> int:
        """Return number of stored doubles."""
        return len(self._data)

    def __getitem__(self, index: int) -> float:
        """Return double at `index`."""
        return self._data[index]

    @property
    def memory_bytes(self) -> int:
        """Return exact raw C payload bytes (`len(self) * itemsize`)."""
        return self._data.buffer_info()[1] * self._data.itemsize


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
        w = _validate_finite(window_seconds, "window_seconds")
        if w <= 0.0:
            raise ValueError(f"window_seconds must be > 0, got {window_seconds!r}")
        self._window_seconds: float = w
        self._entries: deque[tuple[float, float]] = deque()
        self._running_sum: float = 0.0
        self._last_timestamp: float | None = None

    def _advance_clock(self, now: float) -> float:
        ts = _validate_finite(now, "timestamp")
        if self._last_timestamp is not None and ts < self._last_timestamp:
            raise ValueError(
                f"Clock must be monotonic: got {ts!r} < {self._last_timestamp!r}"
            )
        self._last_timestamp = ts
        cutoff = ts - self._window_seconds
        while self._entries and self._entries[0][0] <= cutoff:
            _, evicted_val = self._entries.popleft()
            self._running_sum -= evicted_val
        if not self._entries:
            # Reset to eliminate accumulated IEEE-754 subtraction drift.
            self._running_sum = 0.0
        return ts

    def record(self, timestamp: float, value: float) -> None:
        """Record a finite sample at monotonic `timestamp` and evict expired entries.

        Raises:
            ValueError: If `timestamp` or `value` is not finite, or if
                `timestamp < last_timestamp`.
        """
        fval = _validate_finite(value, "value")
        ts = self._advance_clock(timestamp)
        self._entries.append((ts, fval))
        self._running_sum += fval

    def count_at(self, now: float) -> int:
        """Evict entries expired at `now` and return active sample count.

        Raises:
            ValueError: If `now` is not finite or `now < last_timestamp`.
        """
        self._advance_clock(now)
        return len(self._entries)

    def mean_at(self, now: float) -> float | None:
        """Evict entries expired at `now` and return active mean, or `None` if empty.

        Raises:
            ValueError: If `now` is not finite or `now < last_timestamp`.
        """
        self._advance_clock(now)
        if not self._entries:
            return None
        return self._running_sum / len(self._entries)

    @property
    def window_seconds(self) -> float:
        """Return configured window duration in seconds."""
        return self._window_seconds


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
        if k <= 0:
            raise ValueError(f"k must be > 0, got {k!r}")
        self._capacity: int = k
        self._heap: list[tuple[float, int, T]] = []
        self._seq: int = 0

    def push(self, score: float, item: T) -> None:
        """Consider `(score, item)` for the Top-K set in O(log K) time.

        Raises:
            ValueError: If `score` is not finite (NaN/inf/-inf).
        """
        fscore = _validate_finite(score, "score")
        # Negate monotonic seq so strictly smaller seq (earlier insertion) compares
        # larger in the min-heap and is retained ahead of later ties.
        entry = (fscore, -self._seq, item)
        self._seq += 1
        if len(self._heap) < self._capacity:
            heapq.heappush(self._heap, entry)
        else:
            heapq.heappushpop(self._heap, entry)

    def top_items(self) -> list[tuple[float, T]]:
        """Return a fresh list of `(score, item)` sorted descending by score.

        Equal scores are ordered earliest-inserted first. Does not mutate heap.
        """
        ordered = sorted(self._heap, key=lambda entry: (entry[0], entry[1]), reverse=True)
        return [(score, item) for score, _, item in ordered]

    def __len__(self) -> int:
        """Return current number of retained items (`<= capacity`)."""
        return len(self._heap)

    @property
    def capacity(self) -> int:
        """Return maximum number of retained items (`k`)."""
        return self._capacity


class ConsistentHashRing:
    """Virtual-node consistent hash ring backed by sorted `array('Q')` + `bisect_right`."""

    def __init__(self, nodes: Iterable[str] = (), *, replicas: int = 64) -> None:
        """Initialize consistent hash ring with deterministic 64-bit blake2b hashes.

        Raises:
            ValueError: If `replicas <= 0` or any node name is empty.
        """
        if replicas <= 0:
            raise ValueError(f"replicas must be > 0, got {replicas!r}")
        self._replicas: int = replicas
        self._nodes: set[str] = set()
        self._hashes: array = array("Q")
        self._ring_nodes: list[str] = []

        # Collect unique initial nodes and sort once: O(M log M) vs repeated insort.
        pairs: list[tuple[int, str]] = []
        for node in nodes:
            if not node:
                raise ValueError("node name must be non-empty")
            if node in self._nodes:
                continue
            self._nodes.add(node)
            for replica_idx in range(self._replicas):
                pairs.append((_hash64(f"{node}#{replica_idx}"), node))

        if pairs:
            pairs.sort(key=lambda pair: (pair[0], pair[1]))
            self._hashes = array("Q", (h for h, _ in pairs))
            self._ring_nodes = [n for _, n in pairs]

    def add_node(self, node: str) -> None:
        """Add `node` and its virtual replicas to the ring (idempotent if present).

        Raises:
            ValueError: If `node` is empty.
        """
        if not node:
            raise ValueError("node name must be non-empty")
        if node in self._nodes:
            return
        self._nodes.add(node)
        for replica_idx in range(self._replicas):
            h = _hash64(f"{node}#{replica_idx}")
            pos = bisect.bisect_right(self._hashes, h)
            self._hashes.insert(pos, h)
            self._ring_nodes.insert(pos, node)

    def remove_node(self, node: str) -> None:
        """Remove `node` and all of its virtual replicas from the ring.

        Raises:
            KeyError: If `node` is not currently in the ring.
        """
        if node not in self._nodes:
            raise KeyError(f"Node not present in ring: {node!r}")
        self._nodes.remove(node)
        new_hashes: array = array("Q")
        new_ring_nodes: list[str] = []
        for h, owner in zip(self._hashes, self._ring_nodes, strict=True):
            if owner != node:
                new_hashes.append(h)
                new_ring_nodes.append(owner)
        self._hashes = new_hashes
        self._ring_nodes = new_ring_nodes

    def get_node(self, key: str) -> str:
        """Return the node responsible for `key` using clockwise `bisect_right`.

        Raises:
            ValueError: If the ring is empty.
        """
        if not self._hashes:
            raise ValueError("Hash ring is empty")
        h = _hash64(key)
        idx = bisect.bisect_right(self._hashes, h)
        if idx == len(self._hashes):
            idx = 0
        return self._ring_nodes[idx]

    @property
    def node_count(self) -> int:
        """Return number of distinct physical nodes in the ring."""
        return len(self._nodes)

    @property
    def ring_size(self) -> int:
        """Return total number of virtual node positions on the ring."""
        return len(self._hashes)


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
    boundary_arr: array = array("d")
    prev: float | None = None
    for raw_b in boundaries_ms:
        b = _validate_finite(raw_b, "boundary")
        if prev is not None and b <= prev:
            raise ValueError(
                f"boundaries_ms must be strictly increasing: got {b!r} after {prev!r}"
            )
        boundary_arr.append(b)
        prev = b

    counts: Counter[int] = Counter()
    for raw_latency in latencies_ms:
        latency = _validate_finite(raw_latency, "latency")
        if latency < 0.0:
            raise ValueError(f"latency must be >= 0, got {raw_latency!r}")
        bucket_idx = bisect.bisect_right(boundary_arr, latency)
        counts[bucket_idx] += 1
    return counts
