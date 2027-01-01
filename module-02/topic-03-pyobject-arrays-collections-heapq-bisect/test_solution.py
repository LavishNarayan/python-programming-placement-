from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import (
    BoundedTopK,
    ConsistentHashRing,
    FloatBuffer,
    SlidingWindowStats,
    assign_latency_buckets,
)

from collections import Counter
import math
import pytest


class TestFloatBuffer:
    def test_init_append_extend_and_memory_bytes(self) -> None:
        buf = FloatBuffer([1.5, 2.5])
        assert len(buf) == 2
        assert buf[0] == 1.5
        assert buf[-1] == 2.5
        assert buf.memory_bytes == 16

        buf.append(3.5)
        buf.extend((4.5, 5.5))
        assert len(buf) == 5
        assert buf.memory_bytes == 40
        assert buf.to_list() == [1.5, 2.5, 3.5, 4.5, 5.5]

    def test_zero_copy_slice_view_and_buffer_lock(self) -> None:
        buf = FloatBuffer([10.0, 20.0, 30.0, 40.0])
        view = buf.slice_view(1, 3)
        assert isinstance(view, memoryview)
        assert list(view) == [20.0, 30.0]

        # Mutating through memoryview mutates backing array in place
        view[0] = 200.0
        assert buf[1] == 200.0

        # Resizing while view is exported must raise BufferError
        with pytest.raises(BufferError):
            buf.append(50.0)
        with pytest.raises(BufferError):
            buf.extend([50.0])

        view.release()
        buf.append(50.0)
        assert buf.to_list() == [10.0, 200.0, 30.0, 40.0, 50.0]

    def test_to_list_snapshot_isolation(self) -> None:
        buf = FloatBuffer([1.0, 2.0])
        snap = buf.to_list()
        snap[0] = 999.0
        assert buf[0] == 1.0

    @pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_values(self, bad_value: float) -> None:
        with pytest.raises(ValueError):
            FloatBuffer([1.0, bad_value])

        buf = FloatBuffer([1.0])
        with pytest.raises(ValueError):
            buf.append(bad_value)

        # extend must be atomic on invalid input
        with pytest.raises(ValueError):
            buf.extend([2.0, bad_value])
        assert buf.to_list() == [1.0]


class TestSlidingWindowStats:
    @pytest.mark.parametrize("bad_window", [0.0, -5.0, math.nan, math.inf])
    def test_invalid_window_seconds(self, bad_window: float) -> None:
        with pytest.raises(ValueError):
            SlidingWindowStats(bad_window)

    def test_empty_window(self) -> None:
        stats = SlidingWindowStats(10.0)
        assert stats.window_seconds == 10.0
        assert stats.count_at(0.0) == 0
        assert stats.mean_at(0.0) is None

    def test_half_open_boundary_eviction(self) -> None:
        stats = SlidingWindowStats(10.0)
        stats.record(0.0, 100.0)
        stats.record(5.0, 200.0)

        # At t=9.9, both events are inside (-0.1, 9.9]
        assert stats.count_at(9.9) == 2
        assert stats.mean_at(9.9) == pytest.approx(150.0)

        # At t=10.0, window is (0.0, 10.0] -> t=0.0 evicted, t=5.0 retained
        assert stats.count_at(10.0) == 1
        assert stats.mean_at(10.0) == pytest.approx(200.0)

        # At t=15.0, window is (5.0, 15.0] -> empty
        assert stats.count_at(15.0) == 0
        assert stats.mean_at(15.0) is None

    def test_monotonic_clock_enforcement(self) -> None:
        stats = SlidingWindowStats(5.0)
        stats.record(10.0, 1.0)
        with pytest.raises(ValueError):
            stats.record(9.99, 2.0)
        with pytest.raises(ValueError):
            stats.count_at(9.0)
        with pytest.raises(ValueError):
            stats.mean_at(9.0)
        # Equal timestamps are allowed
        stats.record(10.0, 3.0)
        assert stats.count_at(10.0) == 2
        assert stats.mean_at(10.0) == pytest.approx(2.0)

    def test_running_sum_resets_without_fp_drift(self) -> None:
        stats = SlidingWindowStats(1.0)
        for i in range(1_000):
            t = float(i) * 0.1
            stats.record(t, 0.1)
        # Advance far past window -> running_sum resets to 0.0
        assert stats.count_at(10_000.0) == 0
        assert stats.mean_at(10_000.0) is None
        stats.record(10_000.0, 7.0)
        assert stats.mean_at(10_000.0) == 7.0

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_inputs(self, bad: float) -> None:
        stats = SlidingWindowStats(10.0)
        with pytest.raises(ValueError):
            stats.record(bad, 1.0)
        with pytest.raises(ValueError):
            stats.record(1.0, bad)
        with pytest.raises(ValueError):
            stats.count_at(bad)
        with pytest.raises(ValueError):
            stats.mean_at(bad)


class TestBoundedTopK:
    @pytest.mark.parametrize("bad_k", [0, -1, -100])
    def test_invalid_capacity(self, bad_k: int) -> None:
        with pytest.raises(ValueError):
            BoundedTopK(bad_k)

    def test_uncomparable_payloads_and_fifo_tie_breaking(self) -> None:
        topk: BoundedTopK[dict[str, str]] = BoundedTopK(2)
        assert topk.capacity == 2

        topk.push(1.0, {"id": "first"})
        topk.push(1.0, {"id": "second"})
        topk.push(1.0, {"id": "third"})  # must be evicted; earlier ties win

        assert len(topk) == 2
        result = topk.top_items()
        assert result == [(1.0, {"id": "first"}), (1.0, {"id": "second"})]

    def test_top_items_is_non_destructive_and_copy(self) -> None:
        topk: BoundedTopK[str] = BoundedTopK(3)
        topk.push(10.0, "low")
        topk.push(50.0, "high")
        topk.push(30.0, "mid")
        topk.push(40.0, "upper-mid")

        first_call = topk.top_items()
        first_call.clear()
        assert topk.top_items() == [
            (50.0, "high"),
            (40.0, "upper-mid"),
            (30.0, "mid"),
        ]

        # Subsequent pushes still work properly
        topk.push(60.0, "top")
        assert topk.top_items() == [
            (60.0, "top"),
            (50.0, "high"),
            (40.0, "upper-mid"),
        ]

    def test_k_equals_one_and_k_greater_than_pushed(self) -> None:
        single: BoundedTopK[int] = BoundedTopK(1)
        single.push(5.0, 1)
        single.push(5.0, 2)
        assert single.top_items() == [(5.0, 1)]
        single.push(6.0, 3)
        assert single.top_items() == [(6.0, 3)]

        large: BoundedTopK[str] = BoundedTopK(10)
        large.push(2.0, "a")
        assert len(large) == 1
        assert large.top_items() == [(2.0, "a")]

    @pytest.mark.parametrize("bad_score", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_scores(self, bad_score: float) -> None:
        topk: BoundedTopK[str] = BoundedTopK(3)
        with pytest.raises(ValueError):
            topk.push(bad_score, "x")

    def test_scale_and_bounded_memory(self) -> None:
        topk: BoundedTopK[int] = BoundedTopK(10)
        for i in range(50_000):
            topk.push(float((i * 19) % 50_000), i)
        assert len(topk) == 10
        scores = [s for s, _ in topk.top_items()]
        assert scores == [float(v) for v in range(49_999, 49_989, -1)]


class TestConsistentHashRing:
    def test_validation_and_empty_ring(self) -> None:
        with pytest.raises(ValueError):
            ConsistentHashRing(replicas=0)
        with pytest.raises(ValueError):
            ConsistentHashRing([""])
        empty = ConsistentHashRing()
        assert empty.node_count == 0
        assert empty.ring_size == 0
        with pytest.raises(ValueError):
            empty.get_node("user:1")
        with pytest.raises(ValueError):
            empty.add_node("")
        with pytest.raises(KeyError):
            empty.remove_node("missing")

    def test_idempotent_add_remove_and_determinism(self) -> None:
        r1 = ConsistentHashRing(["node-a", "node-b", "node-c"], replicas=32)
        r2 = ConsistentHashRing(["node-c", "node-a", "node-b"], replicas=32)
        assert r1.node_count == 3
        assert r1.ring_size == 96

        r1.add_node("node-b")  # idempotent
        assert r1.node_count == 3
        assert r1.ring_size == 96

        # Insertion order must not affect routing
        for i in range(200):
            key = f"session:{i}"
            assert r1.get_node(key) == r2.get_node(key)

        r1.remove_node("node-b")
        assert r1.node_count == 2
        assert r1.ring_size == 64
        for i in range(50):
            assert r1.get_node(f"k:{i}") in {"node-a", "node-c"}

        r1.remove_node("node-a")
        r1.remove_node("node-c")
        assert r1.node_count == 0
        assert r1.ring_size == 0
        with pytest.raises(ValueError):
            r1.get_node("k:0")

    def test_minimal_key_remapping_on_scale_out(self) -> None:
        ring = ConsistentHashRing(["s1", "s2", "s3", "s4"], replicas=128)
        keys = [f"tenant:{i}" for i in range(2_000)]
        before = {k: ring.get_node(k) for k in keys}

        ring.add_node("s5")
        after = {k: ring.get_node(k) for k in keys}
        moved = sum(1 for k in keys if before[k] != after[k])
        fraction_moved = moved / len(keys)
        # Ideal is 1/5 = 0.20; verify it stays well within healthy bounds
        assert 0.08 < fraction_moved < 0.35
        # Keys that moved must land strictly on the newly added node
        assert all(after[k] == "s5" for k in keys if before[k] != after[k])


class TestAssignLatencyBuckets:
    def test_half_open_boundaries_and_missing_zero(self) -> None:
        bounds = [10.0, 50.0, 100.0]
        latencies = [0.0, 9.99, 10.0, 49.99, 50.0, 100.0, 250.0]
        result = assign_latency_buckets(latencies, bounds)
        assert isinstance(result, Counter)
        assert dict(result) == {0: 2, 1: 2, 2: 1, 3: 2}
        # Missing bucket returns 0 without mutating Counter
        assert result[99] == 0
        assert 99 not in result
        # Caller lists remain unchanged
        assert bounds == [10.0, 50.0, 100.0]
        assert latencies == [0.0, 9.99, 10.0, 49.99, 50.0, 100.0, 250.0]

    def test_empty_inputs(self) -> None:
        assert assign_latency_buckets([], [10.0, 20.0]) == Counter()
        assert assign_latency_buckets([1.0, 5.0], []) == Counter({0: 2})

    @pytest.mark.parametrize(
        "bad_bounds",
        [
            [10.0, 10.0],
            [20.0, 10.0],
            [1.0, math.nan],
            [1.0, math.inf],
        ],
    )
    def test_rejects_invalid_boundaries(self, bad_bounds: list[float]) -> None:
        with pytest.raises(ValueError):
            assign_latency_buckets([1.0], bad_bounds)

    @pytest.mark.parametrize("bad_latency", [-0.01, math.nan, math.inf, -math.inf])
    def test_rejects_invalid_latencies(self, bad_latency: float) -> None:
        with pytest.raises(ValueError):
            assign_latency_buckets([bad_latency], [10.0, 50.0])
