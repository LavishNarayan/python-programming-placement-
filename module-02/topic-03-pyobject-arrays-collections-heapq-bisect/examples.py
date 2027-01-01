"""Day 6 runnable comparisons: PyObject vs. C Arrays & stdlib power tools.

Run directly: python examples.py
"""

from __future__ import annotations

from array import array
import bisect
from collections import ChainMap, Counter, defaultdict, deque
import heapq
import sys
import time
from typing import Any


def demo_memory_and_zero_copy() -> None:
    """Compare list[float] (PyObject pointers) vs array('d') + memoryview."""
    n = 200_000

    # Naive implementation: list of distinct boxed PyFloatObjects
    py_list = [i * 0.5 + 0.125 for i in range(n)]
    list_pointer_bytes = sys.getsizeof(py_list)
    # Verify distinct objects (avoid [0.0] * n aliasing illusion)
    distinct_sample = len({id(x) for x in py_list[:1_000]})
    assert distinct_sample == 1_000
    estimated_object_bytes = sum(sys.getsizeof(x) for x in py_list)
    naive_total_bytes = list_pointer_bytes + estimated_object_bytes

    # Production-grade implementation: contiguous C double array + zero-copy memoryview
    c_arr = array("d", (i * 0.5 + 0.125 for i in range(n)))
    prod_payload_bytes = c_arr.buffer_info()[1] * c_arr.itemsize
    prod_total_bytes = sys.getsizeof(c_arr)

    assert prod_payload_bytes == n * 8
    assert naive_total_bytes > prod_payload_bytes * 3

    # Zero-copy slicing: mutating memoryview updates backing array in place
    view = memoryview(c_arr)[10:15]
    view[0] = -999.0
    assert c_arr[10] == -999.0

    # Buffer protocol safety: resizing while a view is exported raises BufferError
    raised_buffer_error = False
    try:
        c_arr.append(1.0)
    except BufferError:
        raised_buffer_error = True
    finally:
        view.release()
    assert raised_buffer_error

    # Succeeds cleanly after releasing the view
    c_arr.append(1.0)
    assert len(c_arr) == n + 1

    print(
        f"[Memory] list[float]: {naive_total_bytes / 1_048_576:.2f} MiB "
        f"vs array('d') payload: {prod_payload_bytes / 1_048_576:.2f} MiB "
        f"(sizeof={prod_total_bytes / 1_048_576:.2f} MiB) "
        f"-> {naive_total_bytes / prod_payload_bytes:.1f}x smaller"
    )


def demo_sliding_queue() -> None:
    """Compare list.pop(0) O(N^2) vs collections.deque.popleft() O(N)."""
    n = 15_000

    # Naive implementation
    t0 = time.perf_counter()
    naive_q: list[int] = []
    naive_sum = 0
    for i in range(n):
        naive_q.append(i)
        if len(naive_q) > 2_000:
            naive_sum += naive_q.pop(0)
    naive_ms = (time.perf_counter() - t0) * 1000

    # Production-grade implementation
    t0 = time.perf_counter()
    prod_q: deque[int] = deque()
    prod_sum = 0
    for i in range(n):
        prod_q.append(i)
        if len(prod_q) > 2_000:
            prod_sum += prod_q.popleft()
    prod_ms = (time.perf_counter() - t0) * 1000

    assert naive_sum == prod_sum
    assert list(prod_q) == naive_q
    print(f"[Queue]  list.pop(0): {naive_ms:.2f} ms vs deque.popleft(): {prod_ms:.2f} ms")


def demo_top_k_heap() -> None:
    """Compare full sort & broken tie heap vs bounded heapq with seq tie-breaker."""
    # Demonstrate naive heap comparison crash on uncomparable payloads
    broken_heap: list[tuple[float, dict[str, str]]] = []
    heapq.heappush(broken_heap, (0.95, {"doc": "a"}))
    crashed = False
    try:
        heapq.heappush(broken_heap, (0.95, {"doc": "b"}))
    except TypeError:
        crashed = True
    assert crashed

    n = 100_000
    k = 10
    docs: list[tuple[float, dict[str, Any]]] = [
        ((i * 37 % 10_003) / 100.0, {"id": i}) for i in range(n)
    ]

    # Naive implementation: sort entire dataset O(N log N)
    t0 = time.perf_counter()
    naive_top = [item for _, item in sorted(docs, key=lambda x: x[0], reverse=True)[:k]]
    naive_ms = (time.perf_counter() - t0) * 1000

    # Production-grade implementation: bounded min-heap O(N log K), O(K) RAM
    t0 = time.perf_counter()
    heap: list[tuple[float, int, dict[str, Any]]] = []
    for seq, (score, doc) in enumerate(docs):
        entry = (score, -seq, doc)
        if len(heap) < k:
            heapq.heappush(heap, entry)
        else:
            heapq.heappushpop(heap, entry)
    heap.sort(key=lambda e: (e[0], e[1]), reverse=True)
    prod_top = [doc for _, _, doc in heap]
    prod_ms = (time.perf_counter() - t0) * 1000

    assert naive_top == prod_top
    assert len(heap) == k
    print(f"[Top-K]  sorted(): {naive_ms:.2f} ms vs bounded heapq (K={k}): {prod_ms:.2f} ms")


def demo_bisect_and_key_trap() -> None:
    """Compare linear scan vs bisect_right and expose the bisect key= callback trap."""
    boundaries = [float(i * 10) for i in range(1, 1_001)]
    queries = [float((i * 97) % 10_050) for i in range(10_000)]

    # Naive implementation: O(B) linear scan per lookup
    t0 = time.perf_counter()
    naive_buckets = []
    for q in queries:
        idx = len(boundaries)
        for i, b in enumerate(boundaries):
            if q < b:
                idx = i
                break
        naive_buckets.append(idx)
    naive_ms = (time.perf_counter() - t0) * 1000

    # Production-grade implementation: O(log B) bisect_right over array('d')
    bound_arr = array("d", boundaries)
    t0 = time.perf_counter()
    prod_buckets = [bisect.bisect_right(bound_arr, q) for q in queries]
    prod_ms = (time.perf_counter() - t0) * 1000

    assert naive_buckets == prod_buckets

    # Trap: bisect(records, target, key=fn) invokes fn on EVERY comparison
    records = [{"threshold": b} for b in boundaries]
    key_calls = 0

    def extract_threshold(rec: dict[str, float]) -> float:
        nonlocal key_calls
        key_calls += 1
        return rec["threshold"]

    bisect.bisect_right(records, 7550.0, key=extract_threshold)
    # Precomputing key array avoids repeated Python callbacks across queries
    assert key_calls > 1

    print(
        f"[Bisect] linear scan: {naive_ms:.2f} ms vs bisect_right: {prod_ms:.2f} ms "
        f"(single bisect key= invoked fn {key_calls}x)"
    )


def demo_collections_idioms() -> None:
    """Show defaultdict read-miss leak vs Counter, plus ChainMap layered config."""
    # Naive implementation: defaultdict mutates on untrusted lookup miss
    leaky: defaultdict[str, int] = defaultdict(int)
    for ip in ("10.0.0.1", "10.0.0.2", "10.0.0.3"):
        _ = leaky[ip]
    assert len(leaky) == 3  # silently leaked 3 keys on read!

    # Production-grade implementation: Counter returns 0 without mutating
    safe_counts: Counter[str] = Counter()
    for ip in ("10.0.0.1", "10.0.0.2", "10.0.0.3"):
        assert safe_counts[ip] == 0
    assert len(safe_counts) == 0

    # Counter subtraction nuance: `-` drops <=0; `.subtract()` preserves them
    c1 = Counter(a=3, b=1)
    c2 = Counter(a=1, b=2)
    assert (c1 - c2) == Counter(a=2)
    c1.subtract(c2)
    assert c1["b"] == -1

    # ChainMap: zero-copy layered config resolution
    defaults = {"timeout_ms": 500, "retries": 3, "model": "small-v1"}
    tenant = {"retries": 1}
    request_override = {"model": "large-v2"}
    effective = ChainMap(request_override, tenant, defaults)
    assert effective["model"] == "large-v2"
    assert effective["retries"] == 1
    assert effective["timeout_ms"] == 500
    assert defaults["model"] == "small-v1"

    print("[Collections] Counter zero-leak, subtract nuance, and ChainMap verified")


if __name__ == "__main__":
    demo_memory_and_zero_copy()
    demo_sliding_queue()
    demo_top_k_heap()
    demo_bisect_and_key_trap()
    demo_collections_idioms()
    print("All Day 6 examples passed!")
