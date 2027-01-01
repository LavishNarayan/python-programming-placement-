"""Module 02, Topic 03 runnable demonstrations:
Specialized Standard Library Containers (`collections`, `heapq` & `bisect`).
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import heapq
import itertools
from operator import itemgetter
import sys
import time
from typing import Any


@dataclass(frozen=True, slots=True)
class DispatchJob:
    """Backend/ML job unit carrying arbitrary non-comparable metadata payload."""

    job_id: str
    priority: int  # Lower numeric value = higher urgency (0 = critical)
    payload: dict[str, Any]


class PriorityDispatcher:
    """Production priority task dispatcher combining `heapq` + `itertools.count` + `deque`.

    Architecture:
    - `_heap`: Binary min-heap of `(priority, sequence_id, job)` triples. Because
      `sequence_id` comes from `itertools.count()`, every entry's second tuple field is
      strictly unique—guaranteeing FIFO tie-breaking for equal priorities and ensuring
      Python NEVER attempts `<` comparisons on `DispatchJob` or `job.payload` (`dict`).
    - `_recent_audit`: Bounded `deque(maxlen=audit_window)` ring buffer retaining the most
      recent dispatched `job_id`s with strict worst-case O(1) auto-eviction of old entries.
    """

    def __init__(self, audit_window: int = 4) -> None:
        if audit_window <= 0:
            raise ValueError("audit_window must be positive")
        self._heap: list[tuple[int, int, DispatchJob]] = []
        self._counter = itertools.count()
        self._recent_audit: deque[str] = deque(maxlen=audit_window)

    def submit(self, job: DispatchJob) -> None:
        """Enqueue a job in O(log N) time with tie-safe FIFO sequence ordering."""
        heapq.heappush(self._heap, (job.priority, next(self._counter), job))

    def dispatch_next(self) -> DispatchJob:
        """Pop highest-priority job in O(log N) time and record in O(1) ring buffer."""
        if not self._heap:
            raise LookupError("No pending jobs to dispatch")
        _, _, job = heapq.heappop(self._heap)
        self._recent_audit.append(job.job_id)  # Auto-evicts oldest when at maxlen
        return job

    def recent_history(self) -> list[str]:
        """Return snapshot of the bounded O(1) audit ring buffer (oldest -> newest)."""
        return list(self._recent_audit)

    def __len__(self) -> int:
        return len(self._heap)


def demo_priority_dispatcher() -> None:
    print("=== 1. PriorityDispatcher (`heapq` + `itertools.count` + `deque(maxlen=...)`) ===")

    dispatcher = PriorityDispatcher(audit_window=3)
    jobs = [
        DispatchJob("batch-embed-1", priority=20, payload={"tokens": 4096}),
        DispatchJob("webhook-retry-1", priority=10, payload={"url": "https://a.internal"}),
        DispatchJob("fraud-alert-1", priority=1, payload={"txn_id": "tx-900"}),
        DispatchJob("webhook-retry-2", priority=10, payload={"url": "https://b.internal"}),
        DispatchJob("fraud-alert-2", priority=1, payload={"txn_id": "tx-901"}),
    ]
    for job in jobs:
        dispatcher.submit(job)

    dispatched_ids = [dispatcher.dispatch_next().job_id for _ in range(len(dispatcher))]

    # Equal priorities (1 and 10) dispatch in exact FIFO submission order,
    # and the maxlen=3 deque retains only the last 3 dispatched job IDs.
    assert dispatched_ids == [
        "fraud-alert-1",
        "fraud-alert-2",
        "webhook-retry-1",
        "webhook-retry-2",
        "batch-embed-1",
    ]
    assert dispatcher.recent_history() == [
        "webhook-retry-1",
        "webhook-retry-2",
        "batch-embed-1",
    ]
    print(f"  Dispatched order (strict priority + FIFO ties): {dispatched_ids}")
    print(f"  Bounded deque(maxlen=3) audit ring buffer:      {dispatcher.recent_history()}\n")


def demo_heapq_tie_breaker_trap() -> None:
    print("=== 2. FAANG Trap: `heapq` Tuple Tie-Breaker `TypeError` ===")

    # Naive `(priority, dict_payload)` works ONLY while priorities never collide!
    naive_heap: list[tuple[int, dict[str, str]]] = []
    heapq.heappush(naive_heap, (1, {"task": "alpha"}))
    heapq.heappush(naive_heap, (2, {"task": "beta"}))  # Succeeds: 1 < 2 short-circuits

    caught_error: str | None = None
    try:
        # Priority tie (1 == 1) forces Python to evaluate `{"task": "gamma"} < {"task": "alpha"}`
        heapq.heappush(naive_heap, (1, {"task": "gamma"}))
    except TypeError as exc:
        caught_error = str(exc)

    assert caught_error is not None and "'<' not supported" in caught_error

    # Production fix: `(priority, next(seq), dict_payload)` never compares index [2]
    seq = itertools.count()
    safe_heap: list[tuple[int, int, dict[str, str]]] = []
    for prio, name in [(1, "alpha"), (2, "beta"), (1, "gamma")]:
        heapq.heappush(safe_heap, (prio, next(seq), {"task": name}))

    popped = [heapq.heappop(safe_heap)[2]["task"] for _ in range(len(safe_heap))]
    assert popped == ["alpha", "gamma", "beta"]
    print(f"  Naive `(priority, dict)` crashed on tie with: TypeError({caught_error!r})")
    print(f"  Safe  `(priority, count, dict)` order:       {popped}\n")


def demo_defaultdict_read_mutation_trap() -> None:
    print("=== 3. FAANG Trap: `defaultdict` Read-Mutation Memory Leak ===")

    leaky_quotas: defaultdict[str, int] = defaultdict(int)
    leaky_quotas["trusted-client"] = 3

    # Naive read check `leaky_quotas[ip] >= 5` silently inserts 0 for every missing IP!
    initial_len = len(leaky_quotas)
    initial_bytes = sys.getsizeof(leaky_quotas)
    for idx in range(10_000):
        _is_blocked = leaky_quotas[f"scanner-ip-{idx}"] >= 5

    leaked_len = len(leaky_quotas)
    leaked_bytes = sys.getsizeof(leaky_quotas)
    assert initial_len == 1 and leaked_len == 10_001
    assert leaked_bytes > initial_bytes * 50

    # Also triggers RuntimeError if a missing key is read during iteration:
    iter_crash = False
    small_dd: defaultdict[str, int] = defaultdict(int, {"a": 1, "b": 2})
    try:
        for key in small_dd:
            _ = small_dd[f"missing-{key}"]  # Mutates dict mid-iteration!
    except RuntimeError:
        iter_crash = True
    assert iter_crash is True

    # Production Fix A: `.get(key, 0)` on defaultdict does NOT invoke `__missing__`
    safe_quotas: defaultdict[str, int] = defaultdict(int, {"trusted-client": 3})
    for idx in range(10_000):
        _is_blocked = safe_quotas.get(f"scanner-ip-{idx}", 0) >= 5
    assert len(safe_quotas) == 1

    # Production Fix B: `Counter.__missing__` returns 0 WITHOUT inserting the missing key!
    safe_counter: Counter[str] = Counter({"trusted-client": 3})
    for idx in range(10_000):
        _is_blocked = safe_counter[f"scanner-ip-{idx}"] >= 5
    assert len(safe_counter) == 1

    print(
        f"  Leaky defaultdict[miss] grew from {initial_len} key ({initial_bytes} B) "
        f"to {leaked_len:,} keys ({leaked_bytes:,} B) + raised RuntimeError mid-iteration!"
    )
    print(
        f"  Safe `.get(miss, 0)` len={len(safe_quotas)} and `Counter[miss]` len={len(safe_counter)} "
        "(zero phantom entries allocated).\n"
    )


def demo_counter_most_common_vs_heapq_nlargest() -> None:
    print("=== 4. `Counter.most_common(k)` vs `heapq.nlargest(k)` vs Full `sorted()` ===")

    # Simulate an ML subword tokenizer frequency table with U = 80,000 unique tokens,
    # asking only for the top k = 10 highest-frequency merge candidates.
    unique_tokens = 80_000
    k = 10
    freqs = {f"tok_{i}": ((i * 7919) % 50_000) + (1_000_000 if i in (42, 777, 9001) else 0) for i in range(unique_tokens)}
    vocab_counter = Counter(freqs)

    t0 = time.perf_counter()
    top_full_sort = sorted(vocab_counter.items(), key=itemgetter(1), reverse=True)[:k]
    full_sort_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    top_most_common = vocab_counter.most_common(k)
    most_common_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    top_nlargest = heapq.nlargest(k, vocab_counter.items(), key=itemgetter(1))
    nlargest_ms = (time.perf_counter() - t2) * 1000

    # `Counter.most_common(k)` delegates directly to `heapq.nlargest(k, self.items(), key=itemgetter(1))`
    assert top_most_common == top_nlargest == top_full_sort
    assert [tok for tok, _ in top_most_common[:3]] == ["tok_9001", "tok_777", "tok_42"] or {
        tok for tok, _ in top_most_common[:3]
    } == {"tok_42", "tok_777", "tok_9001"}

    print(f"  Top-3 tokens out of {unique_tokens:,}: {top_most_common[:3]}")
    print(
        f"  Timings (U={unique_tokens:,}, k={k}): "
        f"full sorted()[:k]={full_sort_ms:.2f} ms | "
        f"Counter.most_common(k)={most_common_ms:.2f} ms | "
        f"heapq.nlargest(k)={nlargest_ms:.2f} ms"
    )


def main() -> None:
    demo_priority_dispatcher()
    demo_heapq_tie_breaker_trap()
    demo_defaultdict_read_mutation_trap()
    demo_counter_most_common_vs_heapq_nlargest()


if __name__ == "__main__":
    main()
