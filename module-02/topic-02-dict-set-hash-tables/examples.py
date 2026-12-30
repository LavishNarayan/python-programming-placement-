"""Module 02, Topic 02 runnable demonstrations:
`dict` & `set` Compact Hash Tables, Open Addressing & Hash Collisions.
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
import time


@dataclass(frozen=True, slots=True)
class RouteKey:
    """Immutable, hashable composite route key with normalized method and path."""

    method: str
    path: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", self.method.strip().upper())
        object.__setattr__(self, "path", self.path.strip().lower())


def demo_compact_dict_resize_growth() -> None:
    print("=== 1. CPython Compact dict Memory Growth & 2/3 Resize Thresholds ===")

    d: dict[int, int] = {}
    empty_bytes = sys.getsizeof(d)
    prev_bytes = empty_bytes
    resize_events: list[tuple[int, int, int]] = []

    for i in range(1, 65):
        d[i] = i
        curr_bytes = sys.getsizeof(d)
        if curr_bytes != prev_bytes:
            resize_events.append((i, prev_bytes, curr_bytes))
            prev_bytes = curr_bytes

    for inserted_count, old_size, new_size in resize_events:
        print(
            f"  Key #{inserted_count:02d} inserted -> sys.getsizeof grew "
            f"{old_size:4d} B -> {new_size:4d} B"
        )

    # CPython compact dict capacities: 0 -> 8 (usable 5) -> 16 (usable 10)
    # -> 32 (usable 21) -> 64 (usable 42) -> 128 (usable 85).
    # Resizes occur upon inserting key #1, #6, #11, #22, and #43.
    trigger_counts = [event[0] for event in resize_events]
    assert trigger_counts == [1, 6, 11, 22, 43], f"Unexpected resize steps: {trigger_counts}"

    # Deleting entries leaves DKIX_DUMMY tombstones without shrinking in place,
    # while strict insertion order of surviving keys is preserved.
    size_before_deletes = sys.getsizeof(d)
    for k in range(1, 50):
        del d[k]
    assert sys.getsizeof(d) == size_before_deletes
    assert list(d.keys()) == list(range(50, 65))
    print(
        f"  Verified: empty={empty_bytes} B, resize triggers={trigger_counts}, "
        f"tombstone retention kept {size_before_deletes} B with insertion order intact.\n"
    )


def demo_numeric_boolean_key_collision() -> None:
    print("=== 2. Numeric / Boolean Key Collision: {1: 'a', True: 'b', 1.0: 'c'} ===")

    assert 1 == True == 1.0  # noqa: E712
    assert hash(1) == hash(True) == hash(1.0) == 1

    colliding = {1: "a", True: "b", 1.0: "c"}
    only_key = next(iter(colliding.keys()))
    assert len(colliding) == 1
    assert colliding == {1: "c"}
    assert only_key == 1 and type(only_key) is int
    assert colliding[1] == colliding[True] == colliding[1.0] == "c"

    # Reversing insertion order keeps `True` (bool) as the surviving key object!
    bool_first = {True: "initial", 1: "overwritten"}
    surviving_key = next(iter(bool_first.keys()))
    assert type(surviving_key) is bool and bool_first[1] == "overwritten"

    # CPython C-level tp_hash reserves -1 as error sentinel, remapping hash(-1) -> -2
    assert hash(-1) == hash(-2) == -2
    print(
        f"  Verified: {{1: 'a', True: 'b', 1.0: 'c'}} -> {colliding!r} "
        f"(key type={type(only_key).__name__}); hash(-1)==hash(-2)=={hash(-1)}.\n"
    )


def demo_naive_quadratic_vs_routekey_linear_aggregation() -> None:
    print("=== 3. Naive O(N^2) List Scan vs. RouteKey O(N) Hash Aggregation ===")

    # Generate 4,000 HTTP log events across 2,000 distinct routes with mixed casing
    methods = ("get", "GET", "Post", "POST")
    traffic: list[tuple[str, str]] = [
        (methods[i % len(methods)], f"/v1/items/{i % 2_000}" if i % 2 == 0 else f"/V1/ITEMS/{i % 2_000}")
        for i in range(4_000)
    ]

    # Naive implementation: O(N * U) linear scan over list of ((method, path), count)
    def aggregate_routes_naive(
        events: list[tuple[str, str]],
    ) -> dict[tuple[str, str], int]:
        buckets: list[tuple[tuple[str, str], int]] = []
        for method, path in events:
            norm = (method.strip().upper(), path.strip().lower())
            for idx, (existing, count) in enumerate(buckets):
                if existing == norm:
                    buckets[idx] = (existing, count + 1)
                    break
            else:
                buckets.append((norm, 1))
        return dict(buckets)

    # Production-grade implementation: O(N) single-pass compact-dict hash aggregation
    def aggregate_routes_production(
        events: list[tuple[str, str]],
    ) -> dict[RouteKey, int]:
        counts: dict[RouteKey, int] = {}
        for method, path in events:
            key = RouteKey(method, path)
            counts[key] = counts.get(key, 0) + 1
        return counts

    t0 = time.perf_counter()
    naive_counts = aggregate_routes_naive(traffic)
    naive_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    prod_counts = aggregate_routes_production(traffic)
    prod_ms = (time.perf_counter() - t1) * 1000.0

    assert len(prod_counts) == len(naive_counts) == 2_000
    assert {(rk.method, rk.path): c for rk, c in prod_counts.items()} == naive_counts
    assert all(c == 2 for c in prod_counts.values())
    print(
        f"  Verified 2,000 unique routes across 4,000 requests: "
        f"naive O(N^2)={naive_ms:.2f} ms vs RouteKey O(N)={prod_ms:.2f} ms.\n"
    )


def demo_eq_unhashable_trap_and_immutable_fix() -> None:
    print("=== 4. Defining __eq__ Disables __hash__ Trap & Immutable Fix ===")

    # Trap A: Defining __eq__ without __hash__ sets __hash__ = None
    class UnhashableRoute:
        def __init__(self, method: str, path: str) -> None:
            self.method = method
            self.path = path

        def __eq__(self, other: object) -> bool:
            if not isinstance(other, UnhashableRoute):
                return NotImplemented
            return (
                self.method.casefold() == other.method.casefold()
                and self.path.casefold() == other.path.casefold()
            )

    assert UnhashableRoute.__hash__ is None
    caught_unhashable = False
    try:
        _ = {UnhashableRoute("GET", "/health")}
    except TypeError as exc:
        caught_unhashable = "unhashable type" in str(exc)
    assert caught_unhashable

    # Trap B: Mutating a hash-participating attribute strands the entry in the wrong bucket!
    class MutableBrokenRoute:
        def __init__(self, path: str) -> None:
            self.path = path

        def __eq__(self, other: object) -> bool:
            return isinstance(other, MutableBrokenRoute) and self.path == other.path

        def __hash__(self) -> int:
            return hash(self.path)

    broken = MutableBrokenRoute("/v1/predict")
    live_set = {broken}
    assert broken in live_set
    broken.path = "/v2/predict"  # Mutates hash while stored inside `live_set`!
    assert broken not in live_set  # Probes new hash bucket -> misses stranded entry!
    assert list(live_set) == [broken]  # Yet the object is still physically inside!

    # Production Fix: Immutable object whose __hash__ matches case-insensitive __eq__
    class SafeImmutableRoute:
        __slots__ = ("_method", "_path")

        def __init__(self, method: str, path: str) -> None:
            self._method = method
            self._path = path

        @property
        def method(self) -> str:
            return self._method

        @property
        def path(self) -> str:
            return self._path

        def _normalized(self) -> tuple[str, str]:
            return (self._method.casefold(), self._path.casefold())

        def __eq__(self, other: object) -> bool:
            if not isinstance(other, SafeImmutableRoute):
                return NotImplemented
            return self._normalized() == other._normalized()

        def __hash__(self) -> int:
            return hash(self._normalized())

    r1 = SafeImmutableRoute("Get", "/V1/Embeddings")
    r2 = SafeImmutableRoute("GET", "/v1/embeddings")
    assert r1 == r2 and hash(r1) == hash(r2)
    assert len({r1, r2}) == 1
    print(
        "  Verified: UnhashableRoute.__hash__ is None (TypeError caught), "
        "mutable key bucket corruption demonstrated, and SafeImmutableRoute contract holds."
    )


if __name__ == "__main__":
    demo_compact_dict_resize_growth()
    demo_numeric_boolean_key_collision()
    demo_naive_quadratic_vs_routekey_linear_aggregation()
    demo_eq_unhashable_trap_and_immutable_fix()
    print("\nAll Module 02, Topic 02 demonstrations succeeded.")
