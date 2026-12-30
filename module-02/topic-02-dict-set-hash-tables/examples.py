"""Day 5 runnable examples: dict & set compact hash tables, probing, and collisions."""

from __future__ import annotations

from collections import defaultdict
import sys
import time


# ---------------------------------------------------------------------------
# 1. Deduplication: O(n^2) list scan vs O(n) compact dict.fromkeys
# ---------------------------------------------------------------------------

# Naive implementation
def dedupe_naive(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        if item not in out:
            out.append(item)
    return out


# Production-grade implementation
def dedupe_production(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def demo_deduplication() -> None:
    data = [f"user-{i % 1500}" for i in range(6000)]
    t0 = time.perf_counter()
    naive_res = dedupe_naive(data)
    naive_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    prod_res = dedupe_production(data)
    prod_ms = (time.perf_counter() - t1) * 1000

    assert naive_res == prod_res
    assert len(prod_res) == 1500
    print(f"[1] Dedupe (6k items): naive={naive_ms:.2f}ms vs dict.fromkeys={prod_ms:.2f}ms")


# ---------------------------------------------------------------------------
# 2. Deletion in open addressing: broken EMPTY reset vs DUMMY tombstone
# ---------------------------------------------------------------------------

EMPTY = -1
DUMMY = -2


# Naive implementation (BUG: clearing deleted slot truncates probe chain)
class NaiveLinearMap:
    def __init__(self, capacity: int = 8) -> None:
        self._keys: list[str | None] = [None] * capacity
        self._vals: list[int] = [0] * capacity
        self._slots: list[int] = [EMPTY] * capacity

    def _hash(self, key: str) -> int:
        # Force collisions for demonstration.
        return 3

    def put(self, key: str, value: int) -> None:
        idx = self._hash(key) % len(self._slots)
        while self._slots[idx] >= 0:
            idx = (idx + 1) % len(self._slots)
        self._keys[idx] = key
        self._vals[idx] = value
        self._slots[idx] = idx

    def delete(self, key: str) -> None:
        idx = self._hash(key) % len(self._slots)
        while self._slots[idx] != EMPTY:
            if self._keys[idx] == key:
                self._keys[idx] = None
                self._slots[idx] = EMPTY  # BUG!
                return
            idx = (idx + 1) % len(self._slots)

    def get(self, key: str) -> int | None:
        idx = self._hash(key) % len(self._slots)
        while self._slots[idx] != EMPTY:
            if self._keys[idx] == key:
                return self._vals[idx]
            idx = (idx + 1) % len(self._slots)
        return None


# Production-grade implementation (tombstones preserve the probe chain)
class TombstoneLinearMap:
    def __init__(self, capacity: int = 8) -> None:
        self._keys: list[str | None] = [None] * capacity
        self._vals: list[int] = [0] * capacity
        self._slots: list[int] = [EMPTY] * capacity

    def _hash(self, key: str) -> int:
        return 3

    def put(self, key: str, value: int) -> None:
        idx = self._hash(key) % len(self._slots)
        first_dummy = -1
        while self._slots[idx] != EMPTY:
            if self._slots[idx] == DUMMY and first_dummy == -1:
                first_dummy = idx
            elif self._keys[idx] == key:
                self._vals[idx] = value
                return
            idx = (idx + 1) % len(self._slots)
        target = first_dummy if first_dummy != -1 else idx
        self._keys[target] = key
        self._vals[target] = value
        self._slots[target] = target

    def delete(self, key: str) -> None:
        idx = self._hash(key) % len(self._slots)
        while self._slots[idx] != EMPTY:
            if self._slots[idx] >= 0 and self._keys[idx] == key:
                self._keys[idx] = None
                self._slots[idx] = DUMMY
                return
            idx = (idx + 1) % len(self._slots)

    def get(self, key: str) -> int | None:
        idx = self._hash(key) % len(self._slots)
        while self._slots[idx] != EMPTY:
            if self._slots[idx] >= 0 and self._keys[idx] == key:
                return self._vals[idx]
            idx = (idx + 1) % len(self._slots)
        return None


def demo_tombstones() -> None:
    naive = NaiveLinearMap()
    naive.put("a", 1)
    naive.put("b", 2)
    naive.delete("a")
    assert naive.get("b") is None  # Silently lost!

    prod = TombstoneLinearMap()
    prod.put("a", 1)
    prod.put("b", 2)
    prod.delete("a")
    assert prod.get("b") == 2  # Probe chain intact!
    print("[2] Tombstones: naive lost 'b' after deleting 'a'; tombstone map returned 2")


# ---------------------------------------------------------------------------
# 3. Memory retention after mass deletion vs compaction
# ---------------------------------------------------------------------------

def demo_memory_compaction() -> None:
    cache = {f"k{i}": i for i in range(50_000)}
    peak_bytes = sys.getsizeof(cache)
    for i in range(49_990):
        del cache[f"k{i}"]
    after_delete_bytes = sys.getsizeof(cache)
    compacted = dict(cache)
    compacted_bytes = sys.getsizeof(compacted)

    assert after_delete_bytes == peak_bytes
    assert compacted_bytes < after_delete_bytes // 100
    print(
        f"[3] Dict memory: peak={peak_bytes:,}B, after_delete={after_delete_bytes:,}B, "
        f"compacted={compacted_bytes:,}B"
    )


# ---------------------------------------------------------------------------
# 4. setdefault() eager allocation trap vs defaultdict
# ---------------------------------------------------------------------------

def demo_setdefault_trap() -> None:
    calls_naive = 0

    def make_list_naive() -> list[int]:
        nonlocal calls_naive
        calls_naive += 1
        return []

    # Naive implementation: evaluates factory on every iteration, even hits
    groups_naive: dict[str, list[int]] = {}
    for k in ["a", "b", "a", "a", "b", "a"]:
        groups_naive.setdefault(k, make_list_naive()).append(1)

    calls_prod = 0

    def make_list_prod() -> list[int]:
        nonlocal calls_prod
        calls_prod += 1
        return []

    # Production-grade implementation: allocates only on misses
    groups_prod: defaultdict[str, list[int]] = defaultdict(make_list_prod)
    for k in ["a", "b", "a", "a", "b", "a"]:
        groups_prod[k].append(1)

    assert calls_naive == 6
    assert calls_prod == 2
    assert groups_naive == dict(groups_prod)
    print(f"[4] Factory calls: setdefault={calls_naive} (wasted 4), defaultdict={calls_prod}")


# ---------------------------------------------------------------------------
# 5. Subtle CPython hash/equality/aliasing traps
# ---------------------------------------------------------------------------

def demo_cpython_traps() -> None:
    # Key preservation: True == 1 == 1.0, first key stays, value overwritten
    tricky: dict[object, str] = {True: "first", 1: "second", 1.0: "third"}
    assert len(tricky) == 1
    only_key = next(iter(tricky))
    assert only_key is True
    assert tricky[1.0] == "third"

    # hash(-1) remapped to -2 because -1 is CPython's C error sentinel
    assert hash(-1) == -2

    # NaN checks object identity (`is`) before `__eq__`
    nan1 = float("nan")
    nan2 = float("nan")
    nan_map = {nan1: "present"}
    assert nan_map[nan1] == "present"
    assert nan2 not in nan_map
    assert len({nan1, nan2}) == 2

    # Naive fromkeys aliasing vs safe comprehension
    aliased = dict.fromkeys(["a", "b"], [])
    aliased["a"].append(42)
    assert aliased["b"] == [42]  # BUG: shared list!

    isolated: dict[str, list[int]] = {k: [] for k in ["a", "b"]}
    isolated["a"].append(42)
    assert isolated["b"] == []
    print("[5] CPython traps verified: bool/int/float key, hash(-1)==-2, NaN identity, fromkeys aliasing")


# ---------------------------------------------------------------------------
# 6. Adversarial hash collision slowdown (O(n) vs O(n^2))
# ---------------------------------------------------------------------------

class CollidingKey:
    __slots__ = ("value",)

    def __init__(self, value: int) -> None:
        self.value = value

    def __hash__(self) -> int:
        return 42  # Constant hash forces full probe-chain scan

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CollidingKey) and self.value == other.value


def demo_collision_dos() -> None:
    n = 1500
    normal_keys = list(range(n))
    evil_keys = [CollidingKey(i) for i in range(n)]

    t0 = time.perf_counter()
    normal_dict = {k: k for k in normal_keys}
    normal_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    evil_dict = {k: i for i, k in enumerate(evil_keys)}
    evil_ms = (time.perf_counter() - t1) * 1000

    assert len(normal_dict) == len(evil_dict) == n
    assert evil_ms > normal_ms * 5
    print(f"[6] Collision DoS ({n} inserts): normal={normal_ms:.2f}ms vs constant-hash={evil_ms:.2f}ms")


if __name__ == "__main__":
    demo_deduplication()
    demo_tombstones()
    demo_memory_compaction()
    demo_setdefault_trap()
    demo_cpython_traps()
    demo_collision_dos()
    print("All Day 5 examples passed.")
