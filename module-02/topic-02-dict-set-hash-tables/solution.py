"""Day 5 reference solution: compact open-addressing hash map & collision diagnostics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator
from dataclasses import dataclass
from typing import cast

DEFAULT_MIN_CAPACITY: int = 8
PERTURB_SHIFT: int = 5
EMPTY_SLOT: int = -1
DUMMY_SLOT: int = -2
_MASK64: int = (1 << 64) - 1


def _next_power_of_two(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _usable_fraction(capacity: int) -> int:
    return (capacity * 2) // 3


def _is_valid_power_of_two(value: int, *, minimum: int) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum
        and (value & (value - 1)) == 0
    )


@dataclass(slots=True)
class _Entry[K, V]:
    hash_value: int
    key: K
    value: V


@dataclass(frozen=True, slots=True)
class HashTableStats:
    """Diagnostic snapshot of a CompactHashMap's internal layout and probing."""

    size: int
    tombstones: int
    capacity: int
    entries_length: int
    load_factor: float
    live_load_factor: float
    total_probes: int
    total_resizes: int


@dataclass(frozen=True, slots=True)
class CollisionReport:
    """Hash distribution and HashDoS risk metrics for a collection of keys."""

    total_keys: int
    unique_keys: int
    distinct_hashes: int
    bucket_count: int
    max_bucket_depth: int
    collision_count: int
    collision_rate: float
    is_high_risk: bool


class CompactHashMap[K, V]:
    """Compact insertion-ordered hash table modeled on CPython 3.6+ dict internals.

    Uses a split representation:
    - `_indices`: power-of-2 table storing EMPTY_SLOT (-1), DUMMY_SLOT (-2),
      or a non-negative index into `_entries`.
    - `_entries`: dense insertion-ordered array where deletions become None.
    """

    def __init__(
        self,
        *,
        hash_fn: Callable[[K], int] | None = None,
        min_capacity: int = DEFAULT_MIN_CAPACITY,
    ) -> None:
        if not _is_valid_power_of_two(min_capacity, minimum=DEFAULT_MIN_CAPACITY):
            raise ValueError(
                f"min_capacity must be a power of 2 >= {DEFAULT_MIN_CAPACITY}, got {min_capacity}"
            )
        self._hash_fn: Callable[[K], int] = hash if hash_fn is None else hash_fn
        self._min_capacity: int = min_capacity
        self._indices: list[int] = [EMPTY_SLOT] * min_capacity
        self._entries: list[_Entry[K, V] | None] = []
        self._size: int = 0
        self._tombstones: int = 0
        self._total_probes: int = 0
        self._total_resizes: int = 0
        self._version: int = 0

    def _find_slot(
        self,
        key: K,
        raw_hash: int,
        *,
        count_probes: bool = True,
    ) -> tuple[bool, int, int]:
        """Probe for key using CPython's unsigned perturbation schedule.

        Returns (found, matched_or_empty_slot, first_dummy_slot).
        """
        indices = self._indices
        entries = self._entries
        mask = len(indices) - 1
        # Mask to unsigned 64-bit so negative hashes shift logically, not infinitely.
        perturb = raw_hash & _MASK64
        slot = perturb & mask
        first_dummy = -1

        while True:
            if count_probes:
                self._total_probes += 1
            entry_idx = indices[slot]
            if entry_idx == EMPTY_SLOT:
                return False, slot, first_dummy
            if entry_idx == DUMMY_SLOT:
                if first_dummy == -1:
                    first_dummy = slot
            else:
                entry = entries[entry_idx]
                if (
                    entry is not None
                    and entry.hash_value == raw_hash
                    and (entry.key is key or entry.key == key)
                ):
                    return True, slot, first_dummy
            perturb >>= PERTURB_SHIFT
            slot = (slot * 5 + perturb + 1) & mask

    def _rebuild(self, new_capacity: int) -> None:
        new_indices = [EMPTY_SLOT] * new_capacity
        new_entries: list[_Entry[K, V] | None] = []
        mask = new_capacity - 1

        for entry in self._entries:
            if entry is None:
                continue
            perturb = entry.hash_value & _MASK64
            slot = perturb & mask
            while new_indices[slot] != EMPTY_SLOT:
                perturb >>= PERTURB_SHIFT
                slot = (slot * 5 + perturb + 1) & mask
            new_indices[slot] = len(new_entries)
            new_entries.append(entry)

        self._indices = new_indices
        self._entries = new_entries
        self._tombstones = 0
        self._total_resizes += 1
        self._version += 1

    def _target_capacity(self) -> int:
        return max(self._min_capacity, _next_power_of_two(max(1, self._size * 3)))

    def set(self, key: K, value: V) -> None:
        """Insert a new key-value pair or update an existing key's value in place."""
        raw_hash = self._hash_fn(key)
        found, empty_slot, first_dummy = self._find_slot(key, raw_hash)
        if found:
            entry_idx = self._indices[empty_slot]
            entry = self._entries[entry_idx]
            assert entry is not None
            entry.value = value
            return

        capacity = len(self._indices)
        usable = _usable_fraction(capacity)
        needs_resize = (
            first_dummy == -1 and (self._size + self._tombstones + 1) > usable
        ) or len(self._entries) >= capacity
        if needs_resize:
            self._rebuild(self._target_capacity())
            _, empty_slot, first_dummy = self._find_slot(
                key, raw_hash, count_probes=False
            )

        entry_idx = len(self._entries)
        self._entries.append(_Entry(hash_value=raw_hash, key=key, value=value))
        if first_dummy != -1:
            self._indices[first_dummy] = entry_idx
            self._tombstones -= 1
        else:
            self._indices[empty_slot] = entry_idx
        self._size += 1
        self._version += 1

    def get(self, key: K, default: V | None = None) -> V | None:
        """Return the value associated with key, or default if not present."""
        raw_hash = self._hash_fn(key)
        found, slot, _ = self._find_slot(key, raw_hash)
        if not found:
            return default
        entry = self._entries[self._indices[slot]]
        assert entry is not None
        return entry.value

    def delete(self, key: K) -> V:
        """Remove key and return its value, raising KeyError(key) if absent."""
        raw_hash = self._hash_fn(key)
        found, slot, _ = self._find_slot(key, raw_hash)
        if not found:
            raise KeyError(key)
        entry_idx = self._indices[slot]
        entry = self._entries[entry_idx]
        assert entry is not None
        removed_value = entry.value
        self._indices[slot] = DUMMY_SLOT
        self._entries[entry_idx] = None
        self._size -= 1
        self._tombstones += 1
        self._version += 1
        return removed_value

    def compact(self) -> None:
        """Rebuild the table to purge tombstones and right-size capacity."""
        target = self._target_capacity()
        if (
            self._tombstones == 0
            and len(self._entries) == self._size
            and len(self._indices) == target
        ):
            return
        self._rebuild(target)

    def items(self) -> Iterator[tuple[K, V]]:
        """Yield (key, value) pairs in insertion order."""
        expected_version = self._version
        for entry in self._entries:
            if self._version != expected_version:
                raise RuntimeError("CompactHashMap changed size during iteration")
            if entry is not None:
                yield (entry.key, entry.value)
        if self._version != expected_version:
            raise RuntimeError("CompactHashMap changed size during iteration")

    def keys(self) -> Iterator[K]:
        """Yield keys in insertion order with fail-fast mutation checks."""
        for k, _ in self.items():
            yield k

    def values(self) -> Iterator[V]:
        """Yield values in insertion order with fail-fast mutation checks."""
        for _, v in self.items():
            yield v

    def stats(self) -> HashTableStats:
        """Return current structural and probe statistics."""
        capacity = len(self._indices)
        return HashTableStats(
            size=self._size,
            tombstones=self._tombstones,
            capacity=capacity,
            entries_length=len(self._entries),
            load_factor=(self._size + self._tombstones) / capacity,
            live_load_factor=self._size / capacity,
            total_probes=self._total_probes,
            total_resizes=self._total_resizes,
        )

    def __getitem__(self, key: K) -> V:
        raw_hash = self._hash_fn(key)
        found, slot, _ = self._find_slot(key, raw_hash)
        if not found:
            raise KeyError(key)
        entry = self._entries[self._indices[slot]]
        assert entry is not None
        return entry.value

    def __setitem__(self, key: K, value: V) -> None:
        self.set(key, value)

    def __delitem__(self, key: K) -> None:
        self.delete(key)

    def __contains__(self, key: object) -> bool:
        typed_key = cast(K, key)
        raw_hash = self._hash_fn(typed_key)
        found, _, _ = self._find_slot(typed_key, raw_hash)
        return found

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[K]:
        return self.keys()


def detect_hash_collision_risk(
    keys: Iterable[Hashable],
    *,
    hash_fn: Callable[[Hashable], int] | None = None,
    bucket_count: int | None = None,
) -> CollisionReport:
    """Analyze hash distribution and HashDoS collision risk for a key iterable."""
    if bucket_count is not None and not _is_valid_power_of_two(bucket_count, minimum=1):
        raise ValueError(
            f"bucket_count must be a positive power of 2, got {bucket_count}"
        )

    fn = hash if hash_fn is None else hash_fn
    total_keys = 0
    unique_list: list[Hashable] = []
    seen: set[Hashable] = set()
    for item in keys:
        total_keys += 1
        if item not in seen:
            seen.add(item)
            unique_list.append(item)

    unique_keys = len(unique_list)
    if bucket_count is None:
        needed = max(1, (unique_keys * 3 + 1) // 2)
        resolved_buckets = max(DEFAULT_MIN_CAPACITY, _next_power_of_two(needed))
    else:
        resolved_buckets = bucket_count

    if unique_keys == 0:
        return CollisionReport(
            total_keys=0,
            unique_keys=0,
            distinct_hashes=0,
            bucket_count=resolved_buckets,
            max_bucket_depth=0,
            collision_count=0,
            collision_rate=0.0,
            is_high_risk=False,
        )

    mask = resolved_buckets - 1
    bucket_counts: Counter[int] = Counter()
    distinct_hashes: set[int] = set()
    for item in unique_list:
        raw_hash = fn(item)
        distinct_hashes.add(raw_hash)
        bucket_counts[raw_hash & mask] += 1

    max_bucket_depth = max(bucket_counts.values())
    collision_count = unique_keys - len(bucket_counts)
    collision_rate = collision_count / unique_keys
    is_high_risk = max_bucket_depth >= 8 or (
        unique_keys >= 16 and collision_rate > 0.5
    )
    return CollisionReport(
        total_keys=total_keys,
        unique_keys=unique_keys,
        distinct_hashes=len(distinct_hashes),
        bucket_count=resolved_buckets,
        max_bucket_depth=max_bucket_depth,
        collision_count=collision_count,
        collision_rate=collision_rate,
        is_high_risk=is_high_risk,
    )


def dedupe_preserve_order[T](
    items: Iterable[T],
    *,
    key: Callable[[T], Hashable] | None = None,
) -> list[T]:
    """Deduplicate items in O(n) keeping the first occurrence in original order."""
    if key is None:
        return list(dict.fromkeys(items))  # type: ignore[arg-type]

    result: list[T] = []
    seen: set[Hashable] = set()
    for item in items:
        projection = key(item)
        if projection not in seen:
            seen.add(projection)
            result.append(item)
    return result
