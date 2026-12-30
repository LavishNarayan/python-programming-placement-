"""Pytest suite for Day 5: compact hash tables, open addressing, and collisions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import (
    DEFAULT_MIN_CAPACITY,
    DUMMY_SLOT,
    EMPTY_SLOT,
    PERTURB_SHIFT,
    CollisionReport,
    CompactHashMap,
    HashTableStats,
    dedupe_preserve_order,
    detect_hash_collision_risk,
)

import pytest


def test_constants_and_invalid_min_capacity() -> None:
    assert DEFAULT_MIN_CAPACITY == 8
    assert PERTURB_SHIFT == 5
    assert EMPTY_SLOT == -1
    assert DUMMY_SLOT == -2

    for bad in (0, -8, 4, 7, 10, 12, True, False):
        with pytest.raises(ValueError):
            CompactHashMap[str, int](min_capacity=bad)  # type: ignore[arg-type]


def test_basic_crud_and_missing_keys() -> None:
    m: CompactHashMap[str, int] = CompactHashMap()
    assert len(m) == 0
    assert "a" not in m
    assert m.get("a") is None
    assert m.get("a", -1) == -1

    with pytest.raises(KeyError):
        _ = m["a"]
    with pytest.raises(KeyError):
        m.delete("a")

    m["alpha"] = 1
    m.set("beta", 2)
    assert len(m) == 2
    assert "alpha" in m
    assert m["alpha"] == 1
    assert m.get("beta") == 2

    m["alpha"] = 99
    assert len(m) == 2
    assert m["alpha"] == 99

    assert m.delete("alpha") == 99
    assert len(m) == 1
    assert "alpha" not in m
    del m["beta"]
    assert len(m) == 0


def test_insertion_order_preserved_across_update_and_reinsert() -> None:
    m: CompactHashMap[str, int] = CompactHashMap()
    m["first"] = 1
    m["second"] = 2
    m["third"] = 3
    m["second"] = 20
    assert list(m.items()) == [("first", 1), ("second", 20), ("third", 3)]

    m.delete("second")
    assert list(m.items()) == [("first", 1), ("third", 3)]

    m["second"] = 200
    assert list(m.items()) == [("first", 1), ("third", 3), ("second", 200)]
    assert list(m.keys()) == ["first", "third", "second"]
    assert list(m.values()) == [1, 3, 200]
    assert list(m) == ["first", "third", "second"]


def test_key_preservation_for_equal_bool_int_float() -> None:
    m: CompactHashMap[object, str] = CompactHashMap()
    m[True] = "bool"
    m[1] = "int"
    m[1.0] = "float"

    assert len(m) == 1
    stored_key, stored_val = next(m.items())
    assert stored_key is True
    assert stored_val == "float"
    assert m[1] == "float"
    assert m[1.0] == "float"


def test_nan_identity_semantics() -> None:
    nan1 = float("nan")
    nan2 = float("nan")
    m: CompactHashMap[float, str] = CompactHashMap()
    m[nan1] = "one"
    assert m[nan1] == "one"
    assert nan2 not in m
    with pytest.raises(KeyError):
        _ = m[nan2]

    m[nan2] = "two"
    assert len(m) == 2
    assert m[nan1] == "one"
    assert m[nan2] == "two"


def test_negative_hashes_including_minus_one_and_minus_two() -> None:
    hash_map = {"k_neg1": -1, "k_neg2": -2, "k_huge_neg": -(1 << 120), "k_pos": 7}
    m: CompactHashMap[str, int] = CompactHashMap(hash_fn=lambda k: hash_map[k])
    for i, k in enumerate(hash_map):
        m[k] = i
    for i, k in enumerate(hash_map):
        assert m[k] == i
    assert m.delete("k_neg1") == 0
    assert m["k_neg2"] == 1
    assert m["k_huge_neg"] == 2


def test_collision_chain_tombstone_integrity_and_probe_math() -> None:
    # Force all keys into identical hash 42 to exercise perturbation chain & tombstones.
    # With capacity=8 (mask=7), perturb=42 traces slots: 2 -> 4 -> 5 -> 2 -> 3 -> 0.
    # Probe counts for k0..k4 are 1 + 2 + 3 + 5 + 6 == 17 (revisiting slot 2 once perturb drains to 0).
    m: CompactHashMap[str, int] = CompactHashMap(hash_fn=lambda _: 42)
    keys = [f"k{i}" for i in range(5)]  # Fits in capacity=8 (usable=5) without resize
    for i, k in enumerate(keys):
        m[k] = i

    st = m.stats()
    assert isinstance(st, HashTableStats)
    assert st.capacity == 8
    assert st.size == 5
    assert st.tombstones == 0
    assert st.total_resizes == 0
    assert st.total_probes == 17

    # Pure unperturbed LCG (hash=0, mask=7) visits 0->1->6->7->4 with zero revisits: 1+2+3+4+5 == 15.
    m_zero: CompactHashMap[str, int] = CompactHashMap(hash_fn=lambda _: 0)
    for i, k in enumerate(keys):
        m_zero[k] = i
    assert m_zero.stats().total_probes == 15

    # Delete head & middle of the colliding chain; tail keys must stay reachable.
    assert m.delete("k0") == 0
    assert m.delete("k2") == 2
    assert m.stats().tombstones == 2
    assert m["k1"] == 1
    assert m["k3"] == 3
    assert m["k4"] == 4

    # Re-insert colliding key: reuses a tombstone slot and appends to insertion order.
    m["k5"] = 5
    st_after = m.stats()
    assert st_after.tombstones == 1
    assert st_after.size == 4
    assert list(m.items()) == [("k1", 1), ("k3", 3), ("k4", 4), ("k5", 5)]


def test_automatic_resize_and_tombstone_purge() -> None:
    m: CompactHashMap[int, int] = CompactHashMap(min_capacity=8)
    for i in range(100):
        m[i] = i * 10
    st = m.stats()
    assert st.size == 100
    assert st.tombstones == 0
    assert st.total_resizes >= 1
    assert st.capacity >= 128
    assert st.load_factor <= (2 / 3) + 1e-9
    assert list(m.items()) == [(i, i * 10) for i in range(100)]


def test_churn_compaction_and_explicit_compact() -> None:
    m: CompactHashMap[int, int] = CompactHashMap(min_capacity=8)
    # Fresh empty table compact() is a no-op.
    m.compact()
    assert m.stats().total_resizes == 0

    # Insert/delete churn must keep entries_length bounded by capacity.
    for wave in range(30):
        base = wave * 4
        for i in range(4):
            m[base + i] = wave
        st = m.stats()
        assert st.entries_length <= st.capacity
        for i in range(4):
            del m[base + i]

    assert len(m) == 0
    m.compact()
    st_empty = m.stats()
    assert st_empty.capacity == 8
    assert st_empty.tombstones == 0
    assert st_empty.entries_length == 0
    assert st_empty.live_load_factor == 0.0

    # Shrink back from large capacity when mostly deleted.
    for i in range(200):
        m[i] = i
    assert m.stats().capacity >= 256
    for i in range(198):
        del m[i]
    m.compact()
    shrunk = m.stats()
    assert shrunk.size == 2
    assert shrunk.capacity == 8
    assert shrunk.tombstones == 0
    assert shrunk.entries_length == 2
    assert list(m.items()) == [(198, 198), (199, 199)]


def test_fail_fast_iteration_semantics() -> None:
    m: CompactHashMap[str, int] = CompactHashMap()
    m["a"] = 1
    m["b"] = 2
    m["c"] = 3

    # Updating an existing key's value during iteration is allowed.
    for k in m.keys():
        m[k] = m[k] * 10
    assert list(m.items()) == [("a", 10), ("b", 20), ("c", 30)]

    # Adding a key during iteration raises RuntimeError.
    with pytest.raises(RuntimeError):
        for k in m.keys():
            if k == "a":
                m["d"] = 40

    # Deleting a key during iteration raises RuntimeError.
    with pytest.raises(RuntimeError):
        for _, _ in m.items():
            del m["b"]

    # Compacting tombstones during iteration also fails fast.
    m["z"] = 99
    with pytest.raises(RuntimeError):
        for _ in m.values():
            m.compact()


def test_detect_hash_collision_risk() -> None:
    empty = detect_hash_collision_risk([])
    assert isinstance(empty, CollisionReport)
    assert empty.total_keys == 0
    assert empty.unique_keys == 0
    assert empty.bucket_count == DEFAULT_MIN_CAPACITY
    assert empty.collision_rate == 0.0
    assert empty.is_high_risk is False

    # Adversarial constant hash triggers high-risk alert even with duplicates.
    evil = detect_hash_collision_risk(
        ["a", "b", "c", "d", "e", "f", "g", "h", "a", "b"],
        hash_fn=lambda _: 99,
    )
    assert evil.total_keys == 10
    assert evil.unique_keys == 8
    assert evil.distinct_hashes == 1
    assert evil.max_bucket_depth == 8
    assert evil.collision_count == 7
    assert evil.collision_rate == pytest.approx(7 / 8)
    assert evil.is_high_risk is True

    # Healthy identity-hashed ints across explicit power-of-2 buckets have zero collisions.
    healthy = detect_hash_collision_risk(range(16), hash_fn=int, bucket_count=16)
    assert healthy.collision_count == 0
    assert healthy.max_bucket_depth == 1
    assert healthy.is_high_risk is False

    # Validation on bucket_count.
    for bad_buckets in (0, -4, 3, 10, True):
        with pytest.raises(ValueError):
            detect_hash_collision_risk(["a"], bucket_count=bad_buckets)  # type: ignore[arg-type]


def test_dedupe_preserve_order() -> None:
    assert dedupe_preserve_order([]) == []
    assert dedupe_preserve_order(["b", "a", "b", "c", "a", "d"]) == ["b", "a", "c", "d"]

    # Unhashable items require a hashable projection key.
    with pytest.raises(TypeError):
        dedupe_preserve_order([{"id": 1}, {"id": 1}])

    records = [
        {"id": 2, "name": "first-2"},
        {"id": 1, "name": "first-1"},
        {"id": 2, "name": "dup-2"},
        {"id": 3, "name": "first-3"},
    ]
    deduped = dedupe_preserve_order(records, key=lambda r: r["id"])
    assert deduped == [
        {"id": 2, "name": "first-2"},
        {"id": 1, "name": "first-1"},
        {"id": 3, "name": "first-3"},
    ]
    assert deduped[0] is records[0]
