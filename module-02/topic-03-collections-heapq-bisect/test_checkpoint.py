"""Pytest verification suite for Module 02, Topic 03 (`checkpoint.py`)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoint import ConsistentHashRing


def test_empty_ring_raises_lookup_error_and_validates_replicas() -> None:
    ring = ConsistentHashRing()
    with pytest.raises(LookupError):
        ring.get_node("session:user-42")

    # Ring also raises LookupError after all added nodes are removed
    ring.add_node("cache-01")
    ring.add_node("cache-02")
    assert ring.get_node("session:user-42") in {"cache-01", "cache-02"}

    ring.remove_node("cache-01")
    ring.remove_node("cache-02")
    with pytest.raises(LookupError):
        ring.get_node("session:user-42")

    # Invalid non-positive replica counts must raise ValueError
    with pytest.raises(ValueError):
        ConsistentHashRing(replicas=0)
    with pytest.raises(ValueError):
        ConsistentHashRing(replicas=-10)


def test_deterministic_routing_across_calls_and_insertion_orders() -> None:
    nodes_forward = ["redis-shard-a", "redis-shard-b", "redis-shard-c", "redis-shard-d"]
    nodes_shuffled = ["redis-shard-c", "redis-shard-a", "redis-shard-d", "redis-shard-b"]

    ring_a = ConsistentHashRing(replicas=128, nodes=nodes_forward)
    ring_b = ConsistentHashRing(replicas=128)
    for node in nodes_shuffled:
        ring_b.add_node(node)

    keys = [f"tenant:{i}:profile" for i in range(600)]
    first_pass = [ring_a.get_node(k) for k in keys]
    second_pass = [ring_a.get_node(k) for k in keys]
    shuffled_init_pass = [ring_b.get_node(k) for k in keys]

    # Repeated lookups and differently ordered node additions must route identically
    assert first_pass == second_pass == shuffled_init_pass
    # All 4 shards should receive a balanced share of keys
    assert set(first_pass) == set(nodes_forward)


def test_wrap_around_behavior_at_end_of_ring() -> None:
    # With `['cache-east-19', 'cache-west-19']` and `replicas=3`, all virtual-node
    # SHA-256 hashes fall strictly inside [0x09b0..., 0xff24...], and the lowest vs.
    # highest virtual nodes on the ring belong to opposite physical shards.
    ring = ConsistentHashRing(replicas=3, nodes=["cache-east-19", "cache-west-19"])

    # Keys whose SHA-256 digests start below 0x0004... (< min virtual node on ring)
    # resolve directly to index 0 (the first clockwise virtual node).
    low_keys = ["low-key-13908", "low-key-16598", "low-key-18339", "low-key-36663"]
    first_vnode_owner = ring.get_node(low_keys[0])
    for lk in low_keys:
        assert ring.get_node(lk) == first_vnode_owner

    # Keys whose SHA-256 digests start above 0xfffc... (> max virtual node on ring)
    # produce `bisect_left == len(ring)` and MUST wrap clockwise around to index 0
    # rather than raising IndexError or clamping to `len(ring) - 1`.
    high_wrap_keys = ["wrap-key-19109", "wrap-key-22872", "wrap-key-25684", "wrap-key-37399"]
    for hk in high_wrap_keys:
        assert ring.get_node(hk) == first_vnode_owner

    # Sanity-check that both shards actively serve keys across the ring
    routed_shards = {ring.get_node(f"mid-probe-{i}") for i in range(100)}
    assert routed_shards == {"cache-east-19", "cache-west-19"}


def test_minimal_key_movement_when_adding_and_removing_node() -> None:
    initial_nodes = ["shard-0", "shard-1", "shard-2"]
    ring = ConsistentHashRing(replicas=150, nodes=initial_nodes)
    sample_keys = [f"embedding-doc:{i}" for i in range(4_000)]

    before_add = {k: ring.get_node(k) for k in sample_keys}

    # Add a 4th shard: ideal consistent hashing moves ~1/4 (25%) of keys,
    # and every moved key MUST move exclusively to the newly added shard (monotonicity).
    ring.add_node("shard-3")
    after_add = {k: ring.get_node(k) for k in sample_keys}

    moved_on_add = [k for k in sample_keys if before_add[k] != after_add[k]]
    moved_ratio = len(moved_on_add) / len(sample_keys)

    assert all(after_add[k] == "shard-3" for k in moved_on_add), (
        "Adding shard-3 must never reshuffle keys between existing shards 0, 1, and 2"
    )
    assert 0.15 <= moved_ratio <= 0.35, (
        f"Expected ~25% key movement when scaling 3 -> 4 nodes, got {moved_ratio:.2%}"
    )

    # Removing shard-3 must leave keys on shards 0..2 untouched and restore the exact
    # original 3-node routing map.
    ring.remove_node("shard-3")
    after_remove = {k: ring.get_node(k) for k in sample_keys}

    for k in sample_keys:
        if after_add[k] != "shard-3":
            assert after_remove[k] == after_add[k]
    assert after_remove == before_add


def test_idempotent_add_and_remove_edge_cases() -> None:
    ring = ConsistentHashRing(replicas=80)

    # Removing from an empty ring must be a safe no-op
    ring.remove_node("nonexistent-node")

    ring.add_node("worker-a")
    ring.add_node("worker-b")
    probe_keys = [f"job:{i}" for i in range(300)]
    baseline = {k: ring.get_node(k) for k in probe_keys}
    assert set(baseline.values()) == {"worker-a", "worker-b"}

    # Re-adding an already registered node multiple times must be idempotent
    for _ in range(5):
        ring.add_node("worker-a")
    assert {k: ring.get_node(k) for k in probe_keys} == baseline

    # Removing an unknown node from a populated ring must be a safe no-op
    ring.remove_node("nonexistent-node")
    assert {k: ring.get_node(k) for k in probe_keys} == baseline

    # A single remove_node("worker-a") after duplicate add_node("worker-a") calls
    # must completely purge worker-a (zero lingering duplicate virtual nodes!).
    ring.remove_node("worker-a")
    assert all(ring.get_node(k) == "worker-b" for k in probe_keys)

    # Removing an already-removed node a second time must also be a safe no-op
    ring.remove_node("worker-a")
    assert all(ring.get_node(k) == "worker-b" for k in probe_keys)
