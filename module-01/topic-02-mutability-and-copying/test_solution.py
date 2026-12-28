from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import (
    CyclicGraphNode,
    IsolatedCache,
    SharedBlob,
    clone_with_overrides,
    find_shared_mutable_paths,
    freeze_value,
)

import copy
import threading
from types import MappingProxyType
import pytest


def test_shared_blob_identity_and_defensive_init() -> None:
    raw = [0.1, 0.2, 0.3]
    blob = SharedBlob("emb-v1", raw)  # type: ignore[arg-type]
    raw.append(9.9)
    assert blob.blob_id == "emb-v1"
    assert blob.payload == (0.1, 0.2, 0.3)
    assert "emb-v1" in repr(blob)

    assert copy.copy(blob) is blob
    nested = {"weights": blob, "tags": ["a"]}
    cloned = copy.deepcopy(nested)
    assert cloned["weights"] is blob
    assert cloned["tags"] is not nested["tags"]

    with pytest.raises(ValueError):
        SharedBlob("", (1.0,))
    with pytest.raises(ValueError):
        SharedBlob(123, (1.0,))  # type: ignore[arg-type]
    with pytest.raises(AttributeError):
        blob.blob_id = "other"  # type: ignore[misc]


def test_cyclic_graph_node_defaults_and_copy_semantics() -> None:
    n1 = CyclicGraphNode("n1")
    n2 = CyclicGraphNode("n2")
    n1.metadata["k"] = "v"
    n1.neighbors.append(n2)
    assert n2.metadata == {}
    assert n2.neighbors == []

    ext_meta = {"nested": [1, 2]}
    ext_neighbors = [n2]
    n3 = CyclicGraphNode("n3", ext_meta, ext_neighbors)
    ext_meta["extra"] = 99
    ext_neighbors.append(n1)
    assert "extra" not in n3.metadata
    assert len(n3.neighbors) == 1

    shallow = copy.copy(n3)
    assert shallow is not n3
    assert shallow.metadata is n3.metadata
    assert shallow.neighbors is n3.neighbors
    assert "CyclicGraphNode" in repr(n3)


def test_cyclic_graph_node_deepcopy_preserves_cycles_and_dag_sharing() -> None:
    shared_meta = {"flags": ["canary"]}
    blob = SharedBlob("tok-v2", (1.0, 2.0))
    shared_meta["blob"] = blob  # type: ignore[assignment]

    a = CyclicGraphNode("a", metadata={"shared": shared_meta})
    b = CyclicGraphNode("b", metadata={"shared": shared_meta}, neighbors=[a])
    a.neighbors.append(b)
    a.neighbors.append(a)  # Self-loop.

    cloned_a = copy.deepcopy(a)
    cloned_b = cloned_a.neighbors[0]

    assert cloned_a is not a
    assert cloned_b is not b
    assert cloned_a.neighbors[1] is cloned_a
    assert cloned_b.neighbors[0] is cloned_a
    assert cloned_a.metadata["shared"] is not shared_meta
    assert cloned_a.metadata["shared"] is cloned_b.metadata["shared"]
    assert cloned_a.metadata["shared"]["blob"] is blob


def test_freeze_value_deep_immutability_and_source_isolation() -> None:
    blob = SharedBlob("w1", (0.5,))
    backing = {"inner": [1, 2]}
    source = {
        "nums": [1, 2, 3],
        "tuple_with_mutable": ([4, 5], {"k": bytearray(b"hi")}),
        "proxy": MappingProxyType(backing),
        "tags": {"alpha", "beta"},
        "blob": blob,
        "flag": True,
        "empty": None,
    }
    frozen = freeze_value(source)

    # Mutate every mutable layer in source afterwards.
    source["nums"].append(99)  # type: ignore[attr-defined]
    source["tuple_with_mutable"][0].append(99)  # type: ignore[index]
    source["tuple_with_mutable"][1]["k"].extend(b"!")  # type: ignore[index]
    backing["inner"].append(99)
    source["tags"].add("gamma")  # type: ignore[attr-defined]

    assert isinstance(frozen, MappingProxyType)
    assert frozen["nums"] == (1, 2, 3)
    assert frozen["tuple_with_mutable"] == ((4, 5), MappingProxyType({"k": b"hi"}))
    assert frozen["proxy"]["inner"] == (1, 2)
    assert frozen["tags"] == frozenset({"alpha", "beta"})
    assert frozen["blob"] is blob
    assert frozen["flag"] is True
    assert frozen["empty"] is None

    with pytest.raises(TypeError):
        frozen["nums"] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        frozen["proxy"]["new"] = 1


def test_freeze_value_diamond_dag_and_cycle_rejection() -> None:
    # Exponential DAG depth 30 must complete instantaneously thanks to memoization.
    node: list[object] = ["leaf"]
    for _ in range(30):
        node = [node, node]
    frozen_dag = freeze_value(node)
    assert isinstance(frozen_dag, tuple)
    assert frozen_dag[0] is frozen_dag[1]

    cyclic_list: list[object] = []
    cyclic_list.append(cyclic_list)
    with pytest.raises(ValueError):
        freeze_value(cyclic_list)

    cyclic_dict: dict[str, object] = {}
    cyclic_dict["self"] = cyclic_dict
    with pytest.raises(ValueError):
        freeze_value(cyclic_dict)

    with pytest.raises(TypeError):
        freeze_value(CyclicGraphNode("x"))

    with pytest.raises(TypeError):
        freeze_value(object())


def test_clone_with_overrides_merge_isolation_and_cycles() -> None:
    blob = SharedBlob("model-a", (0.1, 0.2))
    base = {
        "model": "base",
        "params": {"temp": 0.2, "stop": ["END"], "nested": {"a": 1, "b": 2}},
        "blob": blob,
    }
    shared_list = ["x", "y"]
    overrides = {
        "params": {"temp": 0.8, "stop": shared_list, "nested": {"b": 20, "c": 30}},
        "alias": shared_list,
    }

    merged = clone_with_overrides(base, overrides)
    assert merged["blob"] is blob
    assert merged["params"] == {
        "temp": 0.8,
        "stop": ["x", "y"],
        "nested": {"a": 1, "b": 20, "c": 30},
    }
    assert merged["params"]["stop"] is merged["alias"]
    assert merged["params"]["stop"] is not shared_list

    merged["params"]["stop"].append("z")
    shared_list.append("orig")
    assert base["params"]["stop"] == ["END"]  # type: ignore[index]
    assert shared_list == ["x", "y", "orig"]
    assert merged["params"]["stop"] == ["x", "y", "z"]

    # Replacing a dict with a scalar override works.
    assert clone_with_overrides({"a": {"x": 1}}, {"a": None}) == {"a": None}

    # Disjoint cyclic override preserves its self-cycle isolated from input.
    cyc_override: dict[str, object] = {}
    cyc_override["self"] = cyc_override
    cyc_disjoint = clone_with_overrides({"a": {"x": 1}}, cyc_override)
    assert cyc_disjoint["a"] == {"x": 1}
    assert cyc_disjoint["self"] is not cyc_override
    assert cyc_disjoint["self"]["self"] is cyc_disjoint["self"]

    # Overlapping cyclic override terminates cleanly, preserves base keys, and isolates input.
    cyc_result = clone_with_overrides({"self": {"k": 1}}, cyc_override)
    assert cyc_result["self"]["k"] == 1
    assert cyc_result["self"]["self"] is not cyc_override
    assert cyc_result["self"]["self"]["self"] is cyc_result["self"]["self"]

    with pytest.raises(TypeError):
        clone_with_overrides([], {})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        clone_with_overrides({}, [])  # type: ignore[arg-type]


def test_find_shared_mutable_paths() -> None:
    blob = SharedBlob("v1", (1.0,))
    shared_list = [1, 2]
    left = {
        "cfg": {"tags": shared_list, "buf": bytearray(b"ab")},
        "immutable": ("ok", 42, blob),
    }
    assert find_shared_mutable_paths(left, copy.deepcopy(left)) == []

    shallow = left.copy()
    assert find_shared_mutable_paths(left, shallow) == [
        "$.cfg",
        "$.cfg.buf",
        "$.cfg.tags",
    ]

    # Cross-path aliasing inside tuple and MappingProxyType wrappers.
    right = {
        "other": (MappingProxyType({"bad-key": shared_list}),),
        1: "int-key",
        "1": "str-key",
    }
    assert find_shared_mutable_paths(left, right) == ["$.other[0]['bad-key']"]

    # Root-level shared mutable list.
    assert find_shared_mutable_paths(shared_list, shared_list) == ["$"]

    # Immutable-only left short-circuits.
    assert find_shared_mutable_paths((1, "a", blob), (1, "a", blob)) == []

    # Cyclic graph shallow vs deep copy (neighbors[0] aliases g1 itself).
    g1 = CyclicGraphNode("root", metadata={"tags": ["a"]})
    g1.neighbors.append(g1)
    assert find_shared_mutable_paths(g1, copy.deepcopy(g1)) == []
    assert find_shared_mutable_paths(g1, copy.copy(g1)) == [
        "$.metadata",
        "$.metadata.tags",
        "$.neighbors",
        "$.neighbors[0]",
    ]


def test_isolated_cache_read_write_and_exception_safety() -> None:
    cache = IsolatedCache()
    blob = SharedBlob("tok", (1.0, 2.0))
    payload = {"roles": ["reader"], "blob": blob}

    assert len(cache) == 0
    assert "user:1" not in cache
    assert cache.get("user:1") is None
    sentinel = object()
    assert cache.get("user:1", sentinel) is sentinel

    cache.set("user:1", payload)
    payload["roles"].append("admin")  # type: ignore[attr-defined]
    assert len(cache) == 1
    assert "user:1" in cache

    fetched = cache.get("user:1")
    assert fetched["roles"] == ["reader"]
    assert fetched["blob"] is blob
    fetched["roles"].append("superuser")
    assert cache.get("user:1")["roles"] == ["reader"]

    ro_first = cache.get_readonly("user:1")
    ro_second = cache.get_readonly("user:1")
    assert ro_first is ro_second
    assert ro_first["roles"] == ("reader",)
    assert ro_first["blob"] is blob
    with pytest.raises(TypeError):
        ro_first["roles"] = ()

    # Cache None properly in get_readonly without recomputing or raising.
    cache.set("empty", None)
    assert cache.get_readonly("empty") is None

    # set() invalidates previously cached read-only view.
    cache.set("user:1", {"roles": ["owner"]})
    ro_updated = cache.get_readonly("user:1")
    assert ro_updated is not ro_first
    assert ro_updated["roles"] == ("owner",)

    # Strong exception safety: failing deepcopy preserves existing value.
    with pytest.raises(TypeError):
        cache.set("user:1", {"lock": threading.Lock()})
    assert cache.get("user:1")["roles"] == ["owner"]

    # Unsupported graph node can be stored/fetched, but cannot be frozen.
    graph = CyclicGraphNode("g")
    cache.set("graph", graph)
    assert isinstance(cache.get("graph"), CyclicGraphNode)
    with pytest.raises(TypeError):
        cache.get_readonly("graph")

    cache.delete("user:1")
    cache.delete("does-not-exist")  # Idempotent.
    assert "user:1" not in cache
    with pytest.raises(KeyError):
        cache.get_readonly("user:1")
