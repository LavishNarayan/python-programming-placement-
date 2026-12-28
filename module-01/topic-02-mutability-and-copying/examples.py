from __future__ import annotations

import copy
from dataclasses import dataclass, field
import time
from types import MappingProxyType
from typing import Any, Self


def demo_mutable_defaults_and_grid_aliasing() -> None:
    print("=== Demo 1: Mutable Default Arguments & Matrix Aliasing ===")

    # Naive implementation: default list is created once at def-time.
    def append_event_naive(event: str, buffer: list[str] = []) -> list[str]:
        buffer.append(event)
        return buffer

    first = append_event_naive("login")
    second = append_event_naive("logout")
    assert first is second and second == ["login", "logout"]

    # Production-grade implementation: None sentinel allocates a fresh list per call.
    def append_event_safe(event: str, buffer: list[str] | None = None) -> list[str]:
        target = [] if buffer is None else buffer
        target.append(event)
        return target

    safe_first = append_event_safe("login")
    safe_second = append_event_safe("logout")
    assert safe_first is not safe_second
    assert safe_first == ["login"] and safe_second == ["logout"]

    # Naive matrix: multiplies the same row list reference three times.
    naive_grid = [[0] * 3] * 3
    naive_grid[0][1] = 9
    assert naive_grid == [[0, 9, 0], [0, 9, 0], [0, 9, 0]]

    # Production-grade matrix: comprehension allocates distinct row lists.
    safe_grid = [[0] * 3 for _ in range(3)]
    safe_grid[0][1] = 9
    assert safe_grid == [[0, 9, 0], [0, 0, 0], [0, 0, 0]]
    print("  Passed: defaults and grid rows are properly isolated.")


def demo_shallow_vs_deep_config_copy() -> None:
    print("=== Demo 2: Shallow vs. Deep Copy Leak in Request Configs ===")

    base_cfg: dict[str, Any] = {
        "model": "llama-3-70b",
        "params": {"temperature": 0.2, "stop": ["END"]},
    }

    # Naive implementation: shallow copy shares nested dicts and lists.
    naive_req = base_cfg.copy()
    naive_req["params"]["stop"].append("STOP")
    assert "STOP" in base_cfg["params"]["stop"]  # Silent cross-request corruption!

    # Reset for clean production comparison.
    base_cfg["params"]["stop"].pop()

    # Production-grade implementation: deep copy isolates mutable state.
    safe_req = copy.deepcopy(base_cfg)
    safe_req["params"]["stop"].append("STOP")
    assert base_cfg["params"]["stop"] == ["END"]
    assert safe_req["params"]["stop"] == ["END", "STOP"]

    # Read-only view note: MappingProxyType blocks top-level writes only.
    proxy = MappingProxyType(base_cfg)
    try:
        proxy["model"] = "other"  # type: ignore[index]
        raise AssertionError("Expected TypeError")
    except TypeError:
        pass
    # Inner mutable list is STILL mutable through a shallow MappingProxyType!
    assert isinstance(proxy["params"]["stop"], list)
    print("  Passed: deep copy isolates nested request parameters.")


def demo_immutable_containers_and_tuple_trap() -> None:
    print("=== Demo 3: Shallow Immutability & The t[0] += [2] Bytecode Trap ===")

    @dataclass(frozen=True, slots=True)
    class FrozenEnvelope:
        tenant: str
        tags: list[str] = field(default_factory=list)

    env = FrozenEnvelope(tenant="acme", tags=["v1"])
    env.tags.append("mutated")  # frozen=True only stops attribute rebinding!
    assert env.tags == ["v1", "mutated"]

    # Infamous interview trap: tuple slot mutation + TypeError simultaneously.
    t: tuple[list[int]] = ([1],)
    raised = False
    try:
        t[0] += [2]  # type: ignore[operator]
    except TypeError:
        raised = True
    assert raised and t == ([1, 2],)

    # Production-grade: store immutable tuples instead of mutable lists.
    @dataclass(frozen=True, slots=True)
    class TrulyImmutableEnvelope:
        tenant: str
        tags: tuple[str, ...] = ()

    clean_env = TrulyImmutableEnvelope(tenant="acme", tags=("v1",))
    assert hash(clean_env) is not None
    print("  Passed: tuple/frozen-dataclass traps demonstrated and mitigated.")


def demo_cyclic_graph_cloning() -> None:
    print("=== Demo 4: Naive Recursive Clone vs. Memoized __deepcopy__ ===")

    class NaiveNode:
        def __init__(self, name: str, neighbors: list[NaiveNode] | None = None) -> None:
            self.name = name
            self.neighbors = [] if neighbors is None else list(neighbors)

        def clone(self) -> NaiveNode:
            return NaiveNode(self.name, [n.clone() for n in self.neighbors])

    a_naive = NaiveNode("a")
    b_naive = NaiveNode("b", [a_naive])
    a_naive.neighbors.append(b_naive)
    try:
        a_naive.clone()
        raise AssertionError("Expected RecursionError")
    except RecursionError:
        pass

    # Production-grade implementation: register shell in memo BEFORE recursing.
    class SafeNode:
        __slots__ = ("name", "neighbors")

        def __init__(self, name: str, neighbors: list[SafeNode] | None = None) -> None:
            self.name = name
            self.neighbors = [] if neighbors is None else list(neighbors)

        def __deepcopy__(self, memo: dict[int, Any]) -> Self:
            clone = type(self).__new__(type(self))
            memo[id(self)] = clone
            clone.name = self.name
            clone.neighbors = copy.deepcopy(self.neighbors, memo)
            return clone

    a = SafeNode("a")
    b = SafeNode("b", [a])
    a.neighbors.append(b)
    a_clone = copy.deepcopy(a)
    assert a_clone is not a
    assert a_clone.neighbors[0] is not b
    assert a_clone.neighbors[0].neighbors[0] is a_clone
    print("  Passed: memoized __deepcopy__ preserves cycles without RecursionError.")


def demo_selective_zero_copy_benchmark() -> None:
    print("=== Demo 5: Selective Zero-Copy Sharing for ML Weight Payloads ===")

    # Naive: plain list of floats gets deeply copied on every request clone.
    naive_weights = [0.25] * 20_000
    naive_job = {"request_id": "req-1", "weights": naive_weights, "tags": ["prod"]}

    t0 = time.perf_counter()
    for _ in range(25):
        cloned_naive = copy.deepcopy(naive_job)
        assert cloned_naive["weights"] is not naive_weights
    naive_ms = (time.perf_counter() - t0) * 1000.0

    # Production-grade: immutable buffer returns self in __deepcopy__.
    class ReadOnlyBuffer:
        __slots__ = ("data",)

        def __init__(self, data: tuple[float, ...]) -> None:
            self.data = tuple(data)

        def __deepcopy__(self, memo: dict[int, Any]) -> Self:
            memo[id(self)] = self
            return self

    shared_weights = ReadOnlyBuffer(tuple(naive_weights))
    safe_job = {"request_id": "req-1", "weights": shared_weights, "tags": ["prod"]}

    t1 = time.perf_counter()
    for _ in range(25):
        cloned_safe = copy.deepcopy(safe_job)
        assert cloned_safe["weights"] is shared_weights
        assert cloned_safe["tags"] is not safe_job["tags"]
    safe_ms = (time.perf_counter() - t1) * 1000.0

    print(f"  25 clones naive={naive_ms:.2f}ms vs selective={safe_ms:.2f}ms")
    assert safe_ms < naive_ms


if __name__ == "__main__":
    demo_mutable_defaults_and_grid_aliasing()
    demo_shallow_vs_deep_config_copy()
    demo_immutable_containers_and_tuple_trap()
    demo_cyclic_graph_cloning()
    demo_selective_zero_copy_benchmark()
    print("All Day 2 demonstrations succeeded.")
