"""Day 1 runnable demonstrations: Bytecode, PVM & Variables as Object References."""

from __future__ import annotations

import dis
import sys
import time
from collections import Counter

SCALE = 1.5


def _count_opcodes(func: object) -> Counter[str]:
    code = getattr(func, "__code__")
    return Counter(instr.opname for instr in dis.get_instructions(code))


def demo_fast_vs_global_bytecode() -> None:
    print("=== 1. LOAD_GLOBAL vs LOAD_FAST Bytecode ===")

    # Naive implementation: resolves SCALE via module global lookup on every iteration
    def compute_naive(values: list[float]) -> float:
        total = 0.0
        for v in values:
            total += v * SCALE
        return total

    # Production-grade implementation: binds SCALE into a fast-local slot (LOAD_FAST)
    def compute_prod(values: list[float], scale: float = SCALE) -> float:
        total = 0.0
        for v in values:
            total += v * scale
        return total

    naive_ops = _count_opcodes(compute_naive)
    prod_ops = _count_opcodes(compute_prod)

    assert naive_ops["LOAD_GLOBAL"] >= 1
    assert prod_ops["LOAD_GLOBAL"] == 0
    assert prod_ops["LOAD_FAST"] > naive_ops["LOAD_FAST"]

    data = [float(i) for i in range(200_000)]
    t0 = time.perf_counter()
    r1 = compute_naive(data)
    naive_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    r2 = compute_prod(data)
    prod_ms = (time.perf_counter() - t1) * 1000

    assert r1 == r2
    print(f"naive LOAD_GLOBAL={naive_ops['LOAD_GLOBAL']} LOAD_FAST={naive_ops['LOAD_FAST']} time={naive_ms:.2f}ms")
    print(f"prod  LOAD_GLOBAL={prod_ops['LOAD_GLOBAL']} LOAD_FAST={prod_ops['LOAD_FAST']} time={prod_ms:.2f}ms")


def demo_tuple_inplace_trap() -> None:
    print("=== 2. Tuple Augmented Assignment Trap ===")

    # Naive implementation: mutating a list inside a tuple with += raises AFTER mutating
    naive_tuple: tuple[list[int], int] = ([1, 2], 3)
    raised = False
    try:
        naive_tuple[0] += [4]  # type: ignore[misc]
    except TypeError:
        raised = True
    assert raised and naive_tuple[0] == [1, 2, 4]

    # Production-grade implementation: explicit method or immutable replacement
    prod_tuple: tuple[tuple[int, ...], int] = ((1, 2), 3)
    updated = (prod_tuple[0] + (4,), prod_tuple[1])
    assert prod_tuple == ((1, 2), 3)
    assert updated == ((1, 2, 4), 3)
    print(f"naive mutated despite TypeError: {naive_tuple}")
    print(f"prod preserved original: {prod_tuple} -> {updated}")


def demo_aliasing_grid_and_defaults() -> None:
    print("=== 3. Aliasing & Mutable Default Traps ===")

    # Naive implementation: row pointer aliasing
    naive_grid = [[0] * 3] * 3
    naive_grid[0][0] = 9
    assert len({id(row) for row in naive_grid}) == 1
    assert naive_grid == [[9, 0, 0], [9, 0, 0], [9, 0, 0]]

    # Production-grade implementation: distinct list object per row
    prod_grid = [[0] * 3 for _ in range(3)]
    prod_grid[0][0] = 9
    assert len({id(row) for row in prod_grid}) == 3
    assert prod_grid == [[9, 0, 0], [0, 0, 0], [0, 0, 0]]

    # Naive implementation: mutable default evaluated once at def time
    def append_naive(item: str, log: list[str] = []) -> list[str]:  # noqa: B006
        log.append(item)
        return log

    first = append_naive("a")
    second = append_naive("b")
    assert first is second and second == ["a", "b"]
    assert append_naive.__defaults__ is not None and append_naive.__defaults__[0] is first

    # Production-grade implementation: None sentinel allocates a fresh list per call
    def append_prod(item: str, log: list[str] | None = None) -> list[str]:
        target = [] if log is None else log
        target.append(item)
        return target

    p1 = append_prod("a")
    p2 = append_prod("b")
    assert p1 is not p2 and p1 == ["a"] and p2 == ["b"]
    print("aliasing grid & mutable default assertions passed")


def demo_late_binding_closure() -> None:
    print("=== 4. Late-Binding Closures & LOAD_DEREF ===")

    # Naive implementation: all lambdas close over the same cell object
    naive_funcs = [lambda: i for i in range(3)]
    assert [fn() for fn in naive_funcs] == [2, 2, 2]
    assert naive_funcs[0].__code__.co_freevars == ("i",)

    # Production-grade implementation: bind loop value via factory or default arg
    def make_const(value: int) -> object:
        def getter() -> int:
            return value

        return getter

    prod_funcs = [make_const(i) for i in range(3)]
    assert [fn() for fn in prod_funcs] == [0, 1, 2]  # type: ignore[operator]
    print("closure cell inspection passed")


def demo_identity_immortals_and_nan() -> None:
    print("=== 5. Identity (is), Equality (==), PEP 683 Immortals & NaN ===")

    small_a = int("42")
    small_b = int("42")
    assert small_a is small_b

    big_a = int("100000")
    big_b = int("100000")
    assert big_a == big_b
    assert big_a is not big_b

    # PEP 683 immortal singleton refcount in Python 3.12+
    none_refcount = sys.getrefcount(None)
    assert none_refcount >= 1_000_000_000

    # Container equality short-circuits on pointer identity before calling __eq__
    nan = float("nan")
    assert not (nan == nan)
    assert [nan] == [nan]
    assert [float("nan")] != [float("nan")]
    print(f"None refcount (immortal): {none_refcount}; big_a is big_b: {big_a is big_b}")


if __name__ == "__main__":
    demo_fast_vs_global_bytecode()
    demo_tuple_inplace_trap()
    demo_aliasing_grid_and_defaults()
    demo_late_binding_closure()
    demo_identity_immortals_and_nan()
    print("All Day 1 examples completed successfully.")
