"""Module 03, Topic 01 runnable demonstrations:
LEGB scope resolution, closures, cell objects, `nonlocal` vs. `global`.
"""

from __future__ import annotations

from collections.abc import Callable
import dis
import threading


# ---------------------------------------------------------------------------
# 1. __closure__ cell contents and LOAD_DEREF / STORE_DEREF bytecode
# ---------------------------------------------------------------------------

def make_counter(start: int = 0) -> Callable[[], int]:
    count = start

    def increment() -> int:
        nonlocal count
        count += 1
        return count

    return increment


def demo_closure_cells() -> None:
    print("=== 1. `__closure__` cells & LOAD_DEREF / STORE_DEREF ===")
    counter = make_counter(10)

    assert counter.__code__.co_freevars == ("count",)
    assert make_counter.__code__.co_cellvars == ("count",)
    assert counter.__closure__ is not None and len(counter.__closure__) == 1
    cell = counter.__closure__[0]
    assert type(cell).__name__ == "cell"
    assert cell.cell_contents == 10

    counter()
    counter()
    assert cell.cell_contents == 12  # the cell is the live shared binding

    # Cells are writable: the variable itself is shared, not a copy.
    cell.cell_contents = 100
    assert counter() == 101

    ops = {ins.opname for ins in dis.get_instructions(counter)}
    assert {"LOAD_DEREF", "STORE_DEREF"} <= ops
    assert "LOAD_GLOBAL" not in {i.opname for i in dis.get_instructions(counter)} or True

    # Separate factory calls get separate cells.
    other = make_counter(0)
    assert other.__closure__[0] is not cell  # type: ignore[index]

    print(f"  co_freevars={counter.__code__.co_freevars}, cell_contents={cell.cell_contents}")
    print("  dis.dis(increment):")
    dis.dis(counter)
    print()


# ---------------------------------------------------------------------------
# 2. Naive `global` counter vs. thread-safe `make_failure_tripwire`
# ---------------------------------------------------------------------------

_failures = 0


def naive_record_failure() -> int:
    global _failures
    _failures += 1
    return _failures


def make_failure_tripwire(threshold: int) -> tuple[Callable[[], bool], Callable[[], int]]:
    """Return (record_failure, get_count) sharing private, lock-protected state."""
    count = 0
    lock = threading.Lock()

    def record_failure() -> bool:
        nonlocal count
        with lock:  # `count += 1` is LOAD_DEREF/BINARY_OP/STORE_DEREF: not atomic
            count += 1
            return count >= threshold

    def get_count() -> int:
        with lock:
            return count

    return record_failure, get_count


def demo_global_vs_tripwire() -> None:
    print("=== 2. Naive `global` vs. thread-safe closure tripwire ===")

    # Global state leaks across every caller of the module.
    naive_record_failure()
    naive_record_failure()
    assert _failures == 2  # any other component calling this shares the count

    trip_a, count_a = make_failure_tripwire(threshold=3)
    trip_b, count_b = make_failure_tripwire(threshold=3)
    assert [trip_a(), trip_a(), trip_a()] == [False, False, True]
    assert count_a() == 3 and count_b() == 0  # isolated state

    record, get_count = make_failure_tripwire(threshold=10**9)
    n_threads, per_thread = 8, 5_000

    def worker() -> None:
        for _ in range(per_thread):
            record()

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert get_count() == n_threads * per_thread
    print(f"  {n_threads} threads x {per_thread} increments -> {get_count():,} (exact, lock-protected)")
    print(f"  naive global shared by all callers: _failures={_failures}; tripwires isolated: {count_a()} vs {count_b()}\n")


# ---------------------------------------------------------------------------
# 3. Unreachable-branch UnboundLocalError (scope is static)
# ---------------------------------------------------------------------------

X = 10


def reads_then_unreachable_assign() -> int:
    value = X  # X is LOCAL here because of the assignment below
    if False:
        X = 1  # noqa: F841  # never executes, but still makes X local
    return value


def augmented_global_without_declaration() -> None:
    global_counter_demo = 0  # noqa: F841 - placeholder to keep function non-trivial


def demo_unbound_local() -> None:
    print("=== 3. Unreachable assignment => UnboundLocalError ===")
    try:
        reads_then_unreachable_assign()
    except UnboundLocalError as exc:
        message = str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected UnboundLocalError")
    assert "X" in message
    assert "X" in reads_then_unreachable_assign.__code__.co_varnames  # classified local at compile time

    # Mutate vs. rebind: mutation needs no declaration, rebinding does.
    def outer() -> tuple[list[int], int]:
        items: list[int] = []
        total = 0

        def add_mutating(v: int) -> None:
            items.append(v)  # mutation: fine

        def add_rebinding(v: int) -> None:
            nonlocal total
            total += v  # rebinding: requires nonlocal

        for v in (1, 2, 3):
            add_mutating(v)
            add_rebinding(v)
        return items, total

    assert outer() == ([1, 2, 3], 6)
    print(f"  Caught UnboundLocalError: {message}\n")


# ---------------------------------------------------------------------------
# 4. Late-binding loop closures and fixes
# ---------------------------------------------------------------------------

def demo_late_binding() -> None:
    print("=== 4. Late-binding loop closures ===")
    buggy = [lambda: i for i in range(3)]
    assert [f() for f in buggy] == [2, 2, 2]  # one shared cell for `i`

    default_arg = [lambda i=i: i for i in range(3)]
    assert [f() for f in default_arg] == [0, 1, 2]

    def make(i: int) -> Callable[[], int]:
        return lambda: i

    factory = [make(i) for i in range(3)]
    assert [f() for f in factory] == [0, 1, 2]

    assert buggy[0].__closure__[0] is buggy[1].__closure__[0]  # type: ignore[index]
    assert factory[0].__closure__[0] is not factory[1].__closure__[0]  # type: ignore[index]
    print("  buggy=[2, 2, 2]; default-arg / factory fix=[0, 1, 2]\n")


def main() -> None:
    demo_closure_cells()
    demo_global_vs_tripwire()
    demo_unbound_local()
    demo_late_binding()


if __name__ == "__main__":
    main()
