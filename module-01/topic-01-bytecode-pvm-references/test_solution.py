"""Comprehensive pytest suite for Day 1 solution."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collections import deque
import functools
import pytest

from solution import (
    BytecodeProfile,
    deep_unique_sizeof,
    find_shared_mutable_paths,
    profile_callable_bytecode,
    safe_clone_with_sharing,
)

GLOBAL_FACTOR = 3


def test_profile_global_vs_fast_and_closure() -> None:
    def uses_global(xs: list[int]) -> int:
        total = 0
        for x in xs:
            total += x * GLOBAL_FACTOR
        return total

    def uses_local(xs: list[int], factor: int = GLOBAL_FACTOR) -> int:
        total = 0
        for x in xs:
            total += x * factor
        return total

    def make_scaler(factor: int):
        def scale(x: int) -> int:
            return x * factor

        return scale

    p_global = profile_callable_bytecode(uses_global)
    p_local = profile_callable_bytecode(uses_local)
    p_closure = profile_callable_bytecode(make_scaler(5))

    assert isinstance(p_global, BytecodeProfile)
    assert p_global.load_global_count >= 1
    assert p_local.load_global_count == 0
    assert p_local.load_fast_count > p_global.load_fast_count
    assert p_local.store_fast_count >= 2
    assert not p_local.uses_mutable_defaults
    assert p_global.opname_counts == dict(sorted(p_global.opname_counts.items()))

    assert p_closure.load_deref_count >= 1
    assert p_closure.freevars == ("factor",)
    assert "x" in p_closure.varnames


def test_profile_mutable_defaults_and_wrappers() -> None:
    def bad_pos(x: int, items: list[int] = []) -> int:  # noqa: B006
        return x + len(items)

    def bad_kw(x: int, *, cfg: dict[str, int] = {}) -> int:  # noqa: B006
        return x + len(cfg)

    def bad_nested(x: int, pair: tuple[list[int], int] = ([], 0)) -> int:  # noqa: B006
        return x + len(pair[0])

    def wrapped(fn):
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            return fn(*args, **kwargs)

        return inner

    assert profile_callable_bytecode(bad_pos).uses_mutable_defaults is True
    assert profile_callable_bytecode(bad_kw).uses_mutable_defaults is True
    assert profile_callable_bytecode(bad_nested).uses_mutable_defaults is True
    assert profile_callable_bytecode(wrapped(bad_pos)).uses_mutable_defaults is True

    class Box:
        def method(self, a: int, b: int = 1) -> int:
            return a + b

        def __call__(self, a: int) -> int:
            return a * 2

    box = Box()
    assert profile_callable_bytecode(box.method).uses_mutable_defaults is False
    assert profile_callable_bytecode(box).load_fast_count >= 1

    with pytest.raises(TypeError):
        profile_callable_bytecode(len)
    with pytest.raises(TypeError):
        profile_callable_bytecode(42)  # type: ignore[arg-type]


def test_deep_unique_sizeof_aliasing_cycles_and_slots() -> None:
    shared = [10_000, 20_000, 30_000]
    aliased = [shared, shared]
    distinct = [list(shared), list(shared)]
    assert deep_unique_sizeof(aliased) < deep_unique_sizeof(distinct)

    cyclic: list[object] = []
    cyclic.append(cyclic)
    assert deep_unique_sizeof(cyclic) == sys.getsizeof(cyclic)

    # range and str must be treated as leaves
    huge_range = range(10**9)
    assert deep_unique_sizeof(huge_range) == sys.getsizeof(huge_range)
    text = "abcdef" * 20
    assert deep_unique_sizeof(text) == sys.getsizeof(text)

    class Slotted:
        __slots__ = ("a", "b")

        def __init__(self, a: object) -> None:
            self.a = a

    inst = Slotted([1, 2, 3])
    size_without_types = deep_unique_sizeof(inst, include_types=False)
    size_with_types = deep_unique_sizeof(inst, include_types=True)
    assert size_without_types >= sys.getsizeof(inst) + sys.getsizeof(inst.a)
    assert size_with_types > size_without_types

    class DictObj:
        def __init__(self) -> None:
            self.payload = {"k": bytearray(32)}

    d_obj = DictObj()
    assert deep_unique_sizeof(d_obj) >= sys.getsizeof(d_obj) + sys.getsizeof(d_obj.payload)


def test_find_shared_mutable_paths_detects_aliasing_and_cycles() -> None:
    naive_grid = [[0] * 3] * 3
    shared = find_shared_mutable_paths(naive_grid)
    assert len(shared) == 1
    assert next(iter(shared.values())) == ["$[0]", "$[1]", "$[2]"]

    safe_grid = [[0] * 3 for _ in range(3)]
    assert find_shared_mutable_paths(safe_grid) == {}

    inner: list[int] = [1]
    wrapped_root = {"left": (inner, 10), "right": (inner, 20)}
    found = find_shared_mutable_paths(wrapped_root)
    assert found == {id(inner): ["$['left'][0]", "$['right'][0]"]}

    cyclic: list[object] = []
    cyclic.append((cyclic,))
    cyclic_found = find_shared_mutable_paths(cyclic)
    assert cyclic_found == {id(cyclic): ["$", "$[0][0]"]}

    class Holder:
        def __init__(self, ref: object) -> None:
            self.a = ref
            self.b = ref

    dq: deque[int] = deque([1, 2], maxlen=5)
    holder_found = find_shared_mutable_paths(Holder(dq))
    assert holder_found == {id(dq): ["$.a", "$.b"]}


def test_safe_clone_with_sharing_topology_cycles_and_immutables() -> None:
    shared_list = [1, 2]
    immutable_leaf = (10, 20, "hello")
    orig = {
        "a": shared_list,
        "b": shared_list,
        "imm": immutable_leaf,
        "mixed": (shared_list, immutable_leaf),
        "ba": bytearray(b"xyz"),
        "dq": deque([1, 2], maxlen=4),
        "st": {1, 2},
        "fs": frozenset({100, 200}),
    }

    cloned = safe_clone_with_sharing(orig, share_immutable=True)
    assert cloned == orig
    assert cloned is not orig
    assert cloned["a"] is not orig["a"]
    assert cloned["a"] is cloned["b"]
    assert cloned["mixed"][0] is cloned["a"]
    assert cloned["imm"] is orig["imm"]
    assert cloned["mixed"][1] is orig["imm"]
    assert cloned["mixed"] is not orig["mixed"]
    assert cloned["fs"] is orig["fs"]
    assert cloned["dq"].maxlen == 4 and cloned["dq"] is not orig["dq"]
    assert cloned["ba"] is not orig["ba"]
    assert cloned["st"] is not orig["st"]

    cloned["a"].append(99)
    assert cloned["b"] == [1, 2, 99]
    assert orig["a"] == [1, 2]

    # Cyclic graph passing through a tuple (both entry points)
    cyc_list: list[object] = []
    cyc_tuple = (cyc_list, 1)
    cyc_list.append(cyc_tuple)

    cloned_from_tuple = safe_clone_with_sharing(cyc_tuple)
    assert cloned_from_tuple is not cyc_tuple
    assert cloned_from_tuple[0] is not cyc_list
    assert cloned_from_tuple[0][0] is cloned_from_tuple

    cloned_from_list = safe_clone_with_sharing(cyc_list)
    assert cloned_from_list is not cyc_list
    assert cloned_from_list[0][0] is cloned_from_list

    # share_immutable=False rebuilds non-empty tuples and frozensets
    t_orig = (100001, 200002)
    fs_orig = frozenset({100001, 200002})
    assert safe_clone_with_sharing(t_orig, share_immutable=False) is not t_orig
    assert safe_clone_with_sharing(fs_orig, share_immutable=False) is not fs_orig


def test_safe_clone_depth_guards() -> None:
    with pytest.raises(ValueError):
        safe_clone_with_sharing([1, 2], max_depth=-1)

    nested: object = 0
    for _ in range(10):
        nested = [nested]
    with pytest.raises(RecursionError):
        safe_clone_with_sharing(nested, max_depth=5)
