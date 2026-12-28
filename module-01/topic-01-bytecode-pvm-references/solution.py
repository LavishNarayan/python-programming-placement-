"""Day 1 Bar-Raiser Solution: Bytecode, PVM & Variables as Object References."""

from __future__ import annotations

import dis
import inspect
import sys
from collections import Counter, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

_LOAD_FAST_OPS = frozenset({"LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_AND_CLEAR"})
_LOAD_DEREF_OPS = frozenset({"LOAD_DEREF", "LOAD_CLASSDEREF"})
_MUTABLE_DEFAULT_TYPES = (list, dict, set, bytearray)
_MUTABLE_GRAPH_TYPES = (list, dict, set, bytearray, deque)
_LEAF_TYPES = (str, bytes, bytearray, memoryview, range)
_CONTAINER_ITER_TYPES = (list, tuple, set, frozenset, deque)


@dataclass(frozen=True, slots=True)
class BytecodeProfile:
    """Immutable summary of a Python callable's frame bytecode and reference hygiene."""

    name: str
    opname_counts: dict[str, int]
    load_fast_count: int
    load_global_count: int
    load_deref_count: int
    store_fast_count: int
    uses_mutable_defaults: bool
    freevars: tuple[str, ...]
    varnames: tuple[str, ...]


def _contains_mutable(value: object, seen: set[int]) -> bool:
    obj_id = id(value)
    if obj_id in seen:
        return False
    seen.add(obj_id)
    if isinstance(value, _MUTABLE_DEFAULT_TYPES):
        return True
    if isinstance(value, tuple):
        return any(_contains_mutable(item, seen) for item in value)
    return False


def _resolve_python_function(func: object) -> Any:
    if not callable(func):
        raise TypeError(f"Expected a callable, got {type(func).__name__}")

    target: Any = func
    if inspect.ismethod(target):
        target = target.__func__
    elif not inspect.isfunction(target) and not hasattr(target, "__code__"):
        call_attr = getattr(target, "__call__", None)
        if call_attr is not None:
            target = call_attr.__func__ if inspect.ismethod(call_attr) else call_attr

    if inspect.isfunction(target):
        target = inspect.unwrap(target)
        if inspect.ismethod(target):
            target = target.__func__

    code = getattr(target, "__code__", None)
    if code is None:
        raise TypeError(f"{func!r} does not expose Python bytecode (__code__)")
    return target


def profile_callable_bytecode(func: Callable[..., Any]) -> BytecodeProfile:
    """Inspect the own-frame bytecode and default references of a Python callable."""
    target = _resolve_python_function(func)
    code = target.__code__

    counts: Counter[str] = Counter()
    load_fast = 0
    load_global = 0
    load_deref = 0
    store_fast = 0

    for instr in dis.get_instructions(code):
        op = instr.opname
        counts[op] += 1
        if op in _LOAD_FAST_OPS:
            load_fast += 1
        elif op == "LOAD_GLOBAL":
            load_global += 1
        elif op in _LOAD_DEREF_OPS:
            load_deref += 1
        elif op == "STORE_FAST":
            store_fast += 1

    seen: set[int] = set()
    defaults = getattr(target, "__defaults__", None) or ()
    kwdefaults = getattr(target, "__kwdefaults__", None) or {}
    uses_mutable = any(_contains_mutable(item, seen) for item in defaults) or any(
        _contains_mutable(item, seen) for item in kwdefaults.values()
    )

    name = getattr(target, "__qualname__", None) or getattr(target, "__name__", code.co_name)
    return BytecodeProfile(
        name=name,
        opname_counts=dict(sorted(counts.items())),
        load_fast_count=load_fast,
        load_global_count=load_global,
        load_deref_count=load_deref,
        store_fast_count=store_fast,
        uses_mutable_defaults=uses_mutable,
        freevars=tuple(code.co_freevars),
        varnames=tuple(code.co_varnames),
    )


def deep_unique_sizeof(obj: object, *, include_types: bool = False) -> int:
    """Return total shallow ``sys.getsizeof`` across unique reachable Python objects."""
    seen: set[int] = set()
    total = 0
    stack: list[object] = [obj]

    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        total += sys.getsizeof(current)

        if isinstance(current, type):
            continue

        if include_types:
            cls = type(current)
            cls_id = id(cls)
            if cls_id not in seen:
                seen.add(cls_id)
                total += sys.getsizeof(cls)

        if isinstance(current, _LEAF_TYPES):
            continue

        if isinstance(current, Mapping):
            for key, value in current.items():
                stack.append(key)
                stack.append(value)
            continue

        if isinstance(current, _CONTAINER_ITER_TYPES):
            for item in current:
                stack.append(item)
            continue

        inst_dict = getattr(current, "__dict__", None)
        if isinstance(inst_dict, Mapping):
            stack.append(inst_dict)

        for cls in type(current).__mro__:
            slots = cls.__dict__.get("__slots__")
            if not slots:
                continue
            slot_names = (slots,) if isinstance(slots, str) else slots
            for slot_name in slot_names:
                if slot_name in ("__dict__", "__weakref__"): 
                    continue
                try:
                    stack.append(getattr(current, slot_name))
                except AttributeError:
                    continue

    return total


def find_shared_mutable_paths(root: object) -> dict[int, list[str]]:
    """Find mutable containers reachable via two or more paths inside ``root``."""
    paths_by_id: dict[int, list[str]] = {}
    visited_mutables: set[int] = set()

    def _walk(node: object, path: str) -> None:
        if isinstance(node, _MUTABLE_GRAPH_TYPES):
            node_id = id(node)
            paths_by_id.setdefault(node_id, []).append(path)
            if node_id in visited_mutables:
                return
            visited_mutables.add(node_id)

            if isinstance(node, dict):
                for key, value in node.items():
                    _walk(value, f"{path}[{key!r}]")
            elif isinstance(node, (list, deque)):
                for idx, item in enumerate(node):
                    _walk(item, f"{path}[{idx}]")
            elif isinstance(node, set):
                ordered = sorted(node, key=lambda item: (type(item).__qualname__, repr(item)))
                for idx, item in enumerate(ordered):
                    _walk(item, f"{path}{{{idx}}}")
            return

        if isinstance(node, tuple):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")
            return

        if isinstance(node, (_LEAF_TYPES, type, int, float, complex, bool, type(None))):
            return

        inst_dict = getattr(node, "__dict__", None)
        if isinstance(inst_dict, Mapping):
            for attr_name in sorted(inst_dict):
                _walk(inst_dict[attr_name], f"{path}.{attr_name}")

    _walk(root, "$")
    return {
        obj_id: sorted(paths)
        for obj_id, paths in paths_by_id.items()
        if len(paths) >= 2
    }


def safe_clone_with_sharing[T](
    obj: T,
    *,
    share_immutable: bool = True,
    max_depth: int = 64,
) -> T:
    """Clone mutable state while preserving topology and optional immutable sharing."""
    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")

    memo: dict[int, Any] = {}

    def _clone(current: Any, depth: int) -> Any:
        if depth > max_depth:
            raise RecursionError(f"Exceeded max_depth={max_depth}")

        obj_id = id(current)
        if obj_id in memo:
            return memo[obj_id]

        if isinstance(current, list):
            cloned_list: list[Any] = []
            memo[obj_id] = cloned_list
            cloned_list.extend(_clone(item, depth + 1) for item in current)
            return cloned_list

        if isinstance(current, dict):
            cloned_dict: dict[Any, Any] = {}
            memo[obj_id] = cloned_dict
            for key, value in current.items():
                cloned_dict[_clone(key, depth + 1)] = _clone(value, depth + 1)
            return cloned_dict

        if isinstance(current, set):
            cloned_set: set[Any] = set()
            memo[obj_id] = cloned_set
            cloned_set.update(_clone(item, depth + 1) for item in current)
            return cloned_set

        if isinstance(current, bytearray):
            cloned_ba = bytearray(current)
            memo[obj_id] = cloned_ba
            return cloned_ba

        if isinstance(current, deque):
            cloned_dq: deque[Any] = deque(maxlen=current.maxlen)
            memo[obj_id] = cloned_dq
            cloned_dq.extend(_clone(item, depth + 1) for item in current)
            return cloned_dq

        if isinstance(current, tuple):
            cloned_items = [_clone(item, depth + 1) for item in current]
            # Handle cycles re-entering this tuple via a mutable child
            if obj_id in memo:
                return memo[obj_id]
            if share_immutable and all(new is old for new, old in zip(cloned_items, current)):
                memo[obj_id] = current
                return current
            cloned_tuple = tuple(cloned_items)
            memo[obj_id] = cloned_tuple
            return cloned_tuple

        if isinstance(current, frozenset):
            if share_immutable:
                return current
            cloned_fs = frozenset(_clone(item, depth + 1) for item in current)
            memo[obj_id] = cloned_fs
            return cloned_fs

        if share_immutable:
            return current

        if isinstance(current, bytes):
            return bytes(current)
        return current

    return _clone(obj, 0)
