"""Day 1 Checkpoint: Bytecode, PVM & Variables as Object References.

Complete all TODOs using only the Python 3.12 standard library.
Do not change any public class names, field names, or function signatures.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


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


def profile_callable_bytecode(func: Callable[..., Any]) -> BytecodeProfile:
    """Inspect the own-frame bytecode and default references of a Python callable.

    Requirements:
    - Reject non-callables and callables without Python ``__code__`` (e.g., C builtins)
      with ``TypeError``.
    - Unwrap decorator chains (``inspect.unwrap``) and handle bound methods and
      callable instances.
    - Count ``LOAD_FAST`` / ``LOAD_FAST_CHECK`` / ``LOAD_FAST_AND_CLEAR`` as
      ``load_fast_count``, ``LOAD_GLOBAL`` as ``load_global_count``,
      ``LOAD_DEREF`` / ``LOAD_CLASSDEREF`` as ``load_deref_count``, and
      ``STORE_FAST`` as ``store_fast_count``.
    - Return ``opname_counts`` sorted alphabetically by opcode name.
    - Set ``uses_mutable_defaults=True`` if ``__defaults__`` or ``__kwdefaults__``
      contains any ``list``, ``dict``, ``set``, or ``bytearray`` (including nested
      inside default tuples).
    """
    # TODO: Validate, unwrap, resolve code object, scan dis.get_instructions, and inspect defaults.
    raise NotImplementedError("Complete this checkpoint")


def deep_unique_sizeof(obj: object, *, include_types: bool = False) -> int:
    """Return total shallow ``sys.getsizeof`` across unique reachable Python objects.

    Requirements:
    - Track visited object IDs so reference cycles terminate and shared objects are
      counted exactly once.
    - Treat ``str``, ``bytes``, ``bytearray``, ``memoryview``, and ``range`` as leaves.
    - Traverse mappings (keys and values), iterables (``list``, ``tuple``, ``set``,
      ``frozenset``, ``deque``), instance ``__dict__``, and ``__slots__`` along MRO.
    - When ``include_types=True``, include each traversed object's ``type(obj)``
      node size via ``sys.getsizeof`` without recursing into module/class dicts.
    """
    # TODO: Implement iterative or recursive graph walk deduplicated by id(obj).
    raise NotImplementedError("Complete this checkpoint")


def find_shared_mutable_paths(root: object) -> dict[int, list[str]]:
    """Find mutable containers reachable via two or more paths inside ``root``.

    Requirements:
    - Track mutable containers: ``list``, ``dict``, ``set``, ``bytearray``, ``deque``.
    - Use deterministic paths rooted at ``"$"`` (e.g., ``"$[0]"``, ``"$['k']"``,
      ``"$.attr"``).
    - Recurse into ``tuple`` and instance ``__dict__`` to detect mutables aliased
      inside immutable wrappers.
    - Stop recursion when re-entering an already-visited mutable container while
      still recording the alias/cyclic path.
    - Return ``{id(obj): sorted_paths}`` containing only objects with >= 2 paths.
    """
    # TODO: Walk the object graph tracking mutable IDs and all access paths.
    raise NotImplementedError("Complete this checkpoint")


def safe_clone_with_sharing[T](
    obj: T,
    *,
    share_immutable: bool = True,
    max_depth: int = 64,
) -> T:
    """Clone mutable state while preserving topology and optional immutable sharing.

    Requirements:
    - Raise ``ValueError`` if ``max_depth < 0`` and ``RecursionError`` if exceeded.
    - Clone mutable containers (``list``, ``dict``, ``set``, ``bytearray``, ``deque``
      preserving ``maxlen``) while preserving internal sharing and cycles (including
      cycles passing through tuples).
    - When ``share_immutable=True``, preserve exact identity (``is``) for immutable
      leaves and tuples whose elements are all unchanged.
    - When ``share_immutable=False``, rebuild tuples, frozensets, and mutable
      containers into fresh instances.
    """
    # TODO: Implement memoized cloning handling cycles, tuple cycles, and sharing policy.
    raise NotImplementedError("Complete this checkpoint")
