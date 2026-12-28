from __future__ import annotations

import copy
from types import MappingProxyType
from typing import Any, Self


class SharedBlob:
    """Immutable read-only payload that preserves identity across deep copies."""

    __slots__ = ("_blob_id", "_payload")

    def __init__(self, blob_id: str, payload: tuple[float, ...]) -> None:
        if not isinstance(blob_id, str) or not blob_id:
            raise ValueError("blob_id must be a non-empty string")
        self._blob_id = blob_id
        # tuple(t) is O(1) zero-copy when t is already an exact tuple, and freezes lists.
        self._payload = tuple(payload)

    @property
    def blob_id(self) -> str:
        return self._blob_id

    @property
    def payload(self) -> tuple[float, ...]:
        return self._payload

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        memo[id(self)] = self
        return self

    def __repr__(self) -> str:
        return f"SharedBlob(blob_id={self._blob_id!r}, len={len(self._payload)})"


class CyclicGraphNode:
    """Mutable graph node supporting arbitrary cycles and safe deep copying."""

    __slots__ = ("name", "metadata", "neighbors")

    def __init__(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
        neighbors: list[CyclicGraphNode] | None = None,
    ) -> None:
        self.name = name
        self.metadata: dict[str, Any] = {} if metadata is None else dict(metadata)
        self.neighbors: list[CyclicGraphNode] = [] if neighbors is None else list(neighbors)

    def __copy__(self) -> Self:
        cls = type(self)
        new_node = cls.__new__(cls)
        new_node.name = self.name
        new_node.metadata = self.metadata
        new_node.neighbors = self.neighbors
        return new_node

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        cls = type(self)
        new_node = cls.__new__(cls)
        # Register shell BEFORE recursing so self-loops and mutual cycles resolve cleanly.
        memo[id(self)] = new_node
        new_node.name = self.name
        new_node.metadata = copy.deepcopy(self.metadata, memo)
        new_node.neighbors = copy.deepcopy(self.neighbors, memo)
        return new_node

    def __repr__(self) -> str:
        return f"CyclicGraphNode(name={self.name!r}, neighbors={len(self.neighbors)})"


_TRACKED_MUTABLE_TYPES = (list, dict, set, bytearray, CyclicGraphNode)


def _freeze_recursive(value: Any, in_progress: set[int], memo: dict[int, Any]) -> Any:
    if isinstance(value, (int, float, str, bytes, bool, type(None), SharedBlob)):
        return value

    obj_id = id(value)
    if obj_id in in_progress:
        raise ValueError("Cannot freeze cyclic structure")
    if obj_id in memo:
        return memo[obj_id]

    in_progress.add(obj_id)
    try:
        if isinstance(value, (dict, MappingProxyType)):
            frozen: Any = MappingProxyType(
                {k: _freeze_recursive(v, in_progress, memo) for k, v in value.items()}
            )
        elif isinstance(value, (list, tuple)):
            frozen = tuple(_freeze_recursive(item, in_progress, memo) for item in value)
        elif isinstance(value, (set, frozenset)):
            frozen = frozenset(_freeze_recursive(item, in_progress, memo) for item in value)
        elif isinstance(value, bytearray):
            frozen = bytes(value)
        else:
            raise TypeError(f"Unsupported type for freeze_value: {type(value).__name__}")
    finally:
        in_progress.discard(obj_id)

    memo[obj_id] = frozen
    return frozen


def freeze_value(value: Any) -> Any:
    """Recursively convert nested JSON-like data into deeply immutable snapshots."""
    return _freeze_recursive(value, set(), {})


def _deep_merge(
    target: dict[str, Any],
    source: dict[str, Any],
    seen_pairs: set[tuple[int, int]],
) -> None:
    pair_key = (id(target), id(source))
    if pair_key in seen_pairs:
        return
    seen_pairs.add(pair_key)

    for key, value in source.items():
        if key in target and isinstance(target[key], dict) and isinstance(value, dict):
            _deep_merge(target[key], value, seen_pairs)
        else:
            target[key] = value


def clone_with_overrides(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy base and recursively merge overrides without mutating either input."""
    if not isinstance(base, dict) or not isinstance(overrides, dict):
        raise TypeError("base and overrides must be dicts")
    result = copy.deepcopy(base)
    patch = copy.deepcopy(overrides)
    _deep_merge(result, patch, set())
    return result


def _collect_mutable_ids(obj: Any, visited: set[int], mutable_ids: set[int]) -> None:
    obj_id = id(obj)
    if obj_id in visited:
        return
    visited.add(obj_id)

    if isinstance(obj, _TRACKED_MUTABLE_TYPES):
        mutable_ids.add(obj_id)

    if isinstance(obj, (dict, MappingProxyType)):
        for val in obj.values():
            _collect_mutable_ids(val, visited, mutable_ids)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            _collect_mutable_ids(item, visited, mutable_ids)
    elif isinstance(obj, CyclicGraphNode):
        _collect_mutable_ids(obj.metadata, visited, mutable_ids)
        _collect_mutable_ids(obj.neighbors, visited, mutable_ids)


def _scan_shared_paths(
    obj: Any,
    path: str,
    visited: set[int],
    left_mutable_ids: set[int],
    leaks: list[str],
) -> None:
    obj_id = id(obj)
    if obj_id in visited:
        return
    visited.add(obj_id)

    if obj_id in left_mutable_ids:
        leaks.append(path)

    if isinstance(obj, (dict, MappingProxyType)):
        for key, val in sorted(obj.items(), key=lambda kv: str(kv[0])):
            child_path = (
                f"{path}.{key}"
                if isinstance(key, str) and key.isidentifier()
                else f"{path}[{key!r}]"
            )
            _scan_shared_paths(val, child_path, visited, left_mutable_ids, leaks)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _scan_shared_paths(item, f"{path}[{idx}]", visited, left_mutable_ids, leaks)
    elif isinstance(obj, (set, frozenset)):
        for idx, item in enumerate(sorted(obj, key=repr)):
            _scan_shared_paths(item, f"{path}[{idx}]", visited, left_mutable_ids, leaks)
    elif isinstance(obj, CyclicGraphNode):
        _scan_shared_paths(obj.metadata, f"{path}.metadata", visited, left_mutable_ids, leaks)
        _scan_shared_paths(obj.neighbors, f"{path}.neighbors", visited, left_mutable_ids, leaks)


def find_shared_mutable_paths(left: Any, right: Any) -> list[str]:
    """Return sorted paths in right that alias mutable objects reachable from left."""
    left_mutable_ids: set[int] = set()
    _collect_mutable_ids(left, set(), left_mutable_ids)
    if not left_mutable_ids:
        return []

    leaks: list[str] = []
    _scan_shared_paths(right, "$", set(), left_mutable_ids, leaks)
    return sorted(leaks)


class IsolatedCache:
    """In-memory L1 cache preventing aliasing leaks across reads and writes."""

    __slots__ = ("_store", "_readonly_cache")

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}
        self._readonly_cache: dict[str, Any] = {}

    def set(self, key: str, value: Any) -> None:
        """Store an isolated deep copy of value and invalidate any cached view."""
        copied = copy.deepcopy(value)
        self._store[key] = copied
        self._readonly_cache.pop(key, None)

    def get(self, key: str, default: Any = None) -> Any:
        """Return an isolated deep copy of the cached value, or default if absent."""
        if key not in self._store:
            return default
        return copy.deepcopy(self._store[key])

    def get_readonly(self, key: str) -> Any:
        """Return a cached deeply immutable snapshot; raise KeyError if absent."""
        if key not in self._store:
            raise KeyError(key)
        if key not in self._readonly_cache:
            self._readonly_cache[key] = freeze_value(self._store[key])
        return self._readonly_cache[key]

    def delete(self, key: str) -> None:
        """Remove key and its cached read-only view if present."""
        self._store.pop(key, None)
        self._readonly_cache.pop(key, None)

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, key: object) -> bool:
        return key in self._store
