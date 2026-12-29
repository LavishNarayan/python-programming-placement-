"""Day 4 Reference Solution: list, tuple & str CPython internals and Big-O mechanics."""

from __future__ import annotations

from collections.abc import Sequence
import sys


def _require_non_bool_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a non-bool int, got {type(value).__name__}")
    return value


def _validate_token_ids(token_ids: Sequence[int]) -> tuple[int, ...]:
    if isinstance(token_ids, (str, bytes, bytearray)) or not isinstance(token_ids, Sequence):
        raise TypeError("token_ids must be a sequence of ints, not str/bytes")
    tokens: list[int] = []
    for token in token_ids:
        if isinstance(token, bool) or not isinstance(token, int):
            raise TypeError(f"All token IDs must be non-bool ints, got {type(token).__name__}")
        tokens.append(token)
    return tuple(tokens)


def inspect_string_layout(text: str) -> dict[str, int | str]:
    """Inspect a string's CPython PEP 393 representation and byte metrics."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")

    max_codepoint = max((ord(ch) for ch in text), default=0)
    if text.isascii():
        encoding_kind = "ascii"
        bytes_per_char = 1
    elif max_codepoint <= 0xFF:
        encoding_kind = "latin1"
        bytes_per_char = 1
    elif max_codepoint <= 0xFFFF:
        encoding_kind = "ucs2"
        bytes_per_char = 2
    else:
        encoding_kind = "ucs4"
        bytes_per_char = 4

    return {
        "char_count": len(text),
        "utf8_bytes": len(text.encode("utf-8")),
        "sys_bytes": sys.getsizeof(text),
        "max_codepoint": max_codepoint,
        "encoding_kind": encoding_kind,
        "bytes_per_char": bytes_per_char,
    }


def consume_prefix_lines(
    stream_chunks: list[str],
    delimiter: str = "\n",
) -> tuple[list[str], str]:
    """Extract all complete delimiter-terminated segments in O(N) time/space."""
    if not isinstance(delimiter, str):
        raise TypeError(f"delimiter must be str, got {type(delimiter).__name__}")
    if delimiter == "":
        raise ValueError("delimiter must not be empty")
    if not isinstance(stream_chunks, list):
        raise TypeError(f"stream_chunks must be a list of str, got {type(stream_chunks).__name__}")
    for chunk in stream_chunks:
        if not isinstance(chunk, str):
            raise TypeError(f"All stream_chunks items must be str, got {type(chunk).__name__}")

    if not stream_chunks:
        return [], ""

    # One C-level join + one C-level split guarantees O(N) total time.
    parts = "".join(stream_chunks).split(delimiter)
    return parts[:-1], parts[-1]


def allocate_grid(rows: int, cols: int, fill_value: int = 0) -> list[list[int]]:
    """Allocate a rows x cols grid with independent row lists (no aliasing)."""
    r = _require_non_bool_int(rows, "rows")
    c = _require_non_bool_int(cols, "cols")
    val = _require_non_bool_int(fill_value, "fill_value")
    if r < 0 or c < 0:
        raise ValueError("rows and cols must be non-negative")
    return [[val] * c for _ in range(r)]


def deduplicate_preserving_order(items: Sequence[str]) -> list[str]:
    """Deduplicate strings in O(n) time while preserving first-seen order."""
    if isinstance(items, (str, bytes, bytearray)) or not isinstance(items, Sequence):
        raise TypeError("items must be a sequence of str, not str/bytes")
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"All items must be str, got {type(item).__name__}")
    return list(dict.fromkeys(items))


class StreamingChunkBuffer:
    """Incremental O(N)-amortized delimited text buffer with optional memory cap."""

    def __init__(
        self,
        delimiter: str = "\n",
        max_buffer_chars: int | None = None,
    ) -> None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be str, got {type(delimiter).__name__}")
        if delimiter == "":
            raise ValueError("delimiter must not be empty")
        if max_buffer_chars is not None:
            cap = _require_non_bool_int(max_buffer_chars, "max_buffer_chars")
            if cap <= 0:
                raise ValueError("max_buffer_chars must be positive")
            self._max_buffer_chars: int | None = cap
        else:
            self._max_buffer_chars = None

        self._delimiter = delimiter
        self._overlap_len = len(delimiter) - 1
        self._pending_parts: list[str] = []
        self._new_chunks: list[str] = []
        self._buffered_chars = 0

    @property
    def buffered_chars(self) -> int:
        """Return total number of buffered characters in O(1)."""
        return self._buffered_chars

    def append(self, chunk: str) -> None:
        """Append a chunk without mutating state if max_buffer_chars would be exceeded."""
        if not isinstance(chunk, str):
            raise TypeError(f"chunk must be str, got {type(chunk).__name__}")
        if not chunk:
            return
        if (
            self._max_buffer_chars is not None
            and self._buffered_chars + len(chunk) > self._max_buffer_chars
        ):
            raise ValueError(
                f"Buffer overflow: {self._buffered_chars + len(chunk)} > {self._max_buffer_chars}"
            )
        self._new_chunks.append(chunk)
        self._buffered_chars += len(chunk)

    def drain_complete(self) -> list[str]:
        """Extract all complete segments in O(N) amortized time."""
        if not self._new_chunks:
            return []

        new_data = "".join(self._new_chunks)
        self._new_chunks.clear()

        prefix = ""
        if self._overlap_len > 0 and self._pending_parts:
            collected: list[str] = []
            remaining_need = self._overlap_len
            while remaining_need > 0 and self._pending_parts:
                tail_part = self._pending_parts.pop()
                if len(tail_part) > remaining_need:
                    split_at = len(tail_part) - remaining_need
                    self._pending_parts.append(tail_part[:split_at])
                    collected.append(tail_part[split_at:])
                    remaining_need = 0
                else:
                    collected.append(tail_part)
                    remaining_need -= len(tail_part)
            collected.reverse()
            prefix = "".join(collected)

        candidate = prefix + new_data if prefix else new_data
        parts = candidate.split(self._delimiter)
        if len(parts) == 1:
            if candidate:
                self._pending_parts.append(candidate)
            return []

        first_line = (
            "".join(self._pending_parts) + parts[0]
            if self._pending_parts
            else parts[0]
        )
        complete = [first_line, *parts[1:-1]]
        tail = parts[-1]
        self._pending_parts = [tail] if tail else []
        self._buffered_chars = len(tail)
        return complete

    def flush(self) -> str:
        """Join and return all remaining buffered text, resetting buffer to empty."""
        if not self._pending_parts and not self._new_chunks:
            return ""
        if self._new_chunks:
            self._pending_parts.extend(self._new_chunks)
            self._new_chunks.clear()
        remainder = "".join(self._pending_parts)
        self._pending_parts.clear()
        self._buffered_chars = 0
        return remainder

    def clear(self) -> None:
        """Drop all buffered references and reset character count to 0."""
        self._pending_parts.clear()
        self._new_chunks.clear()
        self._buffered_chars = 0


class _TrieNode:
    __slots__ = ("children", "entry")

    def __init__(self) -> None:
        self.children: dict[int, _TrieNode] = {}
        self.entry: tuple[tuple[int, ...], str] | None = None


class TokenPrefixRegistry:
    """LLM prompt-prefix registry keyed by immutable tuple[int, ...] token IDs."""

    def __init__(self) -> None:
        self._root = _TrieNode()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def register(self, token_ids: Sequence[int], label: str) -> tuple[int, ...]:
        """Register token_ids -> label and return canonical immutable tuple key."""
        key = _validate_token_ids(token_ids)
        if not key:
            raise ValueError("token_ids must not be empty")
        if not isinstance(label, str):
            raise TypeError(f"label must be str, got {type(label).__name__}")

        stored_label = sys.intern(label) if label.isascii() else label
        node = self._root
        for token in key:
            next_node = node.children.get(token)
            if next_node is None:
                next_node = _TrieNode()
                node.children[token] = next_node
            node = next_node

        if node.entry is None:
            self._size += 1
        node.entry = (key, stored_label)
        return key

    def lookup_longest_prefix(
        self,
        token_ids: Sequence[int],
    ) -> tuple[tuple[int, ...], str] | None:
        """Find the longest registered prefix matching token_ids in O(m) time."""
        if isinstance(token_ids, (str, bytes, bytearray)) or not isinstance(token_ids, Sequence):
            raise TypeError("token_ids must be a sequence of ints, not str/bytes")

        node: _TrieNode | None = self._root
        best: tuple[tuple[int, ...], str] | None = None
        for token in token_ids:
            if isinstance(token, bool) or not isinstance(token, int):
                raise TypeError(f"All token IDs must be non-bool ints, got {type(token).__name__}")
            if node is not None:
                node = node.children.get(token)
                if node is not None and node.entry is not None:
                    best = node.entry
        return best

    def entries(self) -> tuple[tuple[tuple[int, ...], str], ...]:
        """Return an immutable sorted snapshot using iterative traversal."""
        collected: list[tuple[tuple[int, ...], str]] = []
        stack: list[_TrieNode] = [self._root]
        while stack:
            node = stack.pop()
            if node.entry is not None:
                collected.append(node.entry)
            if node.children:
                stack.extend(node.children.values())
        collected.sort(key=lambda item: item[0])
        return tuple(collected)
