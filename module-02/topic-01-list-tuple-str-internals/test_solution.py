"""Comprehensive pytest suite for Day 4 solution."""

from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solution import (
    StreamingChunkBuffer,
    TokenPrefixRegistry,
    allocate_grid,
    consume_prefix_lines,
    deduplicate_preserving_order,
    inspect_string_layout,
)


def test_inspect_string_layout_encodings() -> None:
    empty = inspect_string_layout("")
    assert empty == {
        "char_count": 0,
        "utf8_bytes": 0,
        "sys_bytes": sys.getsizeof(""),
        "max_codepoint": 0,
        "encoding_kind": "ascii",
        "bytes_per_char": 1,
    }

    ascii_info = inspect_string_layout("a" * 100)
    assert ascii_info["encoding_kind"] == "ascii"
    assert ascii_info["bytes_per_char"] == 1
    assert ascii_info["utf8_bytes"] == 100

    latin1_info = inspect_string_layout("caf\u00e9")
    assert latin1_info["encoding_kind"] == "latin1"
    assert latin1_info["bytes_per_char"] == 1
    assert latin1_info["char_count"] == 4
    assert latin1_info["utf8_bytes"] == 5

    ucs2_info = inspect_string_layout("\u65e5\u672c\u8a9e")
    assert ucs2_info["encoding_kind"] == "ucs2"
    assert ucs2_info["bytes_per_char"] == 2
    assert ucs2_info["utf8_bytes"] == 9

    ucs4_text = "a" * 99 + "\U0001f600"
    ucs4_info = inspect_string_layout(ucs4_text)
    assert ucs4_info["encoding_kind"] == "ucs4"
    assert ucs4_info["bytes_per_char"] == 4
    assert ucs4_info["utf8_bytes"] == 103
    assert int(ucs4_info["sys_bytes"]) > int(ascii_info["sys_bytes"]) + 250


def test_inspect_string_layout_rejects_non_str() -> None:
    for bad in (b"hello", 123, None, ["a"]):
        with pytest.raises(TypeError):
            inspect_string_layout(bad)  # type: ignore[arg-type]


def test_consume_prefix_lines_basic_and_boundaries() -> None:
    chunks = ["alpha\nbe", "ta\n\ngam", "ma"]
    original = list(chunks)
    lines, remainder = consume_prefix_lines(chunks)
    assert lines == ["alpha", "beta", ""]
    assert remainder == "gamma"
    assert chunks == original

    assert consume_prefix_lines([]) == ([], "")
    assert consume_prefix_lines(["no-newline"]) == ([], "no-newline")
    assert consume_prefix_lines(["done\n"]) == (["done"], "")


def test_consume_prefix_lines_multichar_split_delimiter() -> None:
    chunks = ["row1\r", "\nrow2\r", "\n", "\r\ntail"]
    lines, remainder = consume_prefix_lines(chunks, delimiter="\r\n")
    assert lines == ["row1", "row2", ""]
    assert remainder == "tail"


def test_consume_prefix_lines_validation() -> None:
    with pytest.raises(ValueError):
        consume_prefix_lines(["a"], delimiter="")
    with pytest.raises(TypeError):
        consume_prefix_lines(["a"], delimiter=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        consume_prefix_lines(["ok", b"bad"])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        consume_prefix_lines("not-a-list")  # type: ignore[arg-type]


def test_allocate_grid_no_aliasing_and_edges() -> None:
    grid = allocate_grid(3, 4, fill_value=7)
    assert grid == [[7, 7, 7, 7], [7, 7, 7, 7], [7, 7, 7, 7]]
    assert grid[0] is not grid[1]
    assert grid[1] is not grid[2]
    grid[0][1] = 99
    assert grid[1][1] == 7
    assert grid[2][1] == 7

    assert allocate_grid(0, 3) == []
    assert allocate_grid(2, 0) == [[], []]

    with pytest.raises(ValueError):
        allocate_grid(-1, 2)
    with pytest.raises(ValueError):
        allocate_grid(2, -1)
    with pytest.raises(TypeError):
        allocate_grid(True, 2)
    with pytest.raises(TypeError):
        allocate_grid(2, 2, fill_value=False)
    with pytest.raises(TypeError):
        allocate_grid(2.0, 2)  # type: ignore[arg-type]


def test_deduplicate_preserving_order_and_traps() -> None:
    assert deduplicate_preserving_order(["b", "a", "b", "c", "a", "d"]) == ["b", "a", "c", "d"]
    assert deduplicate_preserving_order(("x", "x", "y")) == ["x", "y"]
    assert deduplicate_preserving_order([]) == []

    for trap in ("abc", b"abc", bytearray(b"abc"), 123, None):
        with pytest.raises(TypeError):
            deduplicate_preserving_order(trap)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        deduplicate_preserving_order(["ok", 42])  # type: ignore[list-item]


def test_streaming_chunk_buffer_multichar_char_by_char() -> None:
    buf = StreamingChunkBuffer(delimiter="<END>")
    payload = "first<END>second<END><END>tail"
    emitted: list[str] = []
    for ch in payload:
        buf.append(ch)
        emitted.extend(buf.drain_complete())
    assert emitted == ["first", "second", ""]
    assert buf.buffered_chars == len("tail")
    assert buf.flush() == "tail"
    assert buf.buffered_chars == 0
    assert buf.flush() == ""


def test_streaming_chunk_buffer_overlap_across_multiple_parts() -> None:
    buf = StreamingChunkBuffer(delimiter="aba")
    buf.append("x")
    assert buf.drain_complete() == []
    buf.append("a")
    assert buf.drain_complete() == []
    buf.append("b")
    assert buf.drain_complete() == []
    buf.append("a")
    assert buf.drain_complete() == ["x"]
    assert buf.buffered_chars == 0


def test_streaming_chunk_buffer_capacity_exception_safety_and_clear() -> None:
    buf = StreamingChunkBuffer(delimiter="\n", max_buffer_chars=5)
    buf.append("hi\n")
    assert buf.buffered_chars == 3
    with pytest.raises(ValueError):
        buf.append("123")  # 3 + 3 > 5 must not mutate state
    assert buf.buffered_chars == 3
    buf.append("ok")  # exact fit: 3 + 2 == 5
    assert buf.drain_complete() == ["hi"]
    assert buf.buffered_chars == 2
    buf.clear()
    assert buf.buffered_chars == 0
    assert buf.flush() == ""


def test_streaming_chunk_buffer_validation() -> None:
    with pytest.raises(ValueError):
        StreamingChunkBuffer(delimiter="")
    with pytest.raises(TypeError):
        StreamingChunkBuffer(delimiter=b"\n")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        StreamingChunkBuffer(max_buffer_chars=0)
    with pytest.raises(ValueError):
        StreamingChunkBuffer(max_buffer_chars=-5)
    with pytest.raises(TypeError):
        StreamingChunkBuffer(max_buffer_chars=True)
    buf = StreamingChunkBuffer()
    with pytest.raises(TypeError):
        buf.append(123)  # type: ignore[arg-type]
    buf.append("")
    assert buf.buffered_chars == 0
    assert buf.drain_complete() == []


def test_streaming_chunk_buffer_linear_scaling() -> None:
    buf = StreamingChunkBuffer(delimiter="\n")
    t0 = time.perf_counter()
    emitted = 0
    for i in range(20_000):
        buf.append("a")
        if i % 500 == 499:
            buf.append("\n")
        emitted += len(buf.drain_complete())
    elapsed = time.perf_counter() - t0
    assert emitted == 40
    assert buf.buffered_chars == 0
    assert elapsed < 1.0


def test_token_prefix_registry_aliasing_lookup_and_interning() -> None:
    reg = TokenPrefixRegistry()
    assert len(reg) == 0

    caller_list = [101, 202, 303]
    key_short = reg.register([101, 202], "system_prompt")
    key_long = reg.register(caller_list, "system_prompt")
    caller_list[0] = 999  # must not affect registry key

    assert isinstance(key_long, tuple)
    assert key_long == (101, 202, 303)
    assert len(reg) == 2

    match_long = reg.lookup_longest_prefix([101, 202, 303, 404, 505])
    assert match_long == ((101, 202, 303), "system_prompt")
    assert reg.lookup_longest_prefix([101, 202, 999]) == (key_short, "system_prompt")
    assert reg.lookup_longest_prefix([101]) is None
    assert reg.lookup_longest_prefix([]) is None

    # ASCII labels are interned
    snap = reg.entries()
    assert isinstance(snap, tuple)
    assert len(snap) == 2
    assert snap[0][1] is snap[1][1]

    # Overwriting existing prefix keeps len unchanged
    reg.register((101, 202), "system_v2")
    assert len(reg) == 2
    assert reg.lookup_longest_prefix([101, 202, 7]) == ((101, 202), "system_v2")


def test_token_prefix_registry_deep_prefix_iterative_and_validation() -> None:
    reg = TokenPrefixRegistry()
    deep = tuple(range(1_500))  # exceeds default Python recursion limit (1000)
    reg.register(deep, "deep_ctx")
    assert reg.lookup_longest_prefix(deep + (9999,)) == (deep, "deep_ctx")
    assert reg.entries() == ((deep, "deep_ctx"),)

    with pytest.raises(ValueError):
        reg.register([], "empty")
    with pytest.raises(TypeError):
        reg.register("123", "bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        reg.register(b"123", "bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        reg.register([1, True], "bad")
    with pytest.raises(TypeError):
        reg.register([1, 2], 42)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        reg.lookup_longest_prefix("123")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        reg.lookup_longest_prefix([1, "bad"])  # type: ignore[list-item]
