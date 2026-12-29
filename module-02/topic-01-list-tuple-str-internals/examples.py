"""Day 4 runnable demos: list, tuple & str CPython internals and Big-O mechanics."""

from __future__ import annotations

from collections import deque
import gc
import sys
import time


def demo_list_overallocation() -> None:
    """Observe CPython PyListObject capacity jumps via sys.getsizeof."""
    items: list[int] = []
    last_bytes = sys.getsizeof(items)
    transitions: list[tuple[int, int]] = [(0, last_bytes)]
    for i in range(65):
        items.append(i)
        current_bytes = sys.getsizeof(items)
        if current_bytes != last_bytes:
            transitions.append((len(items), current_bytes))
            last_bytes = current_bytes

    print("[1] list growth transitions (len, sys.getsizeof):")
    print("   ", transitions)
    assert transitions[0][0] == 0
    assert len(transitions) > 4

    items.clear()
    cleared_bytes = sys.getsizeof(items)
    print(f"    after clear(): len={len(items)}, bytes={cleared_bytes}")
    assert cleared_bytes == transitions[0][1]


def demo_tuple_vs_list_memory_and_gc() -> None:
    """Compare list vs tuple memory footprint and cyclic GC tracking."""
    sample_list = [1, "hello", 3.14]
    sample_tuple = (1, "hello", 3.14)
    tracked_tuple = (1, ["mutable"])

    gc.collect()
    print("[2] tuple vs list footprint & GC tracking:")
    print(f"    list  size={sys.getsizeof(sample_list)}B tracked={gc.is_tracked(sample_list)}")
    print(f"    tuple size={sys.getsizeof(sample_tuple)}B tracked={gc.is_tracked(sample_tuple)}")
    print(f"    mixed tuple tracked={gc.is_tracked(tracked_tuple)}")

    assert sys.getsizeof(sample_tuple) < sys.getsizeof(sample_list)
    assert gc.is_tracked(sample_list) is True
    assert gc.is_tracked(sample_tuple) is False
    assert gc.is_tracked(tracked_tuple) is True


def demo_str_pep393_width_upgrade() -> None:
    """Show how one UCS-4 character upgrades an entire string to 4 bytes/char."""
    ascii_text = "a" * 1000
    latin1_text = "a" * 999 + "\u00e9"
    ucs2_text = "a" * 999 + "\u65e5"
    ucs4_text = "a" * 999 + "\U0001f600"

    sizes = {
        "ascii": sys.getsizeof(ascii_text),
        "latin1": sys.getsizeof(latin1_text),
        "ucs2": sys.getsizeof(ucs2_text),
        "ucs4": sys.getsizeof(ucs4_text),
    }
    print("[3] PEP 393 str memory for 1000 chars (64-bit Python 3.12):")
    print(f"    {sizes}")
    assert sizes["ascii"] < sizes["ucs2"] < sizes["ucs4"]
    assert sizes["ucs4"] - sizes["ascii"] > 2500


def drain_fifo_naive(count: int) -> int:
    # Naive implementation: O(n^2) shifting on every pop(0)
    queue = list(range(count))
    total = 0
    while queue:
        total += queue.pop(0)
    return total


def drain_fifo_production(count: int) -> int:
    # Production-grade implementation: O(n) block-linked deque popleft
    queue = deque(range(count))
    total = 0
    while queue:
        total += queue.popleft()
    return total


def concat_aliased_naive(chunks: list[str]) -> tuple[str, int]:
    # Naive implementation: keeping a second reference disables CPython's
    # refcount == 1 in-place resize, degrading to O(n^2) copying.
    out = ""
    last_snapshot = out
    checksum = 0
    for chunk in chunks:
        out += chunk
        last_snapshot = out
        checksum += len(last_snapshot)
    return out, checksum


def concat_production(chunks: list[str]) -> tuple[str, int]:
    # Production-grade implementation: single O(n) allocation with "".join()
    out = "".join(chunks)
    running = 0
    checksum = 0
    for chunk in chunks:
        running += len(chunk)
        checksum += running
    return out, checksum


def parse_lines_naive(chunks: list[str], delimiter: str = "\n") -> tuple[list[str], str]:
    # Naive implementation: O(n^2) due to repeated buf = buf[idx + len(delim):]
    buf = ""
    lines: list[str] = []
    delim_len = len(delimiter)
    for chunk in chunks:
        buf += chunk
        while (idx := buf.find(delimiter)) != -1:
            lines.append(buf[:idx])
            buf = buf[idx + delim_len :]
    return lines, buf


def parse_lines_production(chunks: list[str], delimiter: str = "\n") -> tuple[list[str], str]:
    # Production-grade implementation: O(n) single join + C-level split
    if not chunks:
        return [], ""
    parts = "".join(chunks).split(delimiter)
    return parts[:-1], parts[-1]


def demo_benchmarks() -> None:
    """Run fast, deterministic comparisons of naive vs. production patterns."""
    n_fifo = 25_000
    t0 = time.perf_counter()
    r_naive = drain_fifo_naive(n_fifo)
    t_fifo_naive = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    r_prod = drain_fifo_production(n_fifo)
    t_fifo_prod = (time.perf_counter() - t0) * 1000
    assert r_naive == r_prod
    print(f"[4] FIFO drain (n={n_fifo}): naive={t_fifo_naive:.2f}ms prod={t_fifo_prod:.2f}ms")

    chunks = ["tok_" for _ in range(15_000)]
    t0 = time.perf_counter()
    s_naive, c_naive = concat_aliased_naive(chunks)
    t_cat_naive = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    s_prod, c_prod = concat_production(chunks)
    t_cat_prod = (time.perf_counter() - t0) * 1000
    assert s_naive == s_prod and c_naive == c_prod
    print(f"[5] Aliased str concat (n={len(chunks)}): naive={t_cat_naive:.2f}ms prod={t_cat_prod:.2f}ms")

    stream_payload = "".join(f"event-{i}\n" for i in range(6_000))
    stream_chunks = [stream_payload[i : i + 1000] for i in range(0, len(stream_payload), 1000)]
    t0 = time.perf_counter()
    lines_n, rem_n = parse_lines_naive(stream_chunks)
    t_parse_naive = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    lines_p, rem_p = parse_lines_production(stream_chunks)
    t_parse_prod = (time.perf_counter() - t0) * 1000
    assert lines_n == lines_p and rem_n == rem_p
    print(f"[6] Line framing (lines=6000): naive={t_parse_naive:.2f}ms prod={t_parse_prod:.2f}ms")


def demo_faang_traps() -> None:
    """Demonstrate shallow aliasing and tuple augmented-assignment mutation."""
    # Trap 1: [[0] * 3] * 3 shares one inner PyListObject
    naive_grid = [[0] * 3] * 3
    naive_grid[0][0] = 99
    prod_grid = [[0] * 3 for _ in range(3)]
    prod_grid[0][0] = 99
    assert naive_grid[1][0] == 99 and naive_grid[2][0] == 99
    assert prod_grid[1][0] == 0 and prod_grid[2][0] == 0

    # Trap 2: t[0] += [4] mutates inner list THEN raises TypeError
    tup: tuple[list[int], int] = ([1, 2], 3)
    caught = False
    try:
        tup[0] += [4]  # type: ignore[misc]
    except TypeError:
        caught = True
    assert caught and tup[0] == [1, 2, 4]

    print("[7] FAANG traps verified: shallow grid aliasing & tuple += paradox.")


if __name__ == "__main__":
    demo_list_overallocation()
    demo_tuple_vs_list_memory_and_gc()
    demo_str_pep393_width_upgrade()
    demo_benchmarks()
    demo_faang_traps()
    print("All Day 4 examples passed.")
