# Day 4 — list, tuple & str CPython Internals and Big-O Mechanics

## 1. CPython & Memory Mental Model

Every performance, memory, and concurrency surprise in Python sequences stems from one fact: `list` and `tuple` are **pointer arrays** (`PyObject*`), not contiguous value arrays, whereas `str` uses a **compact inline character buffer** (PEP 393) whose byte width upgrades across the *entire* string if a single high code point appears.

### 1.1 `PyListObject`: Over-Allocated Dynamic Pointer Array

On 64-bit CPython 3.12, an empty `list` costs **56 bytes** (`PyGC_Head` 16B + `PyObject_VAR_HEAD` 24B + `ob_item` pointer 8B + `allocated` 8B). The elements live in a *separate* heap buffer pointed to by `ob_item`:

```text
PyListObject (56B on 64-bit)           Heap array (ob_item)
+--------------------------+           +-----+-----+-----+-----+-----+-----+
| PyGC_Head (16B)          |     +---> | ptr | ptr | ptr | ... | --- | --- |
| ob_refcnt (8B)           |     |     +-----+-----+-----+-----+-----+-----+
| ob_type   (8B)           |     |      [0]   [1]   [2]   unused slack
| ob_size   (8B) = 3       |     |       |
| ob_item   (8B) ----------+-----+       +--> PyObject (separate heap alloc)
| allocated (8B) = 6       |
+--------------------------+
```

When `ob_size == allocated`, CPython's `list_resize()` in `Objects/listobject.c` grows the backing array using an ~1.125x asymptotic factor (rounded down to a multiple of 4):

```text
new_allocated = ((newsize + (newsize >> 3) + 6) & ~3)
```

For single-element `append()`, backing capacities step through `0, 4, 8, 16, 24, 32, 40, 52, 64, 76, 92, ...`. That slack guarantees amortized **O(1)** `append()` and `pop()` from the tail.

Key consequences:
- **Memory retention on shrink**: `pop()`/`del` only shrinks `ob_item` when `newsize < allocated // 2`. After a traffic spike drains from 1M items down to 100 items, the buffer shrinks gradually; calling `lst.clear()` drops `allocated` to `0` immediately.
- **Double allocation & indirection**: Every `list[int]` of 1,000,000 distinct ints allocates 8 MB for pointers *plus* ~28 MB for `PyLongObject` instances scattered across the heap.

### 1.2 `PyTupleObject`: Single-Allocation Immutable Array

On 64-bit CPython 3.12, an empty `tuple` costs **40 bytes** (`PyGC_Head` 16B + `PyObject_VAR_HEAD` 24B). Unlike `list`, `ob_item` is embedded **inline** right after the header — one heap allocation, zero over-allocation:

```text
PyTupleObject (40B + 8B * N, single allocation)
+--------------------------+-----+-----+-----+
| PyGC_Head (16B)          | ptr | ptr | ptr |
| ob_refcnt (8B)           +-----+-----+-----+
| ob_type   (8B)            [0]   [1]   [2]
| ob_size   (8B) = 3
+--------------------------+
```

Key CPython optimizations:
- **Empty singleton**: `()` is a process-wide singleton (`() is ()` is `True`).
- **Freelist**: Small tuples (sizes 1–20) are cached in an internal freelist (`PyTuple_MAXFREELIST = 2000` per size in CPython 3.12), dramatically reducing `malloc`/`free` churn for return values and dict keys.
- **Compile-time constant folding**: Literal tuples of constants (`(1, 2, 3)`) are stored directly in `code_obj.co_consts` and reused with zero construction cost per call.
- **GC untracking**: If a tuple contains *only* atomic/immutable objects (ints, floats, strs, tuples of atomics), the cyclic GC **untracks** it (`gc.is_tracked((1, "a"))` is `False` after collection), cutting GC pause overhead at scale.
- **Shallow immutability only**: A tuple's `PyObject*` slots cannot be rebound, but any mutable object referenced by a slot (e.g., `([1], 2)`) can still be mutated in place — which also makes the tuple unhashable.

### 1.3 `PyUnicodeObject` (PEP 393 + PEP 623 in Python 3.12)

Python 3 `str` objects store code points inline using the *smallest fixed width* that fits the **maximum code point** in the string:

| Representation | Code Point Range | Bytes / Char | Struct Header (64-bit, 3.12) |
|---|---|---:|---:|
| Compact ASCII | `U+0000` – `U+007F` | 1 | `PyASCIIObject` (40B + NUL) |
| Compact Latin-1 | `U+0080` – `U+00FF` | 1 | `PyCompactUnicodeObject` (56B + NUL) |
| Compact UCS-2 | `U+0100` – `U+FFFF` | 2 | `PyCompactUnicodeObject` (56B + 2B NUL) |
| Compact UCS-4 | `U+10000` – `U+10FFFF` | 4 | `PyCompactUnicodeObject` (56B + 4B NUL) |

Python 3.12 **PEP 623** removed the legacy `wstr` and `wstr_length` pointers from `PyASCIIObject`/`PyCompactUnicodeObject`, shrinking every compact ASCII string by **8 bytes** (`sys.getsizeof("") == 41` on 64-bit 3.12 vs. 49 in 3.11) and every non-ASCII compact string by **16 bytes**.

Critical `str` internals:
- **Single-char width upgrade**: Appending one emoji (`"\U0001f600"`) to a 100,000-character ASCII string reallocates and upgrades all 100,001 characters to UCS-4 (**4 bytes/char** — 4x memory!).
- **Cached hash**: `hash` is cached inside the struct header on first `hash(s)` call, making repeated dict/set lookups skip rehashing.
- **Interning (`sys.intern`)**: Deduplicates identifiers and selected ASCII strings in an internal dict so pointer equality checks succeed fast. Never rely on `is` for string value equality.
- **Fragile `+=` optimization**: CPython's bytecode loop (`unicode_concatenate` in `ceval.c`) can resize a `str` in place *only* if its reference count is exactly 1. The instant another variable, snapshot, or closure holds a reference, `s += chunk` collapses to **O(n²)** copying.
- **Copy-on-slice vs. exact full-slice**: Slicing a substring `s[a:b]` allocates and copies **O(b - a)** bytes (preventing the memory-pinning leaks of Go/older Java views). Full-slicing exact immutable `str[:]` or `tuple[:]` returns the original object in **O(1)**.

## 2. Naive vs. Production-Grade Code

### Pattern A: FIFO Queue Draining

```python
# Naive: O(n^2) — every pop(0) shifts all remaining pointers left
queue = list(range(50_000))
while queue:
    item = queue.pop(0)

# Production-grade: O(n) — deque is a doubly-linked list of 64-pointer blocks
from collections import deque
queue = deque(range(50_000))
while queue:
    item = queue.popleft()
```

### Pattern B: Incremental String Assembly

```python
# Naive: O(n^2) when `out` is aliased (e.g., logging/snapshot/closure)
def build_response(chunks: list[str]) -> str:
    out = ""
    history = []
    for c in chunks:
        out += c
        history.append(out)  # bumps refcount -> disables in-place resize!
    return out

# Production-grade: O(n) single exact allocation (or io.StringIO for writes)
def build_response(chunks: list[str]) -> str:
    return "".join(chunks)
```

### Pattern C: Streaming Delimited Line Parsing

```python
# Naive: O(n^2) — repeatedly slices remainder and copies unread bytes
def parse_naive(chunks: list[str], delim: str = "\n") -> tuple[list[str], str]:
    buf = ""
    lines: list[str] = []
    for chunk in chunks:
        buf += chunk
        while (idx := buf.find(delim)) != -1:
            lines.append(buf[:idx])
            buf = buf[idx + len(delim):]  # O(len(buf)) copy every line!
    return lines, buf

# Production-grade: O(n) single join + C-level split
def parse_prod(chunks: list[str], delim: str = "\n") -> tuple[list[str], str]:
    if not chunks:
        return [], ""
    parts = "".join(chunks).split(delim)
    return parts[:-1], parts[-1]
```

### Pattern D: 2D Matrix Initialization & Order-Preserving Dedup

```python
# Naive: row aliasing bug + O(n^2) membership check
bad_grid = [[0] * 4] * 3      # All 3 rows share ONE PyListObject!
bad_dedup = []
for x in items:
    if x not in bad_dedup:    # O(n) linear scan per item
        bad_dedup.append(x)

# Production-grade: independent row allocations + O(n) C-level dedup
good_grid = [[0] * 4 for _ in range(3)]
good_dedup = list(dict.fromkeys(items))
```

## 3. Time, Space & GIL Impact

### Big-O Complexity Matrix

| Operation | `list` | `tuple` | `str` | `collections.deque` |
|---|---|---|---|---|
| Index `s[i]` | O(1) | O(1) | O(1) | O(n) |
| Slice `s[a:b]` | O(b - a) | O(b - a) * | O(b - a) * | unsupported |
| Append tail | O(1) amort. | N/A | N/A (fragile `+=`) | O(1) |
| Pop tail | O(1) | N/A | N/A | O(1) |
| Insert/Pop index `0` | **O(n)** | N/A | N/A | **O(1)** |
| Membership `x in s` | **O(n)** | **O(n)** | O(n * m) | **O(n)** |
| `len(s)` | O(1) | O(1) | O(1) | O(1) |
| Copy / `s + t` | O(n + m) | O(n + m) | O(n + m) | O(n + m) |
| `list.sort()` (Timsort) | O(n log n) worst, O(n) nearly-sorted | N/A | N/A | N/A |

*Full slice `t[:]` on exact `tuple`/`str` types returns the original object in O(1).

### Cache Locality & Pointer Chasing

Contiguous `PyObject*` pointer arrays keep pointer traversal cache-friendly, *but* dereferencing each pointer jumps to scattered heap addresses (`PyLongObject`, `PyFloatObject`, `PyUnicodeObject`). For dense numeric work, `array('d')` or NumPy `ndarray` packs raw 4B/8B values contiguously with zero per-element object header — typically **7x–10x smaller** and dramatically faster for SIMD vectorization.

### GIL Impact Under Load

- **Single bytecode atomicity != thread safety**: Historically `list.append()` runs inside one bytecode opcode under the GIL, yet compound operations (`if x not in lst: lst.append(x)`) always race. Python 3.13+ free-threading (PEP 703) relies on per-object locks rather than a global GIL — always synchronize shared mutable lists explicitly with `threading.Lock` or `asyncio` ownership.
- **Long C-level GIL holds**: `list.sort()` (with Python key functions releasing/reacquiring, or pure C comparisons holding continuously), `"".join(huge_list)`, `str.split()`, and UTF-8 `encode`/`decode` on 100+ MB buffers execute in C while holding the GIL, causing tail-latency spikes across sibling threads (e.g., health-check or background heartbeat threads).

## 4. Production Backend & AI/ML Use Cases

### Backend Engineering (FastAPI, SQLAlchemy, Redis, Celery/ARQ, Docker)

- **SSE / Chunked Response Assembly**: Streaming handlers accumulate chunks in `list[str]` or `io.StringIO` and enforce byte limits (`len(s.encode("utf-8"))`) rather than `len(s)` alone — defending Docker containers from OOM caused by 4-byte UTF-8 / UCS-4 payloads.
- **SQLAlchemy Bulk Row Fetching**: Reading 500k rows as `tuple`s via `fetchmany()` instead of `dict`s or `list`s eliminates dynamic over-allocation slack and lets the cyclic GC untrack tuples of primitives, slashing RSS and GC pauses.
- **Rate Limiters & Worker Queues**: Sliding-window timestamps in `list` cause p99 latency spikes whenever `pop(0)` shifts tens of thousands of entries; `collections.deque` keeps expiry strictly O(1) amortized.
- **Log/JSONL Framing**: Services reading socket chunks or Redis Streams avoid `buf = buf[idx + 1:]` loops by appending to a chunk buffer and scanning only newly arrived bytes (plus `len(delimiter) - 1` overlap characters for multi-char delimiters).

### AI & ML Systems (PyTorch, NumPy, Polars, ONNX, vLLM)

- **LLM Token Streaming & History Snapshots**: Accumulating decoded tokens with `text += tok` while capturing intermediate snapshots (e.g., for SSE heartbeats or moderation checks) breaks CPython's refcount == 1 optimization and produces quadratic CPU spikes on 16k–128k token generations.
- **Prefix / KV-Cache Registries**: Converting incoming `list[int]` BPE token IDs to immutable `tuple[int, ...]` keys defends against caller mutation; storing prefixes in a Trie avoids O(m²) tuple-slice probing (`key[:L]`) during longest-prefix lookup.
- **High-Cardinality String Deduplication**: Feature pipelines and Polars/Python ETL boundaries apply `sys.intern()` to repeated ASCII keys (model IDs, tenant names, label classes), keeping pointer footprints flat across millions of rows.
- **DataLoader Memory Bloat**: Storing float embeddings as Python `list[float]` consumes ~36 bytes/element (8B pointer + 24B `PyFloatObject` + allocator overhead) instead of 4 bytes/element in NumPy/PyTorch `float32` tensors — **9x waste** before hitting the GPU.

## 5. FAANG Interview Traps

1. **Shallow multiplication aliasing (`[[0] * m] * n`)**: Repeats the same inner `PyListObject` pointer `n` times. Mutating `grid[0][0]` mutates every row simultaneously.
2. **The `t[0] += [4]` paradox**: Given `t = ([1, 2], 3)`, executing `t[0] += [4]` executes `INPLACE_ADD` (which mutates `[1, 2]` to `[1, 2, 4]`), then `STORE_SUBSCR` attempts to reassign `t[0]`, raising **`TypeError: 'tuple' object does not support item assignment`** — *after* the list was already mutated!
3. **Mutable default arguments (`def f(x, acc=[]):`)**: The default `list` lives in `f.__defaults__` for the lifetime of the function object and is shared across every call.
4. **Mutating a `list` while iterating forward**: Removing elements shifts subsequent elements left while the list iterator increments its internal index, silently skipping items.
5. **`s1 is s2` string identity trap**: Works accidentally for compile-time identifier-like ASCII strings via interning, then breaks silently in production for dynamically constructed strings, spaces, or Unicode.
6. **Quadratic slicing in parsers (`buf = buf[n:]`)**: Every iteration allocates and copies the unread suffix; processing a 10 MB stream in 64-byte frames copies ~800 GB total.
7. **Confusing `tuple` immutability with hashability**: `hash((1, [2]))` raises `TypeError: unhashable type: 'list'` because tuple hashing recursively hashes every element.
8. **Confusing `len(s)` with memory/wire bytes**: `len("😀") == 1`, `len("😀".encode("utf-8")) == 4`, and `sys.getsizeof("😀") == 64` (on 64-bit CPython 3.12). Security limits that check only `len(s)` undercount memory by up to **4x**.

## 6. Checkpoint Challenge

Implement the following strictly typed Python 3.12+ components in `checkpoint.py` using only the standard library (exact signatures must match `solution.py`):

1. `inspect_string_layout(text: str) -> dict[str, int | str]`
   - Validate `text` is a `str` (raise `TypeError` otherwise).
   - Return a dict with keys `char_count`, `utf8_bytes`, `sys_bytes` (`sys.getsizeof(text)`), `max_codepoint` (`0` for empty string), `encoding_kind` (`"ascii"`, `"latin1"`, `"ucs2"`, or `"ucs4"`), and `bytes_per_char` (`1`, `2`, or `4`).

2. `consume_prefix_lines(stream_chunks: list[str], delimiter: str = "\n") -> tuple[list[str], str]`
   - Extract all complete `delimiter`-terminated segments across arbitrary chunk boundaries (including multi-character delimiters split across chunks) in **O(N)** time and space.
   - Return `(complete_lines, remainder)`. Never mutate `stream_chunks`.
   - Raise `TypeError` for non-`str` delimiter or chunks, and `ValueError` if `delimiter == ""`.

3. `allocate_grid(rows: int, cols: int, fill_value: int = 0) -> list[list[int]]`
   - Allocate a `rows x cols` grid where every row is a distinct `list` object (zero aliasing).
   - Validate `rows`, `cols`, `fill_value` are non-`bool` `int`s (`TypeError`), and `rows >= 0`, `cols >= 0` (`ValueError`).

4. `deduplicate_preserving_order(items: Sequence[str]) -> list[str]`
   - Deduplicate `items` in **O(n)** time preserving first-seen order.
   - Reject `str`/`bytes`/`bytearray` passed as `items` (classic Python iteration trap) and non-`str` elements with `TypeError`.

5. `StreamingChunkBuffer`
   - `__init__(self, delimiter: str = "\n", max_buffer_chars: int | None = None) -> None`: validate non-empty `str` delimiter and optional positive non-`bool` `int` bound.
   - `buffered_chars` property: O(1) count of currently buffered characters.
   - `append(self, chunk: str) -> None`: validate `str`; enforce `max_buffer_chars` **exception-safely** (raise `ValueError` without mutating buffer state on overflow).
   - `drain_complete(self) -> list[str]`: return all complete segments while preserving **O(N)** amortized complexity across repeated single-character appends and drains (including multi-character delimiters split across chunks).
   - `flush(self) -> str`: return remaining incomplete text and clear buffer.
   - `clear(self) -> None`: release all buffered references and reset counter to `0`.

6. `TokenPrefixRegistry`
   - Backed by a trie (no O(m²) tuple-slice probing!) with immutable `tuple[int, ...]` canonical keys and `sys.intern()` for ASCII labels.
   - `register(self, token_ids: Sequence[int], label: str) -> tuple[int, ...]`: validate non-empty sequence of non-`bool` ints (reject `str`/`bytes`/`bytearray`) and `str` label; defend against caller mutation of `list[int]`; return canonical `tuple[int, ...]`.
   - `lookup_longest_prefix(self, token_ids: Sequence[int]) -> tuple[tuple[int, ...], str] | None`: find longest matching prefix in **O(m)** time without slicing tuples; validate input elements.
   - `entries(self) -> tuple[tuple[tuple[int, ...], str], ...]`: return an immutable sorted snapshot tuple using iterative traversal (must handle prefix depths > 1,000 without hitting recursion limits).
   - `__len__(self) -> int`: O(1) count of registered prefixes.
