# Day 6 — PyObject vs. C Arrays & Production stdlib (collections, heapq, bisect)

## 1. CPython & Memory Mental Model

In CPython 3.12, a Python `list` is **not** a contiguous array of numbers—it is a dynamically resized array of `PyObject*` pointers (8 bytes each on 64-bit platforms). Every element lives on the heap as a separately allocated `PyObject` with header metadata (`ob_refcnt`, `ob_type`), plus payload bytes.

For a 64-bit `float` (`PyFloatObject`), `sys.getsizeof(1.5)` is **24 bytes**. For an `int` (`PyLongObject`), `sys.getsizeof(42)` is **28 bytes** in CPython 3.12 (due to the compact `_PyLongValue` layout). So a `list` of 1,000,000 distinct floats consumes:

- Pointer buffer: `1,000,000 * 8 bytes` = **8 MB** (plus ~12.5% overallocation headroom)
- Boxed `PyFloatObject`s: `1,000,000 * 24 bytes` = **24 MB** (plus malloc allocator alignment/fragmentation)
- **Total**: **~32+ MB** scattered across the heap, causing pointer chasing, L1/L2/L3 cache misses, and refcount cache-line write traffic whenever elements are passed or popped.

Compare that with a contiguous C buffer such as `array.array('d')` (or NumPy `ndarray` / PyTorch `Tensor` storage):

```text
list[float] (PyObject* indirection + heap fragmentation):
+------+------+------+------+
| ptr0 | ptr1 | ptr2 | ptr3 |   (8 bytes each, contiguous)
+--+---+--+---+--+---+--+---+
   |      |      |      |
   v      |      v      |
[24B PyFloat]    |   [24B PyFloat]   (scattered heap allocations)
          v      v
     [24B PyFloat] [24B PyFloat]

array.array('d') (contiguous C double buffer, zero per-element headers):
+--------+--------+--------+--------+
|  1.25  |  2.50  |  3.75  |  5.00  |   (8 bytes each, tightly packed)
+--------+--------+--------+--------+
    ^----------- memoryview ----------^
    (zero-copy view via Python buffer protocol)

collections.deque (doubly linked list of fixed-size C blocks):
[prev| 64 ptrs |next] <--> [prev| 64 ptrs |next] <--> [prev| 64 ptrs |next]
   O(1) popleft/appendleft                              O(1) append/pop
```

### Core stdlib Data Structure Internals

- **`array.array` & `memoryview`**: Stores tightly packed C scalars (`'d'` = 8-byte double, `'f'` = 4-byte float, `'Q'` = 8-byte unsigned int). It implements the CPython **buffer protocol**, so `memoryview(arr)[start:stop]` returns a **zero-copy** slice that shares the backing memory. While any `memoryview` is exported (`ob_exports > 0`), resizing the underlying `array` raises `BufferError` to prevent dangling pointers.
- **`collections.deque`**: Implemented in C as a doubly linked list of blocks (64 pointers per block in CPython). Both ends support $O(1)$ append/pop without shifting memory, while avoiding the per-node allocation overhead of a classic linked list. Random indexing `dq[i]` is $O(N)$ (walks blocks from the closer end).
- **`heapq`**: Implements an **in-place binary min-heap** directly inside a standard Python `list`. Parent/child indices are pure arithmetic (`parent = (i - 1) // 2`, `left = 2 * i + 1`, `right = 2 * i + 2`), so zero wrapper nodes are allocated. `heapq.heappushpop(h, item)` executes in a single sift instead of two separate push + pop passes (and runs in $O(1)$ when `item <= h[0]`).
- **`bisect`**: Binary search (`bisect_left`, `bisect_right`) in C over any indexable sequence. `insort_left` / `insort_right` locate the position in $O(\log N)$, **but still shift pointers in $O(N)$** via `memmove`.
- **`collections` workhorses**:
  - `Counter`: specialized `dict` subclass whose `__missing__` returns `0` **without inserting the key**.
  - `defaultdict`: calls `default_factory()` and **inserts the key** on read miss—dangerous on untrusted keys.
  - `ChainMap`: holds a list of dict references for layered lookups without copying.
  - `OrderedDict`: doubly linked hash table offering `move_to_end()` and order-sensitive equality (`OrderedDict([('a',1),('b',2)]) != OrderedDict([('b',2),('a',1)])`), unlike built-in `dict`.

---

## 2. Naive vs. Production-Grade Code

### A. Sliding Window Queue: `list.pop(0)` vs. `collections.deque`

```python
# Naive: O(N) memmove on every pop(0) -> O(N^2) over N events
events: list[float] = []
for ts in timestamps:
    events.append(ts)
    while events and events[0] <= ts - 60.0:
        events.pop(0)

# Production: O(1) amortized popleft()
from collections import deque
events_dq: deque[float] = deque()
for ts in timestamps:
    events_dq.append(ts)
    while events_dq and events_dq[0] <= ts - 60.0:
        events_dq.popleft()
```

### B. Top-K Selection: Full Sort vs. Bounded `heapq` with Tie-Breaker

```python
# Naive: O(N log N) time, O(N) memory, materializes everything
top_k = sorted(scored_docs, key=lambda x: x[0], reverse=True)[:k]

# Naive heap trap: crashes with TypeError when two scores tie and payloads are dicts
import heapq
heap: list[tuple[float, dict[str, str]]] = []
heapq.heappush(heap, (0.9, {"id": "a"}))
heapq.heappush(heap, (0.9, {"id": "b"}))  # TypeError: '<' not supported for dict

# Production: O(N log K) time, O(K) memory, unique sequence tie-breaker
heap_safe: list[tuple[float, int, dict[str, str]]] = []
for seq, (score, doc) in enumerate(scored_docs):
    entry = (score, -seq, doc)  # -seq keeps earlier-inserted items on tie
    if len(heap_safe) < k:
        heapq.heappush(heap_safe, entry)
    else:
        heapq.heappushpop(heap_safe, entry)
```

### C. Numeric Buffers: `list[float]` vs. `array('d')` + `memoryview`

```python
# Naive: ~32+ bytes per float + slice copies
samples = [float(i) for i in range(100_000)]
window = samples[10_000:20_000]  # copies 10,000 pointers

# Production: 8 bytes per float, contiguous C layout, zero-copy view
from array import array
buf = array("d", (float(i) for i in range(100_000)))
view = memoryview(buf)[10_000:20_000]  # zero bytes copied
# Release view before resizing buf to avoid BufferError
view.release()
```

### D. Range / Bucket Lookup: Linear Scan vs. `bisect_right`

```python
# Naive: O(B) per latency sample
def bucket_naive(value: float, bounds: list[float]) -> int:
    for idx, b in enumerate(bounds):
        if value < b:
            return idx
    return len(bounds)

# Production: O(log B) in C over contiguous C doubles
import bisect
bounds_arr = array("d", bounds)
idx = bisect.bisect_right(bounds_arr, value)
```

---

## 3. Time, Space & GIL Impact

| Operation | `list` | `array('d')` | `deque` | `heapq` (on `list`) | `bisect` (sorted) |
| --- | --- | --- | --- | --- | --- |
| Append right | $O(1)$ amort. | $O(1)$ amort. | $O(1)$ | $O(\log K)$ push | $O(N)$ `insort` |
| Pop left | **$O(N)$** | **$O(N)$** | **$O(1)$** | N/A | N/A |
| Pop min | $O(N)$ scan | $O(N)$ scan | $O(N)$ scan | **$O(\log K)$** | $O(N)$ shift at 0 |
| Index `[i]` | $O(1)$ | $O(1)$ | **$O(N)$** | $O(1)$ peek `[0]` | $O(1)$ |
| Search | $O(N)$ | $O(N)$ | $O(N)$ | $O(N)$ | **$O(\log N)$** |
| Slice `[a:b]` | $O(b-a)$ copy | $O(b-a)$ copy | unsupported | $O(b-a)$ copy | via `memoryview`: **$O(1)$** |
| 10M floats RAM | ~320+ MB | **80 MB** | ~320+ MB | ~320+ MB | 80 MB (if `array`) |

### GIL & Bytecode Overhead

- **Tight C loops**: `deque.extend`, `array.frombytes`, `Counter.update`, and `bisect_right` on native `float`/`int`/`array('d')` execute primarily inside C without Python bytecode dispatch per step.
- **`bisect(..., key=fn)` caveat**: Python 3.10+ added a `key` parameter, but unlike `sorted(key=fn)`, `bisect` invokes `fn` **on every probe comparison**, re-entering Python bytecode and acquiring/releasing frame overhead up to $\lceil \log_2 N \rceil$ times per search. Precompute a parallel sorted key array (ideally `array('d')` or `array('Q')`) on hot paths.
- **GIL behavior**: None of these stdlib containers release the GIL during mutation (unlike large NumPy/PyTorch BLAS/CUDA kernels or `zlib`/`hashlib` on large byte buffers). Keeping CPU work inside C loops minimizes time spent holding the GIL per request, reducing tail-latency jitter across async/worker threads.

---

## 4. Production Backend & AI/ML Use Cases

### Backend Engineering (70%)

- **Sliding-Window Rate Limiters & Latency Telemetry (FastAPI middleware / metrics sidecar)**: A `collections.deque` tracks `(timestamp, value)` pairs with a running sum for $O(1)$ amortized p95/mean monitoring and burst enforcement without stalling the event loop.
- **Consistent Hashing Ring (distributed cache / Redis shard router)**: Virtual nodes hashed with deterministic 64-bit `blake2b` live in a sorted `array('Q')` alongside a parallel `list[str]`. `bisect_right` locates the target shard in $O(\log(N \cdot R))$ with wrap-around `% len(ring)`.
- **Priority Retry & Delayed Job Queues (Celery/ARQ-style schedulers)**: Min-heap keyed by `(execute_at, seq, task_id)` using lazy deletion (tombstone version map) to cancel or reschedule retries in $O(\log N)$ without scanning the heap.
- **Layered Feature Flags & Config (`ChainMap`)**: Request override -> tenant config -> env vars -> service defaults resolved with zero dict copying.
- **Bounded Endpoint Counting (`Counter`) & LRU Caches (`OrderedDict`)**: Safe read-only counters against untrusted keys (user IDs, IPs) without `defaultdict` memory leaks.

### AI & ML Systems (30%)

- **RAG Top-K Reranking & Beam Search Frontier**: Stream millions of cosine/reranker scores through a bounded min-heap of size `K` with a monotonic tie-breaker, avoiding sorting the full corpus and eliminating comparison crashes on `Document`/metadata dicts.
- **Zero-Copy Tensor / IPC Staging (`array` + `memoryview`)**: Serialize token IDs (`array('I')`) or float32 embeddings (`array('f')`) into contiguous C buffers and expose `memoryview` directly to `np.frombuffer`, `torch.frombuffer`, or ONNX Runtime inputs without copying Python lists element-by-element.
- **Histogram Bucketing & Learning-Rate Schedules (`bisect_right`)**: Classify inference latencies into SLA histograms or evaluate piecewise cosine/warmup LR intervals in $O(\log B)$.
- **Free-Block Pools (vLLM-inspired KV-cache allocators)**: `collections.deque` maintains free physical KV block indices for $O(1)$ page allocation and reclamation.

---

## 5. FAANG Interview Traps

1. **Silent $O(N^2)$ with `list.pop(0)`**: Using a `list` as a FIFO queue in BFS or sliding-window problems passes small unit tests and times out at scale. Always reach for `collections.deque`.
2. **`heapq` tuple tie-breaker crash**: Pushing `(score, payload)` raises `TypeError` the moment two scores tie and `payload` is a `dict` or custom object lacking `__lt__`. Always insert a strictly unique integer `seq` between `score` and `payload`.
3. **`insort` is still $O(N)$**: Candidates often say "use `bisect.insort` for $O(\log N)$ online insertion." Finding the slot is $O(\log N)$, but shifting the underlying list is $O(N)$.
4. **`bisect_left` vs. `bisect_right` off-by-one**: Using the wrong side breaks exact boundary inclusion (e.g., SLA buckets `[0, 10)` vs. `(0, 10]`, tax brackets, and forgetting `% len(ring)` wrap-around on consistent hash rings).
5. **`defaultdict` memory leak on untrusted keys**: `counts[user_id]` on `defaultdict(int)` *inserts* a new entry on every lookup miss (DoS vector). `Counter[user_id]` returns `0` without mutation. Also note `c1 - c2` drops zero/negative counts, whereas `c1.subtract(c2)` retains them.
6. **In-place mutation breaks heap invariant**: Mutating an object's priority after pushing it into `heapq` silently corrupts subsequent pops. Use immutable entries + lazy deletion (version checks) instead.
7. **`array` slicing copies; `memoryview` locks resizing**: `arr[a:b]` allocates a brand-new `array`. `memoryview(arr)[a:b]` is zero-copy, **but** calling `arr.append()` before `view.release()` raises `BufferError`.
8. **`[0.0] * N` benchmarking mirage**: Measuring memory of `[0.0] * 1_000_000` only measures ONE `PyFloatObject` referenced a million times! Real workloads create distinct objects.
9. **NaN poisons `heapq` and `bisect`**: In IEEE-754 floating point, every comparison with `NaN` (`<`, `>`, `<=`, `>=`) returns `False`, silently breaking heap order and binary search invariants. Validate `math.isfinite()` at ingestion boundaries.

---

## 6. Checkpoint Challenge

Implement the five production components in `checkpoint.py` (strictly Python 3.12+ stdlib only, matching every public signature and type annotation in `solution.py`):

1. **`FloatBuffer`**: Contiguous `array('d')` buffer for finite telemetry floats.
   - `append(value)` and `extend(values)`: reject non-finite values (`NaN`, `inf`, `-inf`) with `ValueError`.
   - `slice_view(start=0, stop=None) -> memoryview`: return a zero-copy `memoryview` slice (caller must release it before resizing).
   - `to_list() -> list[float]`: return an independent list snapshot.
   - `__len__`, `__getitem__`, and `memory_bytes` property (`len(self) * itemsize`).

2. **`SlidingWindowStats`**: Time-based sliding window backed by `collections.deque[tuple[float, float]]`.
   - Window semantics are half-open `(now - window_seconds, now]`.
   - Reject `window_seconds <= 0` or non-finite inputs with `ValueError`.
   - Enforce monotonic clock: reject `timestamp < last_timestamp` in `record()` and `now < last_timestamp` in `count_at()` / `mean_at()` with `ValueError`.
   - Maintain running sum and count in $O(1)$ amortized time; reset running sum to `0.0` when emptied to eliminate floating-point drift.
   - `mean_at(now)` returns `None` when no events remain in the window.

3. **`BoundedTopK[T]`**: Deterministic Top-K selector backed by `heapq` (PEP 695 generic class).
   - Reject `k <= 0` with `ValueError`, and non-finite `score` with `ValueError`.
   - Use a monotonic sequence tie-breaker so `item` is **never** compared.
   - Tie-break rule: on equal scores, the **earlier-inserted** item wins (stays in Top-K and appears earlier in `top_items()`).
   - `push(score, item)` runs in $O(\log K)$; `top_items()` returns a fresh list sorted descending by score without mutating internal heap state.
   - Expose `__len__` and `capacity` property.

4. **`ConsistentHashRing`**: Virtual-node consistent hash ring backed by sorted `array('Q')` and parallel `list[str]`.
   - Reject `replicas <= 0` or empty node names with `ValueError`.
   - Hash strings deterministically with 64-bit `hashlib.blake2b(digest_size=8)` (never Python's salted `hash()`).
   - `add_node(node)` is idempotent; `remove_node(node)` raises `KeyError` if absent.
   - `get_node(key)` uses `bisect_right` with wrap-around `% len(hashes)` and raises `ValueError` on an empty ring.
   - Expose `node_count` and `ring_size` properties.

5. **`assign_latency_buckets(latencies_ms, boundaries_ms) -> Counter[int]`**:
   - Validate `boundaries_ms` contains finite, strictly increasing values (else `ValueError`).
   - Validate `latencies_ms` contains finite values `>= 0.0` (else `ValueError`).
   - Classify each latency into half-open buckets `[0, b0), [b0, b1), ..., [b_{n-1}, +inf)` using `bisect_right` on an `array('d')` of boundaries.
   - Return a `Counter[int]` without mutating caller inputs.
