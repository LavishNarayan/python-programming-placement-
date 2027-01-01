# Day 6 (Topic 03) — Specialized Standard Library Containers (`collections`, `heapq` & `bisect`)

## 1. CPython & Memory Mental Model

Choosing the right standard-library container in Python is rarely about syntax convenience—it is about **pointer layout in C memory**, **cache-line locality**, and eliminating hidden $O(N)$ `memmove` shifts on hot paths.

---

### `collections.deque`: Doubly-Linked 64-Element Pointer Blocks & `maxlen` Ring Buffers

A standard Python `list` (`PyListObject`) stores a single contiguous `PyObject **` buffer (`ob_item`). Appending or popping at the tail is amortized $O(1)$, whereas `list.insert(0, x)` and `list.pop(0)` must shift every remaining 8-byte pointer via `memmove` in **$O(N)$** time.

In CPython (`Modules/_collectionsmodule.c`), `collections.deque` (`dequeobject`) eliminates head-shift overhead without paying the 24-byte-per-element allocation tax of a classic 1-item-per-node linked list. Instead, it uses a **doubly-linked list of fixed-size C pointer blocks**:

- **`BLOCKLEN = 64`**: Each `BLOCK` struct holds `PyObject *data[64]` plus `leftlink` and `rightlink` pointers (`64 * 8 + 2 * 8 = 528 bytes` on 64-bit platforms).
- **Centered initialization (`CENTER = 31`)**: The first allocated block sets `leftindex = 32` and `rightindex = 31`, allowing initial `append()` and `appendleft()` operations to grow outward symmetrically from the middle before allocating a second block.
- **Block free-list (`MAXFREEBLOCKS = 16`)**: Popping the last element out of an outer block does not immediately return memory to the OS allocator; CPython caches up to 16 empty `BLOCK` structs in a process-level free-list so producer/consumer bursts avoid `malloc`/`free` churn.

```text
dequeobject:
  leftblock  --------------------+     rightblock -------------------+
  leftindex  = 62                |     rightindex = 1                |
  maxlen     = -1 (unbounded)    v                                   v
            +-----------------------+     +-----------------------+     +-----------------------+
   NULL <-- | BLOCK 0 (64 ptrs)     | <-> | BLOCK 1 (64 ptrs)     | <-> | BLOCK 2 (64 ptrs)     | --> NULL
            | [..empty.. | x0 | x1] |     | [x2 | x3 | ... | x65] |     | [x66 | x67 | ..empty] |
            +-----------------------+     +-----------------------+     +-----------------------+
                           ^                                                     ^
                       leftindex=62                                         rightindex=1
```

- **Strict worst-case $O(1)$ ends**: `append`, `appendleft`, `pop`, `popleft`, `d[0]`, and `d[-1]` dereference `leftblock->data[leftindex]` or `rightblock->data[rightindex]` directly—no geometric resize spikes!
- **$O(N)$ random middle access**: `d[i]`, `d.insert(i, x)`, and `del d[i]` must walk `leftlink`/`rightlink` pointers from the nearer end at 64 elements per hop (up to $\approx N / 128$ pointer dereferences, plus cross-block element rotation for middle insert/delete).
- **Bounded ring buffer (`deque(maxlen=K)`)**: When `len(d) == maxlen`, `d.append(x)` automatically drops the oldest element from the left (and `d.appendleft(x)` drops from the right) in **$O(1)$ C code**, immediately reusing the freed slot/block without raising exceptions or resizing.

---

### `heapq`: Implicit Binary Min-Heap & $O(N)$ Bottom-Up `heapify`

Python's `heapq` module (`Lib/heapq.py` accelerated in C by `Modules/_heapqmodule.c`) does **not** define a separate heap class or tree nodes. Instead, it maintains an **implicit 0-indexed binary min-heap directly inside a standard `list`**:

- **Minimum element (root)**: `heap[0]` ($O(1)$ peek)
- **Parent of index `i` (`i > 0`)**: `(i - 1) >> 1`
- **Left / Right children of index `i`**: `2 * i + 1` and `2 * i + 2`
- **Heap invariant**: `heap[i] <= heap[2*i + 1]` and `heap[i] <= heap[2*i + 2]` for every valid child. Note that a heapified `list` is **not** sorted—siblings have no required relative order.

```text
Implicit min-heap array: [10, 25, 15, 40, 30, 20]

             10 (idx 0)
           /            \
      25 (idx 1)      15 (idx 2)
       /      \        /
  40 (idx 3) 30 (4)  20 (idx 5)
```

#### Why `heapq.heapify(x)` Runs in $O(N)$ Time (Not $O(N \log N)$)

Pushing $N$ items one-by-one with `heappush` sifts elements upward from the leaves, costing $\sum_{k=1}^{N} O(\log k) = O(N \log N)$. By contrast, `heapq.heapify(x)` runs **Floyd's bottom-up heap construction** (`for i in reversed(range(len(x) // 2)): _siftup(x, i)`):

1. All leaf nodes (`i >= N // 2`—half of the array!) already satisfy the heap property trivially with **$0$ swaps**.
2. A subtree rooted at height $h$ above the leaves contains at most $\lceil N / 2^{h+1} \rceil$ nodes and sifts down at most $h$ levels.

$$\text{Total Comparisons} \;\le\; \sum_{h=0}^{\lfloor \log_2 N \rfloor} \left\lceil \frac{N}{2^{h+1}} \right\rceil \cdot 2h \;=\; O\!\left(N \sum_{h=1}^{\infty} \frac{h}{2^h}\right) \;=\; O(N) \quad \left(\text{since } \sum_{h=1}^{\infty} \frac{h}{2^h} = 2\right)$$

#### Fused & Streaming `heapq` Primitives

- **`heappushpop(heap, item)`**: Fast path checks `if heap and heap[0] < item` in C; if `item <= heap[0]`, returns `item` immediately in **$O(1)$** without touching the array! Otherwise replaces `heap[0]` and sifts once (half the work of `heappush` + `heappop`). Ideal for maintaining a fixed Top-$K$ min-heap.
- **`heapreplace(heap, item)`**: Unconditionally pops and returns `heap[0]`, replacing it with `item` in a single sift (even when `item < heap[0]`).
- **`nlargest(k, iterable, key=...)` / `nsmallest(k, iterable, key=...)`**: Uses `max`/`min` for $k = 1$, maintains a size-$k$ heap via `heapreplace` in **$O(N \log k)$** time and **$O(k)$** auxiliary memory when $k \ll N$, and falls back to `sorted()` when $k \ge N$.
- **`heapq.merge(*iterables, key=..., reverse=False)`**: Returns a **lazy generator** performing a $K$-way merge across pre-sorted iterables using only **$O(K)$** heap entries in RAM and **$O(N \log K)$** total comparisons.
- **Max-heap idiom**: Python's public `heapq` API exposes only min-heap functions. Negate numeric priorities (`(-score, tie_id, item)`) or wrap non-numeric priorities in a `@dataclass(order=True)` class with reversed `__lt__`.

---

### `bisect`: $O(\log N)$ Binary Search vs. $O(N)$ `insort` Shift

`Modules/_bisectmodule.c` provides C-accelerated binary search over any sorted random-access sequence (`list`, `tuple`):

- **`bisect_left(a, x)`**: Returns the **leftmost** index `idx` where `x` can be inserted to keep `a` sorted (`all(v < x for v in a[:idx])` and `all(v >= x for v in a[idx:])`).
- **`bisect_right(a, x)`** (aliased as `bisect.bisect`): Returns the **rightmost** index `idx` after any existing entries equal to `x` (`all(v <= x for v in a[:idx])` and `all(v > x for v in a[idx:])`), preserving FIFO stability among equal keys.

#### Critical Asymmetry: $O(\log N)$ Lookup vs. $O(N)$ `insort`

`bisect.insort_left(a, x)` and `bisect.insort_right(a, x)` (`bisect.insort`) execute two distinct phases:

1. **Search phase**: $O(\log N)$ comparisons in C to locate `idx`.
2. **Mutation phase**: Calls `a.insert(idx, x)`, executing a C `memmove` that shifts $N - \text{idx}$ 8-byte pointers right by one slot -> **$O(N)$ average and worst-case time**!

Consequently, building or maintaining a sorted `list` of $N$ streaming items with repeated `bisect.insort` degrades to **$O(N^2)$** pointer copies, whereas appending + calling `list.sort()` (CPython's adaptive **Powersort / Timsort**) runs in **$O(N \log N)$**. Reserve `insort` for **read-dominated, rarely mutated tables** (e.g., adding/removing physical shards in a Consistent Hash Ring that serves millions of `bisect_left` lookups per second).

> **Python 3.10+ `key=` Caveat**: In `bisect_left(records, target_ts, key=attrgetter("ts"))`, the second argument `target_ts` must be the **already-extracted key value** (`float`/`int`), *not* a `Record` object—and `key(elem)` is re-evaluated on every probe ($O(\log N)$ calls). For extreme throughput, maintain a parallel sorted `list[int]` of precomputed keys.

---

### `Counter`, `defaultdict` & `OrderedDict` Internals

| Type | CPython Backing (`3.12`) | Missing-Key Behavior (`d[k]`) | Specialized Advantage |
| :--- | :--- | :--- | :--- |
| `Counter` | Python `dict` subclass + C `_collections._count_elements` | `__missing__` returns `0` **without inserting `k`** | Fast C counting loop; `most_common(k)` uses `heapq.nlargest` ($O(U \log k)$); multiset algebra (`+`, `-`, `&`, `\|`) |
| `defaultdict` | C `PyDictObject` subclass (`defdict_object`) with `default_factory` slot | `__missing__` calls `default_factory()`, **inserts `d[k] = val`**, and returns `val` | Zero wasted factory allocations on existing-key hits (unlike `d.setdefault(k, [])`) |
| `OrderedDict` | C `PyODictObject` (`dict` + doubly-linked `_ODictNode` ring, ~2x RAM) | Raises `KeyError` (unless `__missing__` subclassed) | $O(1)$ `move_to_end(k, last=...)`, bidirectional `popitem(last=False/True)`, and order-sensitive `__eq__` |

Key internal distinctions:

1. **`Counter.most_common(k)` dispatch**:
   - `c.most_common()` (`k is None`) calls `sorted(c.items(), key=itemgetter(1), reverse=True)` in **$O(U \log U)$** ($U$ = unique keys).
   - `c.most_common(k)` delegates directly to **`heapq.nlargest(k, c.items(), key=itemgetter(1))`**, running in **$O(U \log k)$** time and **$O(k)$** auxiliary space!
2. **`defaultdict` bypass paths**: Only `d[k]` (`__getitem__`) triggers `__missing__`. Read-only probes `d.get(k)`, `k in d`, and `d.pop(k, None)` **never** invoke `default_factory` and never mutate the table.
3. **Why `OrderedDict` still matters in Python 3.12**: Built-in `dict` preserves insertion order via dense `dk_entries`, but `dict.popitem()` is strictly **LIFO**, moving a key to the end requires `del d[k]; d[k] = v` (which leaves `DKIX_DUMMY` tombstones in `dk_indices`!), and `{"a": 1, "b": 2} == {"b": 2, "a": 1}` ignores order. `OrderedDict` splices doubly-linked list pointers in true $O(1)$ without creating hash-table tombstones—making it the canonical building block for bounded in-memory **LRU/TTL caches**.

---

## 2. Naive vs. Production-Grade Code

### Pattern A: FIFO Queue & Sliding Window (`list.pop(0)` vs. `deque`)

```python
from collections import deque

# Naive: list.pop(0) shifts N-1 pointers via memmove -> O(N) per pop, O(N^2) overall
queue_naive: list[str] = ["job-1", "job-2", "job-3"]
first = queue_naive.pop(0)

# Production: deque pops/evicts from either end in strict worst-case O(1)
queue_prod: deque[str] = deque(["job-1", "job-2", "job-3"])
first = queue_prod.popleft()

# Bounded O(1) ring buffer (auto-evicts oldest item on append when full):
recent_errors: deque[str] = deque(maxlen=1_000)
```

### Pattern B: Streaming Top-$K$ Selection (`sorted()[:k]` vs. `heapq`)

```python
import heapq
from collections.abc import Iterable

# Naive: materializes ALL N items in RAM and sorts entire array -> O(N log N) time, O(N) space
def top_k_naive(scores: Iterable[float], k: int) -> list[float]:
    return sorted(scores, reverse=True)[:k]

# Production: O(k) space min-heap using fused heappushpop -> O(N log k) time
def top_k_streaming(scores: Iterable[float], k: int) -> list[float]:
    if k <= 0:
        return []
    it = iter(scores)
    heap: list[float] = [x for _, x in zip(range(k), it)]
    heapq.heapify(heap)  # O(k) bottom-up Floyd construction
    for score in it:
        if score > heap[0]:
            heapq.heappushpop(heap, score)
    return sorted(heap, reverse=True)
```

### Pattern C: Tie-Safe Priority Queue (`itertools.count` Tie-Breaker)

```python
import heapq
import itertools
from typing import Any

# Naive: crashes with TypeError whenever two dicts share the same priority!
bad_heap: list[tuple[int, dict[str, Any]]] = []
heapq.heappush(bad_heap, (1, {"job": "email"}))
# heapq.heappush(bad_heap, (1, {"job": "webhook"}))  # TypeError: '<' not supported for dict!

# Production: monotonic counter breaks priority ties in strict FIFO order without comparing payloads
_seq = itertools.count()
safe_heap: list[tuple[int, int, dict[str, Any]]] = []
heapq.heappush(safe_heap, (1, next(_seq), {"job": "email"}))
heapq.heappush(safe_heap, (1, next(_seq), {"job": "webhook"}))
```

---

## 3. Time, Space & GIL Impact

### Big-O Comparison Table

| Container | Append Right | Insert / Push Left | Pop Right | Pop Left / Min | Random Access `[i]` | Membership / Lookup | Middle Insert / Delete | Memory Layout (64-bit CPython 3.12) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `list` | $O(1)$ amort. | $O(N)$ | $O(1)$ | $O(N)$ | $O(1)$ | $O(N)$ scan | $O(N)$ `memmove` | Contiguous `PyObject*` array (~8 B/slot + ~12.5% headroom) |
| `collections.deque` | $O(1)$ worst | $O(1)$ worst | $O(1)$ worst | $O(1)$ worst | $O(N)$ ($\approx N/128$ hops) | $O(N)$ scan | $O(N)$ block rotate | Doubly-linked 64-ptr C blocks (`528 B` per block) |
| `heapq` (on `list`) | $O(\log N)$ (`heappush`) | — | — | $O(\log N)$ (`heappop`), $O(1)$ peek `[0]` | $O(1)$ array index | $O(N)$ scan | $O(N)$ find + $O(\log N)$ sift (use lazy delete!) | Identical to backing `list` (zero extra tree pointers) |
| `bisect` (sorted `list`) | — | — | $O(1)$ (max) | $O(N)$ (min pop) | $O(1)$ rank select | $O(\log N)$ (`bisect_left`) | **$O(N)$** (`insort` / `pop(i)`) | Identical to backing `list` |
| `dict` / `defaultdict` / `Counter` | $O(1)$ amort. | — | $O(1)$ LIFO `popitem()` | — | — | $O(1)$ avg / $O(N)$ worst | $O(1)$ avg / $O(N)$ worst | Compact `dk_indices` + dense `dk_entries` (16–24 B/entry) |
| `OrderedDict` | $O(1)$ amort. | $O(1)$ (`move_to_end(..., False)`) | $O(1)$ (`popitem(True)`) | $O(1)$ (`popitem(False)`) | — | $O(1)$ avg / $O(N)$ worst | $O(1)$ avg (`del`, `move_to_end`) | Compact `dict` + doubly-linked C node ring (~2x `dict` RAM) |

### GIL & Concurrency Nuances

- **`deque` vs. `queue.Queue`**: Single C-level `deque.append()` and `deque.popleft()` calls execute atomically under the GIL, making `deque` safe for simple non-blocking single-operation enqueue/dequeue across threads (though `len(d) > 0` followed by `d.popleft()` is still a TOCTOU race—always wrap `d.popleft()` in `try ... except IndexError`). Use `queue.Queue` or `asyncio.Queue` when threads/coroutines need condition-variable blocking, timeouts, or `task_done()` backpressure.
- **`heapq` is NOT thread-safe**: `heappush` and `heappop` perform multi-step Python/C comparisons (`__lt__`), during which the GIL can be released at bytecode eval-breaker checkpoints! Concurrent threads mutating a shared `heapq` list without a `threading.Lock` will corrupt the heap invariant or lose elements (use `queue.PriorityQueue` for multi-threaded locking).
- **Event-loop blocking (`asyncio`)**: An accidental $O(N^2)$ `bisect.insort` loop or $O(U \log U)$ full sort over millions of items never `await`s, stalling every concurrent FastAPI request on that event loop worker.

---

## 4. Production Backend & AI/ML Use Cases

### Production Backend Engineering (70%)

1. **Sliding-Window Log Rate Limiter (`deque`)**:
   - Store a per-tenant `deque[float]` of monotonic request timestamps (`time.monotonic()`).
   - On each request, evict expired timestamps from the head via `while q and q[0] <= now - window_s: q.popleft()` (amortized $O(1)$ per request because each timestamp is pushed once and popped once). If `len(q) < limit`, append `now` and allow; otherwise reject with HTTP `429 Too Many Requests`. (Production hardening: purge keys whose `deque` empties so one-off client IPs do not accumulate indefinitely.)
2. **Consistent Hashing Ring (`hashlib.sha256` + `bisect` + Virtual Nodes)**:
   - Naive shard routing `hash(key) % N` remaps $\approx \frac{N-1}{N}$ of all keys whenever a cache shard crashes or autoscales, causing a catastrophic **cache stampede** against PostgreSQL.
   - Consistent hashing places $V$ **virtual nodes** per physical server (e.g., `SHA-256(f"{node}:{i}")` for $i \in [0, V)$) onto a sorted `list[int]` representing the $[0, 2^{256})$ ring.
   - Routing `get_node(key)` hashes `key` with SHA-256 (deterministic across Python processes, unlike `PYTHONHASHSEED`-randomized `hash()`!), probes the sorted ring in **$O(\log(N \cdot V))$** via `bisect_left`, and wraps past the end of the ring with `idx % len(ring)`. Adding or removing a shard moves only **$\approx 1 / N$** of keys while virtual nodes smooth load variance across shards.
3. **Streaming K-Way Log & Time-Series Merge (`heapq.merge`)**:
   - Aggregating time-ordered audit logs across 32 Kafka partitions, S3 JSONL shard files, or paginated database cursors via `heapq.merge(*shard_streams, key=attrgetter("timestamp"))` streams merged records lazily in **$O(32)$ memory**, regardless of whether total volume is 10 MB or 500 GB.

### AI & ML Systems (30%)

1. **LLM Beam Search & Top-$K$ Hypothesis Pruning (`heapq`)**:
   - During beam-search decoding with beam width $B$ and vocabulary size $V = 128{,}256$, expanding $B$ beams produces $B \times V$ candidate continuations per token step. Maintaining the top-$B$ hypotheses `(neg_cum_logprob, step_tie_id, token_ids)` with `heapq.nlargest` or a size-$B$ min-heap (`heappushpop`) runs in $O(BV \log B)$ instead of sorting hundreds of thousands of logits in Python.
2. **Reinforcement Learning Experience Replay Buffer (`deque(maxlen=capacity)`)**:
   - Off-policy RL agents (DQN, SAC) store recent `(state, action, reward, next_state, done)` transitions in `deque(maxlen=100_000)` for zero-boilerplate $O(1)$ FIFO eviction during prototyping.
   - *Staff systems trade-off*: Because `random.sample(replay_deque, batch_size=256)` performs 256 random index lookups—each costing $O(N)$ block-pointer hops on a large `deque`—high-throughput GPU trainers upgrade large replay buffers to preallocated circular NumPy / PyTorch tensor arrays for $O(1)$ vectorized gather.
3. **Tokenizer / BPE Corpus Frequency Counting (`Counter` + `most_common(k)`)**:
   - Subword vocabulary builders and dataset profiler pipelines aggregate token/n-gram frequencies via `Counter.update(token_stream)` (executing in C via `_count_elements`) and extract top-$K$ vocabulary entries via `vocab.most_common(K)` in $O(U \log K)$ without sorting the long tail of singleton typos/UUIDs.

---

## 5. FAANG Interview Traps

### Trap 1: `heapq` Tuple Comparison `TypeError` on Priority Ties

Tuples compare lexicographically left-to-right. In `(priority, task_dict)`, as long as every `priority` is distinct, element `[1]` is never compared—hiding a latent production bug that explodes the instant two items tie:

```python
import heapq
import itertools

# ❌ BUG: Passes unit tests with unique priorities, crashes in prod on first tie!
h: list[tuple[int, dict[str, str]]] = []
heapq.heappush(h, (10, {"id": "a"}))
# heapq.heappush(h, (10, {"id": "b"}))  # TypeError: '<' not supported between 'dict' and 'dict'

# ✅ FIX: Monotonic tie-breaker guarantees O(log N) comparison + strict FIFO tie order
counter = itertools.count()
safe_h: list[tuple[int, int, dict[str, str]]] = []
heapq.heappush(safe_h, (10, next(counter), {"id": "a"}))
heapq.heappush(safe_h, (10, next(counter), {"id": "b"}))
```

### Trap 2: `defaultdict` Read-Mutation Memory Leak (& Iteration Crash)

Reading a missing key via `d[key]` on a `defaultdict` **writes a new entry into the dictionary**:

```python
from collections import defaultdict

failed_logins: defaultdict[str, int] = defaultdict(int)

# ❌ BUG 1 (Memory DoS): Read-only check allocates a permanent entry for every random scanner IP!
def is_blocked_leaky(ip: str) -> bool:
    return failed_logins[ip] >= 5  # Inserts `failed_logins[ip] = 0` on miss!

# ❌ BUG 2: Probing an absent key inside iteration raises RuntimeError!
# for ip in failed_logins:
#     _ = failed_logins[f"{ip}:shadow"]  # RuntimeError: dictionary changed size during iteration

# ✅ FIX: Use `.get(key, default)` (or `Counter`, whose `__missing__` does NOT insert!)
def is_blocked_safe(ip: str) -> bool:
    return failed_logins.get(ip, 0) >= 5
```

### Trap 3: Dijkstra / Priority Queue Lazy Deletion vs. $O(N)$ `remove()`

`heapq` does **not** support $O(\log N)$ `decrease_key` or arbitrary removal. Calling `heap.remove((old_d, u)); heapq.heapify(heap)` costs **$O(N)$ per edge relaxation**, degrading Dijkstra from $O((V + E) \log V)$ to $O(E \cdot V)$!

```python
import heapq

# ✅ Production Dijkstra Lazy Deletion Pattern:
# Push improved distances directly; discard stale heap entries in O(1) when popped.
def shortest_paths(adj: dict[str, list[tuple[str, float]]], src: str) -> dict[str, float]:
    best: dict[str, float] = {src: 0.0}
    pq: list[tuple[float, str]] = [(0.0, src)]

    while pq:
        dist_u, u = heapq.heappop(pq)
        if dist_u > best.get(u, float("inf")):
            continue  # Stale entry superseded by an earlier relaxation -> skip!
        for v, weight in adj.get(u, ()):
            cand = dist_u + weight
            if cand < best.get(v, float("inf")):
                best[v] = cand
                heapq.heappush(pq, (cand, v))
    return best
```

*(Note: In long-lived daemon priority queues where millions of scheduled jobs are canceled before firing, periodically rebuild/compact the heap once `stale_count > len(pq) // 2` so dead entries cannot accumulate in RAM.)*

### Trap 4: `bisect.insort` Hidden $O(N)$ Array Shift

"`bisect` uses binary search, so `insort` is $O(\log N)$" is one of the most common Big-O interview disqualifiers. `bisect.insort(arr, x)` performs $O(\log N)$ comparisons **followed by an $O(N)$ `list.insert` pointer shift**:

```python
import bisect

# ❌ O(N^2) total time: shifting up to N pointers on every stream arrival
sorted_latencies: list[float] = []
for sample in incoming_batch:
    bisect.insort(sorted_latencies, sample)

# ✅ O(N log N) batch build: C-level Powersort over contiguous buffer
sorted_latencies = sorted(incoming_batch)
```

---

## 6. Checkpoint Challenge

Implement `ConsistentHashRing` in [`checkpoint.py`](checkpoint.py) using only the Python 3.12+ standard library (`hashlib.sha256` and `bisect`):

```python
class ConsistentHashRing:
    def __init__(
        self,
        replicas: int = 100,
        nodes: Iterable[str] | None = None,
    ) -> None: ...

    def add_node(self, node: str) -> None: ...
    def remove_node(self, node: str) -> None: ...
    def get_node(self, key: str) -> str: ...
```

### Specification

1. **Constructor (`ConsistentHashRing(replicas: int = 100, nodes: Iterable[str] | None = None)`)**:
   - `replicas` specifies the number of virtual nodes placed on the ring per physical node. Raise `ValueError` if `replicas <= 0`.
   - If `nodes` is provided, register every node via `add_node`.
2. **Deterministic SHA-256 Ring Hashing**:
   - Map both virtual-node labels (e.g., `f"{node}:{i}"` for `i in range(replicas)`) and lookup keys (`key`) onto the 256-bit ring $[0, 2^{256})$ using UTF-8 `hashlib.sha256` converted to an integer (`int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big")`).
   - Do **not** use Python's built-in `hash()`, which is randomized per process via `PYTHONHASHSEED`.
3. **`add_node(node: str) -> None` (Idempotent)**:
   - Insert `replicas` virtual-node positions for `node` into the sorted ring structure (e.g., maintaining sorted order with `bisect`).
   - **Idempotency**: If `node` is already active on the ring, do nothing (never insert duplicate virtual nodes).
4. **`remove_node(node: str) -> None` (Idempotent)**:
   - Remove all `replicas` virtual-node positions belonging to `node` from the ring.
   - **Idempotency**: If `node` is not currently on the ring, do nothing (do not raise `KeyError` or `ValueError`).
5. **`get_node(key: str) -> str` ($O(\log(N \cdot V))$ Clockwise Lookup + Wrap-Around)**:
   - If the ring currently has no nodes, raise `LookupError`.
   - Hash `key` onto the 256-bit ring and locate the **first virtual node clockwise** at or after `key`'s hash position using `bisect.bisect_left`.
   - **Wrap-around**: When `key`'s hash exceeds the highest virtual-node position on the ring (`idx == len(ring)`), wrap clockwise around to index `0`.

Run the verification suite locally with:

```bash
pytest module-02/topic-03-collections-heapq-bisect/test_checkpoint.py
```
