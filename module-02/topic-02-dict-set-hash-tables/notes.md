# Day 5 — dict & set Compact Hash Tables, Open Addressing & Collisions

## 1. CPython & Memory Mental Model

Python's `dict` and `set` are the load-bearing hash tables behind almost everything in CPython—module namespaces, object `__dict__`s, keyword argument dispatch, caches, and ML vocabulary maps. Understanding their exact C layout turns them from "magic O(1) boxes" into predictable systems primitives.

### Pre-3.6 Sparse Table vs. Python 3.6+ Compact `dict`

Before Python 3.6, `dict` stored a single sparse array of 24-byte `PyDictEntry` structs (`hash`, `key`, `value`). At a 2/3 maximum load factor, at least one-third of all 24-byte slots sat empty, and iteration order depended on hash values.

Python 3.6 introduced **compact dicts** (refined in Python 3.11/3.12 with `dk_kind` specializations), splitting the hash table into two arrays:

1. **`dk_indices` (sparse hash index table)**: power-of-2 length, holding signed integers of the smallest width that fits `dk_entries` (`int8_t` for size <= 128, `int16_t` for <= 32,768, `int32_t`, or `int64_t`). Each slot contains:
   - `DKIX_EMPTY = -1` (never occupied along this chain)
   - `DKIX_DUMMY = -2` (tombstone left behind by deletion)
   - `>= 0` (dense index into `dk_entries`)
2. **`dk_entries` (dense insertion-ordered entries array)**: appended to strictly in insertion order.
   - `DICT_KEYS_GENERAL` (24 bytes/entry): `me_hash` (8B) + `me_key` (8B) + `me_value` (8B).
   - `DICT_KEYS_UNICODE` (16 bytes/entry, Python 3.11+): `me_key` (8B) + `me_value` (8B), skipping `me_hash` because `PyASCIIObject` already caches its hash!
   - `DICT_KEYS_SPLIT` (PEP 412 key-sharing dicts): class instances share a single key table while storing only instance values in `ma_values` (inlined directly on the object in Python 3.11+).

```
Logical mapping: {"b": 20, "a": 10} (capacity = 8, 1-byte indices)

dk_indices (8 bytes total):  [-1,  1, -1, -2, -1,  0, -1, -1]
                                   ^       ^       ^
                             index 1   tombstone  index 0

dk_entries (insertion order): [0: ("b", 20), 1: ("a", 10)]
```

### Open Addressing, Perturbation Probing & Tombstones

CPython does **not** use separate chaining (linked lists per bucket). Both `dict` and `set` use **open addressing**: all elements reside directly inside the flat table.

When a hash collision occurs, `dict` computes the next probe slot using **perturbation probing** (treating `perturb` as an unsigned integer so right shifts are logical, never arithmetic):

```python
PERTURB_SHIFT = 5
MASK64 = (1 << 64) - 1

perturb = raw_hash & MASK64
slot = perturb & (capacity - 1)
while slot_occupied:
    perturb >>= PERTURB_SHIFT
    slot = (slot * 5 + perturb + 1) & (capacity - 1)
```

Why this beats naive linear probing and plain LCG probing:
- High-order hash bits are mixed into the probe sequence on every collision (via `perturb >>= 5`), defeating structured collisions such as aligned pointers or powers of two.
- Once `perturb` drains to `0` (at most 13 iterations for 64-bit hashes), the recurrence becomes `slot = (5 * slot + 1) mod 2^k`. By the Hull-Dobell theorem, this full-period LCG visits **every single slot** in a power-of-2 table. (Note: while `perturb` is still non-zero, a perturbed step can momentarily collide with an earlier slot before the pure LCG phase takes over and finishes sweeping the table.)

When deleting a key, CPython **cannot** reset the slot to `DKIX_EMPTY (-1)`: doing so would silently truncate probe chains for keys inserted later along the same collision path. Instead, it writes `DKIX_DUMMY (-2)` (a tombstone) into `dk_indices` and nulls out `me_key`/`me_value` in `dk_entries`. A subsequent lookup skips over `DKIX_DUMMY`, while a subsequent insert remembers the **first** `DKIX_DUMMY` it passed and reuses that index slot (while still appending the new entry to the end of `dk_entries` to preserve insertion order).

### How `set` Differs From `dict`

In CPython (`Objects/setobject.c`), `set` does **not** use the compact `dk_indices` + `dk_entries` split because sets do not guarantee insertion order. Instead, `set` stores a single flat open-addressing table of 16-byte `setentry` structs (`key`, `hash`) and uses **hybrid linear probing** (`LINEAR_PROBES = 9`): it checks up to 9 adjacent slots inside the same CPU cache line before falling back to perturbation probing. That gives `set` noticeably faster cache-local lookups on dense workloads.

### Load Factor, Resizing & Hash Randomization

- **Usable fraction**: `USABLE_FRACTION(n) = (n << 1) // 3` (2/3 max load factor). Keeping at least 1/3 of slots empty bounds average probe length to ~1.5 probes.
- **Resizing**: When `dk_usable` reaches 0, `dict_resize` targets `minsize = ma_used * 3` rounded up to the next power of 2 (at least 8). If the table was bloated with tombstones rather than live keys, resizing compacts `dk_entries` and purges all `DKIX_DUMMY` slots—it can even stay the same size or shrink!
- **Important gotcha**: Plain `del d[k]` **never** triggers a resize or frees table memory. Only growth (or explicit `.clear()` / rebuilding) reclaims capacity.
- **SipHash & `PYTHONHASHSEED`**: To defeat HashDoS attacks against untrusted string keys, CPython hashes `str`, `bytes`, and `memoryview` with a per-process secret seed using **SipHash-1-3** (default since Python 3.11; SipHash-2-4 in 3.4–3.10). Note that `int` hashes to itself (except `-1` -> `-2`, because `-1` is CPython's C error sentinel).

## 2. Naive vs. Production-Grade Code

### Pattern A: Order-Preserving Deduplication

```python
# Naive implementation: O(n^2) membership scan on a list
def dedupe_naive(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        if item not in out:  # Linear scan every iteration!
            out.append(item)
    return out

# Production-grade implementation: O(n) in C via compact dict
def dedupe_prod(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))
```

### Pattern B: Avoiding Eager Allocation With `setdefault()`

```python
# Naive implementation: constructs a new list (or runs expensive factory) EVERY iteration
for user_id, event in events:
    buckets.setdefault(user_id, []).append(event)

# Production-grade implementation: zero wasted allocations on cache hits
from collections import defaultdict

buckets: defaultdict[str, list[str]] = defaultdict(list)
for user_id, event in events:
    buckets[user_id].append(event)
```

### Pattern C: Deletion Without Breaking Open-Addressing Chains

```python
# Naive implementation: setting deleted slot to EMPTY corrupts later probe chains!
indices[slot] = EMPTY_SLOT  # BUG: keys hashed past this slot become unreachable

# Production-grade implementation: mark slot with tombstone; purge on resize
indices[slot] = DUMMY_SLOT
entries[entry_idx] = None  # Drop key/value references for immediate GC
```

### Pattern D: Canonical Immutable Keys

```python
# Naive implementation: dict key mutates after insertion -> permanently lost bucket
class RequestKey:
    def __init__(self, tenant: str, path: str) -> None:
        self.tenant = tenant
        self.path = path
    def __hash__(self) -> int:
        return hash((self.tenant, self.path))
    def __eq__(self, other: object) -> bool:
        return isinstance(other, RequestKey) and (self.tenant, self.path) == (other.tenant, other.path)

# Production-grade implementation: frozen, slotted dataclass guarantees hash stability
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class RequestKey:
    tenant: str
    path: str
```

## 3. Time, Space & GIL Impact

| Structure | Lookup (avg / worst) | Insert (avg / worst) | Delete (avg / worst) | Order | Approx. Empty Size (64-bit, Py 3.12) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dict` | O(1) / O(n) | O(1) amort. / O(n) | O(1) / O(n) | Insertion | 64 B (`{}`) -> 224 B at 5 keys |
| `set` | O(1) / O(n) | O(1) amort. / O(n) | O(1) / O(n) | Arbitrary | 216 B (`set()`) -> 728 B at 5 keys |
| `list` | O(n) / O(n) | O(1) amort. tail | O(n) / O(n) | Positional | 56 B (`[]`) |

### Worst-Case Complexity & Tail Latency
- **Collision chains**: If `k` keys collide to the same hash, inserting them sequentially degrades from O(k) to **O(k²)**—enough to stall an `asyncio` event loop or trigger API timeouts with just a few thousand crafted keys.
- **Resize spikes**: Amortized O(1) hides p99.9 latency spikes. Resizing a 10-million-key dict rehashes all live entries synchronously inside a single C call, pausing the entire thread (and holding the GIL!) for hundreds of milliseconds.

### Memory Overhead
- Compact `dict` saves ~20–25% memory versus pre-3.6 dicts, and `DICT_KEYS_UNICODE` saves another 8 bytes/entry on string-keyed dicts (JSON payloads, kwargs, registries).
- Still, a Python `dict` consumes ~3×–5× more memory than a flat tuple, `dataclass(slots=True)`, or NumPy structured array. Storing 10M rows as `list[dict[str, float]]` easily burns gigabytes compared to columnar buffers (Polars/Arrow/NumPy).

### GIL & Concurrency Impact
- Operations on built-in keys (`str`, `int`, `tuple[str, int]`) execute purely in C while holding the GIL, making single bytecode operations like `d[k] = v` effectively atomic under Python 3.12's GIL (though compound check-then-set patterns like `if k not in d: d[k] = compute()` are **not** atomic!).
- **Custom `__hash__` and `__eq__` execute arbitrary Python bytecode**, which can release the GIL at eval-breaker boundaries. Another thread can mutate the dict mid-lookup, leading to subtle corruption or `RuntimeError: dictionary changed size during iteration`.
- Under `asyncio`, any dict operation itself never yields, so an accidental O(n²) collision loop or massive resize blocks every concurrent coroutine on that event loop.

## 4. Production Backend & AI/ML Use Cases

### Backend Engineering (70%)
- **FastAPI / API Gateway Rate Limiters & Idempotency Caches**: Long-lived in-memory dicts that absorb high insert/delete churn retain peak `dk_indices`/`dk_entries` capacity and accumulate tombstones. Pair TTL eviction with bounded capacity (`collections.OrderedDict` LRU) or move shared state to Redis (`SET key val NX EX ttl`).
- **SQLAlchemy Identity Map**: The ORM `Session` tracks loaded objects in a dict keyed by `(mapper, primary_key)` to guarantee one Python instance per database row within a unit of work.
- **HashDoS Hardening**: Keep `PYTHONHASHSEED=random` (default) in production containers/Dockerfiles; cap JSON object key counts and array sizes at the API edge (FastAPI/Pydantic) because `int` hashes to itself and custom integer-keyed dicts remain vulnerable to attacker-chosen collisions (e.g., powers of 2 / multiples of table size).
- **Celery / ARQ Task Deduplication**: Deduplicate fan-out job IDs using `dict.fromkeys` in-memory before bulk-dispatching to Redis/broker queues.

### AI & ML Infrastructure (30%)
- **vLLM PagedAttention Prefix Caching**: Content-addressed KV-cache block tables map immutable token-block hashes (`tuple[int, ...]` or SHA-256 prefix digests) to physical GPU block IDs in O(1) dicts—collisions or uncompacted tombstones directly inflate host RAM overhead.
- **Tokenizers & Vocabulary Lookups**: Mapping `token: str -> token_id: int` relies heavily on `DICT_KEYS_UNICODE` in pure Python prototypes; production serving swaps hot paths to Rust/C++ hash maps (e.g., HuggingFace `tokenizers`, `tiktoken`) to release the GIL and cut memory.
- **Feature Hashing ("The Hashing Trick")**: High-cardinality categorical features in recommender systems (PyTorch/ONNX serving) map strings into fixed power-of-2 embedding tables via `hash(feature) & (B - 1)`. Monitoring collision rate and max bucket depth—just like `detect_hash_collision_risk` in the checkpoint—is essential for controlling model accuracy degradation.
- **Dataset Exact Deduplication**: Streaming deduplication over millions of documents uses bounded Bloom filters or partitioned SHA-256 hash sets rather than keeping raw document strings in a single process-wide `set`.

## 5. FAANG Interview Traps

1. **Key Preservation on Equality Match (`True == 1 == 1.0`)**:
   `{True: "a", 1: "b", 1.0: "c"}` evaluates to **`{True: "c"}`** (length 1). CPython **keeps the first key object** and **overwrites only the value**. All three compare equal and share `hash == 1`.
2. **`float('nan')` Identity vs. Equality**:
   CPython checks pointer identity (`a is b`) **before** calling `__eq__`. Thus `nan = float('nan'); d = {nan: 1}` returns `1` for `d[nan]`, yet raises `KeyError` for `d[float('nan')]`! Putting two distinct `float('nan')` objects in a `set` yields length `2`.
3. **`hash(-1) == -2`**:
   `-1` is CPython's C-level error return sentinel for `PyObject_Hash`, so `hash(-1)` is silently remapped to `-2`. Also watch out for signed right shifts in custom probing code: in Python, `-1 >> 5 == -1` forever unless you mask `perturb` to unsigned 64-bit (`& 0xFFFFFFFFFFFFFFFF`).
4. **Overriding `__eq__` Without `__hash__`**:
   Defining `__eq__` on a class automatically sets `__hash__ = None`, making instances unhashable (`TypeError: unhashable type`). Restore hashability only if equality fields are immutable (`@dataclass(frozen=True)`).
5. **Mutating Size During Iteration**:
   Adding or deleting keys inside `for k in d:` raises `RuntimeError: dictionary changed size during iteration`. Updating an **existing** key's value *is* allowed because table structure and size do not change.
6. **Deletion Does Not Shrink Memory**:
   Inserting 5M keys and deleting 4.99M leaves the huge underlying hash table allocated in RAM. Reassign or rebuild (`d = dict(d)`) to reclaim memory.
7. **`dict.fromkeys(keys, [])` Aliasing Bug**:
   All keys share the **exact same list instance**. Always use a dict comprehension `{k: [] for k in keys}` for mutable defaults.
8. **`int` Hash Collisions Bypass `PYTHONHASHSEED`**:
   `PYTHONHASHSEED` randomizes `str`/`bytes` via SipHash, **not** `int`. Attackers submitting crafted integer IDs (like `k * 2^p`) can still induce worst-case collision behavior in unguarded dicts keyed by raw integers.

## 6. Checkpoint Challenge

Implement the pure-Python 3.12+ open-addressing hash table and collision diagnostics module in `checkpoint.py` matching the exact signatures in `solution.py`:

1. **Constants & Data Models**:
   - `DEFAULT_MIN_CAPACITY = 8`, `PERTURB_SHIFT = 5`, `EMPTY_SLOT = -1`, `DUMMY_SLOT = -2`
   - `HashTableStats` (frozen slotted dataclass): `size`, `tombstones`, `capacity`, `entries_length`, `load_factor`, `live_load_factor`, `total_probes`, `total_resizes`
   - `CollisionReport` (frozen slotted dataclass): `total_keys`, `unique_keys`, `distinct_hashes`, `bucket_count`, `max_bucket_depth`, `collision_count`, `collision_rate`, `is_high_risk`
2. **`CompactHashMap[K, V]`**:
   - Compact split layout (`_indices: list[int]` + insertion-ordered `_entries: list[_Entry[K, V] | None]`) mirroring CPython 3.6+ dicts.
   - Unsigned 64-bit perturbation probing (`perturb >>= PERTURB_SHIFT; slot = (slot * 5 + perturb + 1) & mask`) so negative hashes (including `-1`) never loop infinitely.
   - Identity-first equality matching (`entry.key is key or entry.key == key`) and key preservation on overwrite (`True`/`1`/`1.0`, `float('nan')`).
   - Tombstone-safe `delete()` setting `DUMMY_SLOT` in `_indices` and `None` in `_entries`; reusing `DUMMY_SLOT` on insert while preserving insertion order at the tail of `_entries`.
   - Automatic resizing when load factor would exceed `2/3` or `len(_entries) >= capacity`, targeting `max(min_capacity, next_pow2(max(1, size * 3)))`, plus explicit `compact()`.
   - Fail-fast `items()`, `keys()`, and `values()` iterators raising `RuntimeError` if size changes (or table compacts) mid-iteration, while permitting in-place value updates.
   - Full mapping helpers (`__getitem__`, `__setitem__`, `__delitem__`, `__contains__`, `__len__`, `__iter__`, `get`, `set`, `delete`, `compact`, `stats`).
   - `total_probes` counts open-addressing probe steps across user lookups, inserts, and deletes (not rehash rebuilding), enabling exact verification of O(1) vs O(n²) collision behavior.
3. **`detect_hash_collision_risk(keys, *, hash_fn=None, bucket_count=None) -> CollisionReport`**:
   - Deduplicates keys preserving equality semantics, resolves power-of-2 `bucket_count` using the 2/3 load-factor rule when omitted (validating positive power of 2 when supplied), computes `distinct_hashes`, `max_bucket_depth`, `collision_count`, `collision_rate`, and `is_high_risk` (`max_bucket_depth >= 8` or `(unique_keys >= 16 and collision_rate > 0.5)`).
4. **`dedupe_preserve_order(items, *, key=None) -> list[T]`**:
   - O(n) order-preserving deduplication keeping the **first** occurrence. Uses `dict.fromkeys` fast path when `key is None`; supports unhashable items when a hashable `key` projection is provided.

Run `pytest test_solution.py` against your completed logic (or verify the reference `solution.py`) to confirm all invariants, edge cases, and collision tests pass.
