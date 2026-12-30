# Day 5 (Topic 02) — `dict` & `set` Internals: Compact Hash Tables, Open Addressing & Hash Collisions

## 1. CPython & Memory Mental Model

### Pre-3.6 Sparse Tables vs. CPython 3.6+ Compact `dict` (`dk_indices` + `dk_entries`)

Before Python 3.6, `dict` allocated a single sparse array of $2^k$ `PyDictKeyEntry` structs (`24 bytes` each on 64-bit platforms: `8B` cached hash + `8B` `PyObject *me_key` + `8B` `PyObject *me_value`). At least $1/3$ of those 24-byte slots sat completely empty, scattering active entries across cache lines and iterating in arbitrary hash-slot order.

Starting in **CPython 3.6** (designed by Raymond Hettinger and made a **Python language guarantee in 3.7**, PEP 468), `PyDictKeysObject` (`Objects/dictobject.c`) splits storage into two tightly coordinated arrays:

1. **`dk_indices` — Sparse Hash-Index Array (length $2^k$, minimum $8$)**:
   - Stores narrow **signed integers** pointing to positions inside `dk_entries`, scaling element width dynamically with table capacity:
     - `int8_t` (`1 byte` per slot) when $2^k \le 128$
     - `int16_t` (`2 bytes` per slot) when $2^k \le 32{,}768$
     - `int32_t` (`4 bytes` per slot) when $2^k \le 2^{31}$
     - `int64_t` (`8 bytes` per slot) above $2^{31}$
   - Reserves negative sentinel values for non-active buckets:
     - `DKIX_EMPTY (-1)`: Virgin slot — **immediately terminates** an unsuccessful lookup probe chain.
     - `DKIX_DUMMY (-2)`: **Tombstone** written by `del d[k]` / `d.pop(k)` — tells lookups *"keep probing past this deleted bucket"* while allowing future insertions to recycle the slot.
2. **`dk_entries` — Dense Insertion-Ordered Entry Array (capacity $\lfloor \frac{2}{3} \cdot 2^k \rfloor$)**:
   - Appends every newly inserted `(me_hash, me_key, me_value)` triple sequentially at `dk_nentries`.
   - In **Python 3.11+**, all-`str` dictionaries use specialized `PyDictUnicodeEntry` records (`16 bytes`: `me_key`, `me_value` only), omitting `me_hash` because `PyASCIIObject` already caches its SipHash digest inside the string header! Instance attribute dicts also share key tables across instances (**PEP 412 split-table dicts**).

```text
Insertion sequence: d["host"] = "db-1"; d["port"] = 5432; d["tls"] = True

dk_indices (sparse 8 x int8_t hash table; -1 = DKIX_EMPTY, -2 = DKIX_DUMMY):
+----+----+----+----+----+----+----+----+
| -1 |  1 | -1 |  0 | -1 | -1 |  2 | -1 |
+----+----+----+----+----+----+----+----+
        |         |              |
        |         +----+         +-----------------+
        v              v                           v
dk_entries (dense array appended in exact insertion order, length = 5):
+-----+----------+----------+----------+
| idx | me_hash  | me_key   | me_value |
+-----+----------+----------+----------+
|  0  | 0x91a... | "host"   | "db-1"   |
|  1  | 0x4f1... | "port"   | 5432     |
|  2  | 0xc7e... | "tls"    | True     |
|  3  |   ---    |  NULL    |  NULL    |  (unused capacity)
|  4  |   ---    |  NULL    |  NULL    |  (unused capacity)
+-----+----------+----------+----------+
```

**Why this layout wins in production:**
- **20%–25% smaller memory footprint**: Empty hash buckets cost `1–2 bytes` in `dk_indices` instead of `24 bytes`.
- **Sequential CPU cache locality**: Iterating `d.keys()`, `d.values()`, or `d.items()` scans `dk_entries[0 .. dk_nentries - 1]` linearly in L1/L2 cache (skipping `me_value == NULL` holes left by deletions) and **guarantees insertion-order preservation**.

---

### Open Addressing & Perturbation Probing

Unlike Java's `HashMap` or C++ `std::unordered_map` (separate chaining with heap-allocated linked nodes), CPython `dict` and `set` use **open addressing**: all probe candidates reside inside the contiguous `dk_indices` (or `setentry`) array with zero per-entry node allocations.

Why CPython rejects naive linear probing (`i = (i + 1) & mask`):
- In CPython, small and medium integers hash to themselves (`hash(42) == 42`), and default `object.__hash__` hashes shifted memory addresses. If keys share low-order bits, naive linear probing causes **primary clustering**, turning $O(1)$ lookups into long contiguous probe runs.

Instead, CPython probes table size $2^k$ (`mask = (1 << k) - 1`) using a full-period affine recurrence mixed with all 64 bits of the hash via `perturb`:

```python
PERTURB_SHIFT = 5
mask = table_size - 1
i = h & mask
perturb = h & 0xFFFF_FFFF_FFFF_FFFF  # unsigned size_t in C

while slot_requires_continue(i):
    perturb >>= PERTURB_SHIFT
    i = (i * 5 + 1 + perturb) & mask
```

1. **High-bit avalanche (`perturb >>= 5`)**: Every collision shifts 5 fresh high-order bits of the 64-bit hash into the next index calculation. After $\lceil 64 / 5 \rceil = 13$ collisions, `perturb` reaches `0`, even if two distinct hashes had identical lower 32 bits.
2. **Full-table coverage (`5 * i + 1 mod 2^k`)**: Once `perturb == 0`, $i \mapsto (5i + 1) \bmod 2^k$ is a linear congruential generator guaranteed by the Hull–Dobell theorem to visit **every single slot** in $0 \dots 2^k - 1$ before repeating.
3. **`set` hybrid probing (`Objects/setobject.c`)**: Because `PySetObject` stores `(hash, key)` pairs directly in a single `setentry` array (`16 bytes` per slot, no separate `dk_indices`), `set` checks up to `LINEAR_PROBES = 9` adjacent entries in the **same 64-byte CPU cache line** before stepping via `perturb >>= 5`. Consequently, **`set` does NOT preserve insertion order**.

---

### The $2/3$ Resize Load Factor & `DKIX_DUMMY` Tombstone Compaction

Open-addressed probe lengths grow sharply as load factor $\alpha$ approaches $1.0$ (expected unsuccessful probe count $\approx \frac{1}{1 - \alpha}$). CPython caps `dict` fill at **$\alpha \le 2/3$**:

$$\text{USABLE\_FRACTION}(2^k) = \left\lfloor \frac{2 \cdot 2^k + 1}{3} \right\rfloor \quad \text{(e.g., } 8 \to 5,\; 16 \to 10,\; 32 \to 21,\; 64 \to 42\text{)}$$

- **What happens on `del d[k]`**:
  - In `dk_indices`, the bucket is marked `DKIX_DUMMY (-2)` (never `DKIX_EMPTY`, which would sever probe chains for keys inserted later along the same collision path!).
  - In `dk_entries[ix]`, `me_key` and `me_value` are `Py_DECREF`'d and set to `NULL`, **without** incrementing `dk_usable` and **without** shrinking the table in place.
- **What happens when `dk_usable == 0` (`dictresize`)**:
  - CPython selects the smallest power of two $2^{k'} \ge 8$ strictly greater than `3 * ma_used` (`ma_used` = live entries only).
  - If few deletions occurred, capacity doubles ($2^k \to 2^{k+1}$). If a workload performed heavy churn (insert 1,000 keys, delete 900, insert more), `dictresize` **reclaims tombstones** and can keep the same capacity or even shrink!
  - All surviving entries are copied densely into the new `dk_entries` in original insertion order and re-indexed into a fresh `dk_indices` **using their cached `me_hash` without re-calling `__hash__()`**, completely purging every `DKIX_DUMMY` tombstone.

---

### Hash Flooding DoS Protection: Keyed SipHash-1-3 & `PYTHONHASHSEED`

In unkeyed hash functions (Python < 3.3), an attacker could precompute 50,000 strings that all collided to the exact same hash value and submit them as HTTP query parameters or JSON object keys. Inserting $N$ colliding keys into an open-addressed hash table takes $1 + 2 + \dots + N = \Theta(N^2)$ probes—pegging a web worker CPU for minutes on a single tiny request (**Hash-DoS**).

**CPython's defense (PEP 456):**
- At interpreter startup, CPython initializes a secret 128-bit random seed from the OS CSPRNG and hashes `str`, `bytes`, and `datetime` values with **SipHash-1-3** (a cryptographic PRF family).
- **Operational consequence**: `hash("user:42")` produces a **different** integer in every Python worker process!
  - Never persist `hash(x)` to Postgres, Redis keys, Kafka partitioners, or content fingerprints across processes—use deterministic digests (`hashlib.sha256`, `hashlib.blake2b`, `zlib.crc32`) instead.
  - Setting `PYTHONHASHSEED=0` (or a fixed integer `1..4294967295`) forces deterministic hashes for reproducible debugging, but **must never be set on untrusted internet-facing services**.

---

### The `__hash__` / `__eq__` Algebraic Contract

Every key stored in a `dict` or `set` must satisfy two invariants:

1. **Equality Implies Equal Hash**:
   $$\forall a, b:\quad (a == b) \implies (\operatorname{hash}(a) == \operatorname{hash}(b))$$
   - During `d[query]`, CPython computes `h = hash(query)` and probes `dk_indices`. At each candidate entry `ep`, CPython checks:
     1. `ep->me_key is query` (**pointer-identity fast path** — immediate hit without calling `__eq__`!).
     2. `ep->me_hash == h` (cheap 64-bit C integer comparison — skips `__eq__` on mismatch!).
     3. `ep->me_key == query` (full rich comparison `PyObject_RichCompareBool`).
   - Notice the converse is **not** required: `hash(a) == hash(b)` with `a != b` is a routine **hash collision**, resolved cleanly by step 3 + perturbation probing.
   - Violating the forward implication (`a == b` while `hash(a) != hash(b)`) routes `a` and `b` to completely different initial buckets, causing failed lookups (`b in {a}` returns `False`) and duplicate logical keys in the same `set`/`dict`!
2. **Temporal Hash Stability (Immutability)**:
   - While an object lives inside a `dict` or `set`, its `hash(obj)` and equality outcomes **must never mutate**. Mutating a field included in `__hash__` leaves the entry stranded at its old `dk_indices` bucket—unreachable by new hash probes AND impossible to remove via `s.remove(obj)`!

---

## 2. Naive vs. Production-Grade Code

### Aggregating & Deduplicating Normalized API Gateway Traffic

```python
from collections.abc import Iterable
from dataclasses import dataclass


# ❌ NAIVE IMPLEMENTATION:
# 1) Linear scan over a list of seen keys -> O(N * U) = O(N^2) worst-case CPU!
# 2) Repeatedly allocates lowercased tuples on every inner-loop comparison.
def count_routes_naive(
    events: Iterable[tuple[str, str]],
) -> list[tuple[tuple[str, str], int]]:
    counts: list[tuple[tuple[str, str], int]] = []
    for method, path in events:
        target = (method.lower(), path.lower())
        for idx, (existing_key, total) in enumerate(counts):
            if existing_key == target:
                counts[idx] = (existing_key, total + 1)
                break
        else:
            counts.append((target, 1))
    return counts


# ✅ PRODUCTION-GRADE IMPLEMENTATION:
# 1) Immutable, slotted value object normalizes once on construction (or via consistent
#    __hash__ / __eq__) -> O(1) average bucket lookup, O(N) total time!
# 2) Compact dict preserves first-seen route insertion order automatically.
@dataclass(frozen=True, slots=True)
class RouteKey:
    method: str
    path: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", self.method.strip().upper())
        object.__setattr__(self, "path", self.path.strip().lower())


def count_routes_production(
    events: Iterable[tuple[str, str]],
) -> dict[RouteKey, int]:
    counts: dict[RouteKey, int] = {}
    for method, path in events:
        key = RouteKey(method, path)
        counts[key] = counts.get(key, 0) + 1
    return counts
```

And for **order-preserving $O(N)$ deduplication** of any hashable stream in Python 3.7+:

```python
# Preserves exact first-seen items and insertion order in C-speed O(N) average time:
unique_items = list(dict.fromkeys(items))
```

---

## 3. Time, Space & GIL Impact

### Asymptotic Complexity Summary

| Operation | `dict` / `set` (Average) | `dict` / `set` (Worst Case*) | `list` / `tuple` Equivalent |
| :--- | :--- | :--- | :--- |
| Membership (`x in c`) | $O(1)$ | $O(N)$ | $O(N)$ linear scan |
| Lookup / Insert / Update | $O(1)$ amortized | $O(N)$ | $O(1)$ by index / $O(N)$ by key |
| Delete (`del d[k]`, `s.discard(x)`) | $O(1)$ (writes tombstone) | $O(N)$ | $O(N)$ element shift |
| Iteration (`for x in c`) | $O(N)$ (`dict`: `dk_entries`; `set`: `table` capacity) | $O(\text{capacity})$ after mass deletes without resize | $O(N)$ |
| Set Algebra (`a & b`, `a - b`) | $O(\min(\|a\|, \|b\|))$ / $O(\|a\|)$ | $O(\|a\| \cdot \|b\|)$ | $O(\|a\| \cdot \|b\|)$ nested loops |

*\*Worst-case $O(N)$ per lookup requires $O(N)$ colliding hashes—prevented on `str`/`bytes` by keyed SipHash-1-3, though still theoretically triggerable with crafted custom `__hash__` or pathological integer sequences congruent modulo $2^k$.*

### Space & Resize Profile (64-bit CPython 3.12)

- Empty `{}`: `64 bytes` (points to static immutable `Py_EMPTY_KEYS`).
- First insertion (`1..5` keys): `224–232 bytes` (`PyDictObject` header + `PyDictKeysObject` + `8 x 1B` `dk_indices` + `5` entries).
- Step-function growth occurs only when crossing $\lfloor \frac{2}{3} \cdot 2^k \rfloor$ (`5 -> 6`, `10 -> 11`, `21 -> 22`, `42 -> 43`, `85 -> 86`, ...).
- **Pre-sizing tip**: `dict.fromkeys(known_keys)` sizes the hash table in one C allocation up front rather than resizing repeatedly from `8 -> 16 -> 32 -> ...`.

### GIL & Concurrency Behavior

- **Built-in primitive keys (`str`, `int`)**: A single C-level `d[k] = v` executes inside C without Python bytecode suspension if `k`'s `__hash__` and `__eq__` are pure C routines.
- **Custom Python keys release the GIL illusion**: Whenever `lookdict` invokes a user-defined Python `__hash__` or `__eq__`, the PVM evaluates Python bytecode and **can switch threads mid-lookup**! If another thread mutates or resizes `d` while `lookdict` is suspended inside `__eq__`, lookup state is invalidated (CPython restarts or raises `RuntimeError`).
- **Compound operations (`d[k] = d.get(k, 0) + 1`) are NEVER atomic**: `LOAD_METHOD get` -> `CALL` -> `BINARY_OP (+)` -> `STORE_SUBSCR` spans multiple bytecode instructions; concurrent threads will lose increments without a `threading.Lock`.
- **Free-threaded Python (PEP 703, `--disable-gil`)**: Per-dict critical sections prevent C-level memory corruption/segfaults, but application-level invariants (check-then-act, multi-key updates, safe iteration) still require explicit synchronization (`threading.Lock` or immutable copy-on-write snapshots).

---

## 4. Production Backend & AI/ML Use Cases

1. **Backend — API Gateway Idempotency & Webhook Deduplication**:
   - Payment, order, and webhook ingestion endpoints normalize `(method, path, client_id)` or `Idempotency-Key` headers into immutable value objects stored in an in-memory LRU/TTL `dict` (single-node fast filter) backed by Redis `SET key val NX EX ttl`, dropping duplicate retries in $O(1)$ before hitting Postgres.
2. **Backend — Eliminating ORM N+1 Queries via Hash-Join Hydration**:
   - Instead of executing `SELECT * FROM users WHERE id = ?` inside a `for order in orders:` loop ($N$ round-trips) or scanning a fetched `users` list ($O(N \cdot M)$), batch-fetch once and index `users_by_id = {u.id: u for u in users}` for $O(N + M)$ in-memory enrichment.
3. **AI/ML — Tokenizer Vocabulary & BPE Merge Rank Tables**:
   - LLM tokenizers (tiktoken / SentencePiece equivalents) map `(left_token_id, right_token_id)` byte-pair tuples in a `dict[tuple[int, int], int]` merge-rank hash table, performing millions of $O(1)$ pair lookups per second during prompt encoding.
4. **AI/ML — Streaming Training Corpus & RAG Chunk Exact Deduplication**:
   - Pre-training and RAG ingestion pipelines hash normalized document chunks (`hashlib.blake2b(text.encode(), digest_size=16).digest()`) into a `set[bytes]` (or `dict.fromkeys` when preserving deterministic document ordering across shards), filtering duplicate boilerplate in $O(1)$ per chunk without storing multi-kilobyte raw texts twice.

---

## 5. FAANG Interview Traps

### Trap 1: `{1: 'a', True: 'b', 1.0: 'c'}` Collapses to `{1: 'c'}`!

```python
d = {1: "a", True: "b", 1.0: "c"}
assert d == {1: "c"}
assert len(d) == 1
assert type(next(iter(d))) is int  # Key remains `1` (int), value becomes `"c"`!
```

- **Why**: In Python, `bool` subclasses `int`, and numeric types unify hashing across mathematical value (`1 == True == 1.0` and `hash(1) == hash(True) == hash(1.0) == 1`).
- **Key-retention rule**: When `d[new_key] = new_val` finds an existing entry `ep` with `ep.me_key == new_key`, CPython **keeps the original `ep.me_key` object (`1`)** and **replaces only `ep.me_value`** (`'a'` -> `'b'` -> `'c'`). Thus `{True: 'x', 1: 'y'}` yields `{True: 'y'}`!
- *Bonus CPython trivia*: In C, `-1` is the error return sentinel of `tp_hash`, so CPython remaps `-1` to `-2`: `hash(-1) == hash(-2) == -2`!

### Trap 2: Defining `__eq__` Silently Disables `__hash__` (`__hash__ = None`)

```python
class Endpoint:
    def __init__(self, path: str) -> None:
        self.path = path

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Endpoint) and self.path == other.path


# Endpoint.__hash__ is automatically set to None!
# {Endpoint("/health")} -> TypeError: unhashable type: 'Endpoint'
```

- **Why**: Inheriting `object.__hash__` (pointer identity) alongside value-based `__eq__` would break `a == b => hash(a) == hash(b)` for two distinct instances `Endpoint("/health") == Endpoint("/health")`. CPython therefore sets `cls.__hash__ = None` whenever `__eq__` is defined without `__hash__` (including default mutable `@dataclass`!).
- **Fix**: Make the type genuinely immutable (`@dataclass(frozen=True, slots=True)` or read-only properties) and implement `__hash__` over the exact same normalized fields used in `__eq__`.

### Trap 3: Mutating a `dict` or `set` During Iteration

```python
sessions = {"s1": 0, "s2": 15, "s3": 0}

# ❌ Raises: RuntimeError: dictionary changed size during iteration
for sid, active in sessions.items():
    if active == 0:
        del sessions[sid]

# ✅ Fix A (in-place deletion): iterate over an eager key snapshot
for sid in [k for k, active in sessions.items() if active == 0]:
    del sessions[sid]

# ✅ Fix B (functional rebuild, fastest when dropping many keys):
sessions = {sid: active for sid, active in sessions.items() if active > 0}
```

### Trap 4: Eager Default Evaluation in `dict.setdefault(k, expensive())`

```python
# ❌ BUG: `compile_schema(name)` executes on EVERY call — even on 99.9% cache hits!
schema = schema_cache.setdefault(name, compile_schema(name))

# ✅ Fix A: Lazy conditional branch (evaluates factory ONLY on cache miss)
if (schema := schema_cache.get(name)) is None:
    schema = compile_schema(name)
    schema_cache[name] = schema

# ✅ Fix B: `collections.defaultdict(list)` for zero-arg container factories
```

---

## 6. Checkpoint Challenge

Implement `RequestFingerprint` and `dedupe_requests(requests)` in [`checkpoint.py`](checkpoint.py) using only the Python 3.12+ standard library:

```python
class RequestFingerprint:
    method: str
    path: str
    client_id: str
    ...


def dedupe_requests(
    requests: Iterable[RequestFingerprint],
) -> list[RequestFingerprint]:
```

### Specification

1. **`RequestFingerprint(method: str, path: str, client_id: str)`**:
   - **Attributes**: Expose `method`, `path`, and `client_id` as read-only `str` attributes preserving the exact strings passed at construction time (e.g., `RequestFingerprint("Post", "/V1/Infer", "Client-A").path == "/V1/Infer"`).
   - **Immutability**: Any attempt to reassign or delete an attribute after construction (e.g., `fp.method = "GET"` or `del fp.path`) must raise `dataclasses.FrozenInstanceError` or `AttributeError`.
   - **Case-Insensitive Value Equality (`__eq__`)**:
     - Two `RequestFingerprint` instances are equal if and only if their `method`, `path`, and `client_id` match **case-insensitively** (e.g., using `.casefold()` or `.lower()`).
     - Comparing against a non-`RequestFingerprint` object must return `NotImplemented` (so `fp == "GET /v1"` evaluates cleanly to `False`).
   - **Hash Contract (`__hash__`)**:
     - Must be usable as a `dict` key and `set` member, satisfying `fp1 == fp2 => hash(fp1) == hash(fp2)` across all case variations.
2. **`dedupe_requests(requests: Iterable[RequestFingerprint]) -> list[RequestFingerprint]`**:
   - Accept any `Iterable[RequestFingerprint]` (including lazy generators/iterators).
   - Deduplicate requests according to `RequestFingerprint` equality in **$O(N)$ average time** (must easily process `50,000` items well under `1.0s`).
   - Preserve **first-seen order** and retain the **exact first-seen `RequestFingerprint` instance** for each equivalence group (so later case-variant duplicates are dropped while the first occurrence's original casing/object identity is kept).

Run the verification suite locally with:

```bash
pytest module-02/topic-02-dict-set-hash-tables/test_checkpoint.py
```
