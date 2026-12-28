# Day 2 — Mutability, Memory Aliasing & Shallow vs. Deep Copying

## 1. CPython & Memory Mental Model

In CPython, **variables are not typed boxes that hold values**; they are name-to-pointer bindings stored in a namespace (`dict` for globals/instances, fast C array `localsplus` for function frames). Every value on the heap is a `PyObject` containing at least:

- `ob_refcnt`: reference count tracking how many pointers currently reference this object.
- `ob_type`: pointer to the `PyTypeObject` defining behavior (mutability, methods, slots).
- Payload bytes (for built-ins: integer digits, UTF-8/UCS buffer, array of `PyObject*` pointers for `list`/`tuple`, hash table entries for `dict`).

Because assignment (`b = a`) only copies the **pointer** and increments `ob_refcnt`, `a` and `b` become **aliases** of the exact same heap object (`id(a) == id(b)` and `a is b`).

### Mutable vs. Immutable Objects

| Category | Built-in Types | In-Place Mutation | Aliasing Risk |
| --- | --- | --- | --- |
| Immutable | `int`, `float`, `bool`, `str`, `bytes`, `tuple`, `frozenset`, `None` | Impossible at the object header/slot level | Safe to share (except containers holding mutable children) |
| Mutable | `list`, `dict`, `set`, `bytearray`, custom classes (by default) | Mutates heap payload while preserving `id()` | High — one alias's mutation silently alters all aliases |
| Read-Only View | `types.MappingProxyType` | Blocks key insertion/deletion/replacement | **Trap:** still exposes the live underlying `dict` and any mutable nested values |

### The Shallow Container Rule

An immutable container only freezes **its own pointer slots**, not the objects those pointers reference:

```python
t = ([1, 2], "ok")
t[0].append(3)   # Succeeds: tuple slot 0 still points to the same list!
# t == ([1, 2, 3], "ok")
# hash(t) -> TypeError: unhashable type: 'list'
```

The exact same rule applies to `@dataclass(frozen=True, slots=True)`: `frozen=True` blocks attribute rebinding (`obj.tags = []` raises `FrozenInstanceError`), **not** mutating `obj.tags.append("x")`.

### Reference Copying vs. Shallow Copying vs. Deep Copying

1. **Reference assignment (`b = a`):** O(1). Zero allocations. `a is b`.
2. **Shallow copy (`copy.copy(a)`, `list.copy()`, `dict.copy()`, `a[:]`, `dict(a)`, `{**a}`, `a | {}`):** Allocates a **new outer container** holding the **exact same inner `PyObject*` pointers**. Mutating nested objects leaks across copies.
3. **Deep copy (`copy.deepcopy(a)`):** Recursively traverses the object graph and allocates new objects for mutable nodes, maintaining a `memo: dict[int, Any]` keyed by `id(obj)`. The `memo` dictionary solves two critical graph problems:
   - **Cycle termination:** Self-referential or mutually recursive graphs (`a -> b -> a`) register the newly allocated shell in `memo[id(src)]` *before* recursing into children, preventing `RecursionError`.
   - **DAG structural preservation:** If `x` is referenced twice inside the original graph (`root = {"a": x, "b": x}`), the cloned graph preserves internal sharing (`clone["a"] is clone["b"]`) while remaining isolated from `x`.

### Subtle CPython Optimizations & Custom Hooks

- **Exact immutable short-circuits:** `tuple(t) is t`, `bytes(b) is b`, `copy.copy(t) is t`, and `() is ()` return the existing singleton/object without allocation.
- **Customizing copies:** Implement `__copy__(self)` and `__deepcopy__(self, memo: dict[int, Any])`. Always register `memo[id(self)] = clone` before copying child fields in `__deepcopy__`, or return `self` (also registered in `memo`) for large immutable artifacts that should use zero-copy structural sharing.
- **Sequence multiplication:** `[[0] * 3] * 3` replicates the **same inner list pointer three times**, whereas `[[0] * 3 for _ in range(3)]` allocates three independent lists.

## 2. Naive vs. Production-Grade Code

### Anti-Pattern A: Mutable Default Arguments & Matrix Aliasing

```python
# Naive: default list is evaluated ONCE at def-time and stored in func.__defaults__
def record_event(event: str, log: list[str] = []) -> list[str]:
    log.append(event)
    return log

# Production-grade: None sentinel allocates a fresh list per call
def record_event(event: str, log: list[str] | None = None) -> list[str]:
    target = [] if log is None else log
    target.append(event)
    return target
```

### Anti-Pattern B: Shallow Copy Leak in Nested Config Overrides

```python
# Naive: .copy() only duplicates the top-level dict; nested dict/list are aliased
def build_request_config(base: dict, model: str, stop: str) -> dict:
    cfg = base.copy()
    cfg["params"]["model"] = model          # Mutates base!
    cfg["params"]["stop"].append(stop)      # Mutates base for all future requests!
    return cfg

# Production-grade: deep copy + recursive merge (or immutable snapshot)
def build_request_config(base: dict, model: str, stop: str) -> dict:
    cfg = copy.deepcopy(base)
    cfg["params"]["model"] = model
    cfg["params"]["stop"].append(stop)
    return cfg
```

### Anti-Pattern C: Naive Recursive Cloning on Cyclic Graphs

```python
# Naive: no memo -> RecursionError on cycles, breaks DAG sharing
def naive_clone(node: Node) -> Node:
    return Node(node.name, [naive_clone(n) for n in node.neighbors])

# Production-grade: register shell in memo BEFORE recursing
def __deepcopy__(self, memo: dict[int, Any]) -> Self:
    clone = type(self).__new__(type(self))
    memo[id(self)] = clone
    clone.name = self.name
    clone.metadata = copy.deepcopy(self.metadata, memo)
    clone.neighbors = copy.deepcopy(self.neighbors, memo)
    return clone
```

### Anti-Pattern D: Blind `copy.deepcopy` Over Huge Immutable Artifacts

Cloning an inference request payload containing a 50 MB embedding/vocabulary table with plain `copy.deepcopy` wastes CPU and RAM duplicating read-only data. Wrapping immutable payloads in a class whose `__deepcopy__` returns `self` keeps mutable metadata isolated while sharing the backing buffer in O(1).

## 3. Time, Space & GIL Impact

| Operation | Time | Extra Space | Notes |
| --- | --- | --- | --- |
| `b = a` | O(1) | O(1) | Single pointer copy + `ob_refcnt++` |
| `list.copy()` / `dict.copy()` | O(n) | O(n) pointers (~8 B/slot on 64-bit) | C-level `memcpy` of pointer array; fast |
| `copy.deepcopy(obj)` | O(V + E) | O(V + E) + `memo` dict | Pure-Python dispatch loop: **10x–100x slower** than manual typed cloning |
| `MappingProxyType` cached read | O(1) | O(1) per read | Build once with deep freeze, share across readers safely |
| `SharedBlob.__deepcopy__` | O(1) | O(1) | Preserves identity of immutable large buffers |

### GIL, Prefork Workers & Cache-Line Effects

- **GIL contention:** `copy.deepcopy` executes almost entirely in pure Python (`copy.py` dispatch dict lookups, `id()` hashing, recursive Python frame pushes). On a web server handling large nested JSON dicts, a single deep copy holds the GIL for milliseconds at a time, adding tail-latency jitter across concurrent threads.
- **OS Copy-on-Write (CoW) in prefork workers (Gunicorn / Celery / ARQ):** Parent processes load lookup tables and model configs before `fork()`. Every `Py_INCREF`/`Py_DECREF` or dict mutation inside a child worker writes to the `PyObject` header cache line, triggering OS page faults that duplicate entire 4 KB pages and inflate RSS. Use immutable structures and `gc.freeze()` post-preload where appropriate.
- **Free-threaded Python (PEP 703 / 3.13t):** High-frequency aliasing of shared containers creates atomic refcount contention across CPU cores.
- **Cycles and GC:** Cloned cyclic graphs cannot be reclaimed immediately by reference counting when dropped; they linger until the cyclic garbage collector runs.
- **Hot-path alternative:** Prefer explicit shallow/typed constructors, `pydantic` `model_copy(update=...)`, or cached deeply frozen views (`MappingProxyType` + `tuple`) over blanket `copy.deepcopy`.

## 4. Production Backend & AI/ML Use Cases

### Production Backend (70%)

1. **FastAPI / ASGI middleware config isolation:** A module-level default headers or retry policy `dict` shallow-copied into request state leaks tenant headers (`X-Tenant-ID`, auth scopes) across concurrent requests.
2. **In-process L1 cache in front of Redis:** Returning the raw cached `dict` lets any caller mutate it in-place, silently corrupting the cache for every subsequent reader in that worker process. Mitigation: deep copy on write + either deep copy on read or a cached deeply frozen `MappingProxyType` snapshot.
3. **SQLAlchemy JSON/JSONB dirty tracking:** Mutating `row.payload["flags"].append("beta")` in-place preserves `id(row.payload)` so the ORM unit-of-work misses the change unless you reassign a copied object or use `MutableDict`/`flag_modified`.
4. **Pydantic v2 immutable request/response models:** `model_copy(update={...}, deep=True)` avoids cross-request leakage when deriving per-call settings from a base template.
5. **Event sourcing & audit diffs:** Writing a path-based aliasing detector (`find_shared_mutable_paths`) in CI catches shallow-copy leaks before they reach production.

### AI & ML Systems (30%)

1. **vLLM / LLM serving request templates:** Sharing a default `SamplingParams` or chat `messages` list across batched requests leaks stop tokens, system prompts, or tool-call history between users.
2. **Zero-copy sharing of model weights & tokenizers:** Inference job specs often combine tiny mutable metadata (batch ID, prompt overrides, temperature) with massive immutable artifacts (NumPy arrays, PyTorch tensors on CPU, tokenizer tables, embedding shards). Custom `__deepcopy__` preserves identity on immutable buffers while isolating per-request metadata.
3. **Hyperparameter sweeps & pipeline DAGs:** Modifying a shared base config dict (`cfg["optimizer"]["lr"] = 1e-4`) across Ray/Hydra/Airflow trials silently corrupts earlier queued runs. Recursive `clone_with_overrides` guarantees trial isolation.
4. **Feature-store online snapshots:** Freezing nested metadata dicts into `MappingProxyType` + `tuple` ensures feature transforms cannot accidentally mutate shared cached feature rows.

## 5. FAANG Interview Traps

1. **The `t[0] += [2]` paradox:**
   ```python
   t = ([1],)
   try:
       t[0] += [2]
   except TypeError:
       pass
   assert t == ([1, 2],)  # Mutated AND raised TypeError!
   ```
   Why? Bytecode executes `list.__iadd__` (mutating the list in place and returning `self`), and *then* tries `STORE_SUBSCR` to assign the result back into tuple slot `0`, which raises `TypeError`.
2. **Default argument retention:** Mutable defaults live on `func.__defaults__` (positional) and `func.__kwdefaults__` (keyword-only), shared across every call until explicitly overridden.
3. **All dict copy idioms are shallow:** `d.copy()`, `dict(d)`, `{**d}`, `d | {}`, and `copy.copy(d)` all share nested mutable objects.
4. **`frozen=True` is shallow immutability:** A frozen dataclass with a `list` or `dict` field is neither deeply immutable nor hashable.
5. **`copy.deepcopy` on objects with custom `__getattr__`:** `copy.deepcopy` probes dunder attributes like `__deepcopy__`, `__getstate__`, and `__setstate__`. A naive `__getattr__` that doesn't raise `AttributeError` for dunders causes infinite recursion.
6. **Uncopyable live resources:** `copy.deepcopy` fails with `TypeError` on `threading.Lock`, sockets, file handles, generators, and compiled frame objects.
7. **`list.sort()` returns `None`:** Mutates in-place (Timsort) and returns `None` explicitly as a design reminder vs. `sorted(xs)` which returns a new list.
8. **`is` vs. `==` and interning:** Small integer caching (`-5` to `256`) and identifier string interning make `is` appear to work in REPL micro-tests and fail unpredictably at runtime.
9. **Mutating a dict/list while iterating over it:** Raises `RuntimeError` for dicts/sets and silently skips elements for lists (`xs.remove(x)` shifts subsequent indices left).
10. **`MappingProxyType` is a live window:** Wrapping `d` in `MappingProxyType(d)` stops writes *through the proxy*, not writes to `d` or to nested mutable lists inside `d`.

## 6. Checkpoint Challenge

Implement the production configuration and L1 cache isolation primitives in `checkpoint.py`, matching all signatures and type annotations exactly:

1. **`SharedBlob(blob_id: str, payload: tuple[float, ...])`**
   - Immutable read-only payload container (`__slots__`). Validate that `blob_id` is a non-empty `str` (else `ValueError`), store `tuple(payload)` defensively so caller-owned lists cannot mutate it.
   - Expose read-only `blob_id` and `payload` properties.
   - Implement `__copy__` and `__deepcopy__(self, memo)` to return `self` (registering `memo[id(self)] = self` in `__deepcopy__`) for zero-copy structural sharing.
   - Implement `__repr__`.

2. **`CyclicGraphNode(name: str, metadata: dict[str, Any] | None = None, neighbors: list[CyclicGraphNode] | None = None)`**
   - Mutable graph node (`__slots__`) avoiding mutable default arguments and creating fresh outer `dict`/`list` containers on construction.
   - Implement `__copy__` as a true shallow copy (new node shell sharing `metadata` and `neighbors` references).
   - Implement `__deepcopy__(self, memo)` registering the new shell in `memo[id(self)]` *before* recursing into `metadata` and `neighbors` so cycles terminate and internal DAG aliasing is preserved.

3. **`freeze_value(value: Any) -> Any`**
   - Recursively convert mutable JSON-like structures into deeply immutable snapshots:
     - `dict` / `MappingProxyType` -> detached `MappingProxyType` with recursively frozen values
     - `list` / `tuple` -> `tuple` of recursively frozen elements
     - `set` / `frozenset` -> `frozenset` of recursively frozen elements
     - `bytearray` -> `bytes`
     - `int`, `float`, `str`, `bytes`, `bool`, `None`, `SharedBlob` -> returned as-is
     - Any other type (including `CyclicGraphNode`) -> raise `TypeError`
   - Track active recursion stack (`in_progress: set[int]`) to raise `ValueError` on cycles while memoizing completed nodes so shared non-cyclic diamond DAGs run in O(V + E) time.

4. **`clone_with_overrides(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]`**
   - Raise `TypeError` if either argument is not a `dict`.
   - Deep-copy both inputs (preserving `SharedBlob` identity and cycle safety), recursively merge nested `dict` entries (non-dict values replace), and never mutate or alias either input.

5. **`find_shared_mutable_paths(left: Any, right: Any) -> list[str]`**
   - Detect every mutable object (`list`, `dict`, `set`, `bytearray`, `CyclicGraphNode`) reachable from `right` whose `id()` is also reachable anywhere inside `left`.
   - Traverse through immutable wrappers (`tuple`, `frozenset`, `MappingProxyType`) without reporting the wrappers themselves or immutable values/`SharedBlob`.
   - Handle cycles cleanly, format paths rooted at `$` (`.key` for identifiers, `[repr(key)]` otherwise, `[idx]` for sequences/sets, `.metadata`/`.neighbors` for `CyclicGraphNode`), and return a sorted `list[str]`.

6. **`IsolatedCache`**
   - `set(key, value)`: deep-copy on write (with strong exception safety) and invalidate any cached read-only view.
   - `get(key, default=None)`: return a deep copy if present, else `default`.
   - `get_readonly(key)`: raise `KeyError` if missing; lazily compute, cache (handling `None` properly!), and return `freeze_value(value)`.
   - `delete(key)`: remove key and cached read-only view if present (idempotent).
   - `__len__` and `__contains__`.

Verify your work with `pytest test_solution.py` (swap the import to `checkpoint` while practicing, then restore `solution` if needed).
