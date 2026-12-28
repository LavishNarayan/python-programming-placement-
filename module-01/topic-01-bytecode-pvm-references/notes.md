# Day 1 — Bytecode, PVM & Variables as Object References

## 1. CPython & Memory Mental Model

When Python executes a module or function, CPython does **not** interpret raw source text line by line. It runs a compilation pipeline into bytecode executed by the Python Virtual Machine (PVM):

```text
Source (.py)
  -> Tokenizer & PEG Parser (Python 3.9+)
  -> AST (Abstract Syntax Tree)
  -> CFG & Compiler (constant folding, scope analysis)
  -> PyCodeObject (co_code, co_consts, co_names, co_varnames, co_freevars, co_cellvars)
  -> PVM Evaluation Loop (_PyEval_EvalFrameDefault in ceval.c)
```

### What Actually Lives Inside a `PyCodeObject` and Frame

CPython uses a **stack-based virtual machine**. Each function invocation creates a lightweight execution frame (`_PyInterpreterFrame` in Python 3.12, heap-allocated lazily only when Python code inspects it via `sys._getframe()` or tracebacks). The frame holds:

- **Value stack**: An array of `PyObject *` pointers (never raw unboxed ints or inline structs).
- **Fast locals array**: Fixed-size pointer array indexed by integer offsets stored in `co_varnames`. Local reads use `LOAD_FAST` (O(1) array indexing).
- **Constants tuple (`co_consts`)**: Immutable literals folded at compile time (numbers, strings, `None`, constant tuples, nested code objects for inner `def`/`lambda`).
- **Names tuple (`co_names`)**: Strings used for global/builtin/attribute lookups (`LOAD_GLOBAL`, `LOAD_ATTR`).
- **Closure cells (`co_cellvars` / `co_freevars`)**: Indirect `PyCellObject` boxes shared between an enclosing frame and inner closures (`LOAD_DEREF` / `STORE_DEREF`).
- **Zero-cost exception table (`co_exceptiontable`)**: Added in 3.11+, replaces dynamic block-stack pushes for `try`/`except` with bytecode-offset range lookups.

### Python 3.12 Interpreter Enhancements

- **PEP 659 Specializing Adaptive Interpreter**: Hot bytecodes rewrite themselves at runtime into inline-cached forms (hidden `CACHE` entries after instructions, viewable via `dis.dis(..., show_caches=True)`). `LOAD_GLOBAL` specializes to `LOAD_GLOBAL_MODULE` / `LOAD_GLOBAL_BUILTIN` using dict version keys; `BINARY_OP` specializes to float/int/str fast paths.
- **PEP 683 Immortal Objects**: Core singletons (`None`, `True`, `False`, small ints `-5..256`, interned strings) carry a sentinel refcount that CPython never mutates on `Py_INCREF`/`Py_DECREF`, eliminating CPU cache-line bouncing in multi-threaded/sub-interpreter workloads.
- **PEP 709 Inlined Comprehensions**: List, dict, and set comprehensions compile directly into the enclosing function's frame instead of spawning a nested code object and frame (`LOAD_FAST_AND_CLEAR` saves/restores any shadowed local variable).

### Variables Are Names Bound to Object References

In CPython, there are **no typed memory boxes** like C's `int x = 5;`. Every variable is simply a label (either a slot index in the fast-locals array or a key in a namespace `dict`) pointing to a heap-allocated `PyObject`:

```text
a = [1, 2, 3]
b = a

  name 'a' ──┐
             ├──> PyListObject @ 0x7f1a...  (ob_refcnt = 2, ob_type = list)
  name 'b' ──┘      [ptr -> 1, ptr -> 2, ptr -> 3]
```

Key consequences:

1. **Assignment never copies data**: `b = a` only copies an 8-byte pointer and increments `ob_refcnt`.
2. **Identity (`is`) vs. Equality (`==`)**: `a is b` compares memory addresses (`id(a) == id(b)`) in O(1). `a == b` calls `__eq__`, which compares values and can be arbitrary cost.
3. **Pass-by-object-reference (call-by-sharing)**: Function arguments bind parameter names to the caller's exact `PyObject *` pointers. Mutating the object inside the callee is visible to the caller; *rebinding* the parameter name only updates the callee's fast-local slot.
4. **Mutation vs. Rebinding (`+=`)**: `x += y` emits `BINARY_OP +=` (`__iadd__`). On mutable types (`list`, `dict`, `bytearray`), it mutates in place and preserves `id(x)`. On immutable types (`int`, `str`, `tuple`), it allocates a new object and rebinds the name `x`.

---

## 2. Naive vs. Production-Grade Code

### A. Global Lookups & Hidden Aliasing (Naive)

```python
SCALE = 1.5
DEFAULT_META = {"retries": 0, "tags": []}

def build_naive_batch(values: list[float], extra: dict[str, object] = DEFAULT_META) -> list[dict[str, object]]:
    results = []
    for v in values:
        # Trap 1: LOAD_GLOBAL for SCALE on every iteration (older Pythons / unspecialized paths)
        # Trap 2: Shared mutable reference to DEFAULT_META across every record & call!
        extra["tags"].append("seen")
        results.append({"scaled": v * SCALE, "meta": extra})
    return results
```

Every returned dict points to the **same** `extra` dict and `tags` list. Mutating `results[0]["meta"]["retries"]` silently corrupts `results[1]`, `DEFAULT_META`, and future calls.

### B. Local Binding & Isolated State (Production-Grade)

```python
SCALE = 1.5

def build_safe_batch(
    values: list[float],
    *,
    scale: float = SCALE,
    base_tags: tuple[str, ...] = ("seen",),
) -> list[dict[str, object]]:
    # Local name binding uses O(1) LOAD_FAST slots and immutable defaults
    results: list[dict[str, object]] = []
    append = results.append  # Avoid repeated LOAD_ATTR in ultra-hot loops
    for v in values:
        append({"scaled": v * scale, "meta": {"retries": 0, "tags": list(base_tags)}})
    return results
```

Each record receives a fresh `meta` dict and `tags` list; `base_tags` is an immutable `tuple`; `scale` and `append` reside in fast locals.

### C. Inspecting Bytecode Directly with `dis`

```python
import dis

dis.dis(build_safe_batch)
# Look for LOAD_FAST / LOAD_FAST_CHECK vs. LOAD_GLOBAL / LOAD_DEREF
```

Notice how `for v in values` binds `v` with `STORE_FAST` and reads with `LOAD_FAST`. In Python 3.12, `STORE_FAST` / `LOAD_FAST` operate directly on the frame's C pointer array with zero hash-table lookup.

---

## 3. Time, Space & GIL Impact

| Operation | Time Complexity | Memory / Overhead | Bytecode / PVM Detail |
|---|---|---|---|
| Variable rebind (`b = a`) | O(1) | 8 bytes (pointer slot) | `LOAD_FAST` + `STORE_FAST`; refcount bump unless immortal |
| `a is b` | O(1) | 0 bytes | `IS_OP` (single C pointer compare) |
| `a == b` | O(1) to O(n) | Depends on `__eq__` | `COMPARE_OP` -> C slot or Python dunder dispatch |
| `LOAD_FAST` | O(1) | 0 bytes | Direct array index into frame locals |
| `LOAD_GLOBAL` | O(1) amortized (3.12) | Inline cache entry | Specialized module/builtin dict lookup |
| `LOAD_DEREF` | O(1) | 1 extra pointer hop | Reads `cell->ob_ref` for closure variables |
| Shallow copy (`list.copy`) | O(n) | 8n bytes + container header | Copies `PyObject *` array; children remain aliased |
| Deep copy (`copy.deepcopy`) | O(V + E) | Full subgraph duplication | Graph traversal with `memo` dict keyed by `id()` |

### Memory Overhead Reality (64-bit CPython 3.12)

- Every `PyObject` starts with a 16-byte header (`ob_refcnt`: 8 bytes, `ob_type`: 8 bytes).
- An empty `int` is ~28 bytes; an empty `list` is 56 bytes plus an over-allocated pointer buffer (~12.5% headroom when growing via amortized O(1) `append`).
- `sys.getsizeof(obj)` is **shallow only**! It measures the container header and its pointer table, never the referenced child objects. True memory footprint requires a graph traversal deduplicated by `id(obj)` to avoid double-counting aliased objects and hanging on cycles.

### GIL & Atomicity Implications

- The GIL serializes bytecode execution across threads in standard CPython 3.12 builds (while Python 3.12 introduced **PEP 684 per-interpreter GIL** for isolated sub-interpreters).
- **Single-line Python statements are NOT atomic.** Even `counter += 1` compiles to `LOAD_GLOBAL` -> `LOAD_CONST` -> `BINARY_OP +=` -> `STORE_GLOBAL`. A thread switch can occur between bytecode boundaries (controlled by `sys.getswitchinterval()`, default 5 ms), producing lost updates unless guarded by `threading.Lock`.
- CPython refcount mutations (`ob_refcnt++` / `--`) are protected by the GIL; PEP 683 immortal objects prepare CPython for lower contention under sub-interpreters and free-threaded builds.

---

## 4. Production Backend & AI/ML Use Cases

### Backend Engineering (FastAPI, SQLAlchemy, Redis, Celery/ARQ)

- **Cross-request state leakage**: Sharing a module-level config dict (`BASE_HEADERS = {"x-env": "prod", "scopes": []}`) across FastAPI handlers causes User A's request to mutate User B's authorization scopes. Always isolate mutable branches with explicit cloning or immutable Pydantic models (`model_config = ConfigDict(frozen=True)`).
- **ORM & identity maps**: SQLAlchemy's `Session` identity map tracks loaded rows by primary key and returns the **same** Python object reference for duplicate queries in a session. Mutating an attribute updates the shared object in memory and marks it dirty for the next `flush()`.
- **Worker serialization boundaries**: In-process async tasks (`asyncio.create_task`) pass live object references (zero serialization cost, high aliasing risk), whereas Redis/Celery/ARQ serialize payloads across process boundaries (implicit deep copy + schema contract). Never mutate a payload dict after handing it to a background task or batch queue.
- **Exception frame pinning**: Storing caught exceptions (`saved_errors.append(exc)`) holds `exc.__traceback__`, which links every `tb_frame` and all local `PyObject *` references alive—a notorious source of silent memory leaks in high-throughput APIs and async workers.

### AI & ML Systems (PyTorch, NumPy, ONNX, vLLM)

- **Thin Python reference wrappers over C++/CUDA storage**: A NumPy `ndarray` slice or PyTorch `tensor.view()` / `tensor.detach()` creates a new lightweight Python header pointing to the **same underlying buffer**. In-place operations (`x += 1`, `tensor.add_()`) mutate aliased views silently and can trigger autograd version-counter errors or corrupt training gradients.
- **VRAM leaks via Python references**: Leaving a PyTorch tensor bound in a closure cell, module-level cache, or retained exception traceback keeps `ob_refcnt > 0`, preventing the CUDA caching allocator from reclaiming gigabytes of GPU memory even after a request finishes.
- **Zero-copy config sharing & isolation**: Sharing read-only frozen tokenizers, vocabulary lookup dicts, and model hyperparams via structural sharing avoids expensive `copy.deepcopy` on multi-hundred-MB dicts while still isolating per-request mutable sampling options in vLLM/inference servers.
- **Hot Python pre/post-processing loops**: Inside custom BPE tokenizers or beam-search scoring loops, binding globals/methods to fast locals (`LOAD_FAST`) and avoiding unnecessary temporary object allocations measurably trims CPU latency between GPU kernel launches.

---

## 5. FAANG Interview Traps

1. **Augmented assignment on a tuple containing a list**:
   ```python
   t = ([1, 2], 3)
   t[0] += [4]  # Raises TypeError: 'tuple' object does not support item assignment
   # YET t[0] IS NOW [1, 2, 4]!
   ```
   Why? Bytecode runs `BINARY_SUBSCR` -> `LOAD_CONST` -> `BINARY_OP +=` (mutates the list in place and returns the same list pointer) -> `STORE_SUBSCR` (fails because `tuple` forbids item assignment).

2. **Small-int caching & constant folding (`is` trap)**:
   `a = 256; b = 256; a is b` is always `True` (CPython pre-allocates `-5..256`). For `257`, two literals inside the same code object can share a `co_consts` entry (`True`), while `int("257") is int("257")` is `False`. Never use `is` for value comparison except singletons (`is None`, `is True`, `is False`).

3. **Row aliasing in 2D lists**:
   `grid = [[0] * 3] * 3` creates **one** inner list and stores three pointers to it. `grid[0][0] = 9` mutates every row. Always use `[[0] * 3 for _ in range(3)]`.

4. **`x = x + [1]` vs. `x += [1]`**:
   `x + [1]` allocates a new list and rebinds `x` (aliases keep the old list). `x += [1]` mutates in place (aliases see `[1]`).

5. **Mutable default arguments**:
   Defaults are evaluated **once** when `def` executes and stored in `func.__defaults__` (a tuple holding persistent object pointers). Every call omitting that arg receives the exact same mutable object.

6. **Late-binding closures**:
   `funcs = [lambda: i for i in range(3)]` stores three functions whose `LOAD_DEREF` references the **same** cell variable `i`. All three return `2`. Fix via default binding `lambda i=i: i` or a factory function.

7. **`NaN` identity vs. equality**:
   `x = float("nan")`: `x == x` is `False`, yet `[x] == [x]` is `True` because CPython container equality checks pointer identity (`a is b`) before calling `__eq__`!

8. **Shallow `sys.getsizeof` & cycle double-counting**:
   Calling `sys.getsizeof(d)` misses all key/value sizes; writing a naive recursive sizer double-counts shared objects and raises `RecursionError` on cycles.

9. **Deepcopying cyclic tuples**:
   A tuple is immutable, yet `a = []; t = (a,); a.append(t)` creates a cycle passing through a tuple. A naive recursive clone hits infinite recursion unless it registers mutable containers in `memo` before recursing and re-checks `memo` after cloning tuple elements.

---

## 6. Checkpoint Challenge

Implement the five public symbols in `checkpoint.py` using only the Python 3.12 standard library (matching `solution.py`'s exact signatures):

1. **`BytecodeProfile` (frozen slotted dataclass)**
   Fields: `name: str`, `opname_counts: dict[str, int]`, `load_fast_count: int`, `load_global_count: int`, `load_deref_count: int`, `store_fast_count: int`, `uses_mutable_defaults: bool`, `freevars: tuple[str, ...]`, `varnames: tuple[str, ...]`.

2. **`profile_callable_bytecode(func: Callable[..., Any]) -> BytecodeProfile`**
   - Validate `func` is callable and exposes Python `__code__` (unwrap `functools.wraps` chains and handle bound methods / callable instances; raise `TypeError` for C builtins or non-callables).
   - Inspect `dis.get_instructions(code)` (own code object frame only).
   - Count `LOAD_FAST` / `LOAD_FAST_CHECK` / `LOAD_FAST_AND_CLEAR` into `load_fast_count`, `LOAD_GLOBAL` into `load_global_count`, `LOAD_DEREF` / `LOAD_CLASSDEREF` into `load_deref_count`, `STORE_FAST` into `store_fast_count`, and return sorted `opname_counts`.
   - Detect `uses_mutable_defaults` across both `__defaults__` and `__kwdefaults__`, including nested mutable containers (`list`, `dict`, `set`, `bytearray`) hidden inside default tuples.

3. **`deep_unique_sizeof(obj: object, *, include_types: bool = False) -> int`**
   - Sum `sys.getsizeof` for every **unique** object reachable from `obj` (deduplicate by `id(obj)` so cycles terminate and shared objects are counted once).
   - Treat `str`, `bytes`, `bytearray`, `memoryview`, and `range` as leaves (do not iterate `str` characters or `range(10**9)`).
   - Traverse mappings (keys + values), iterables (`list`, `tuple`, `set`, `frozenset`, `deque`), `__dict__` attributes, and `__slots__` across the MRO.
   - If `include_types=True`, also include each traversed object's `type(obj)` node size without exploding into class module dicts.

4. **`find_shared_mutable_paths(root: object) -> dict[int, list[str]]`**
   - Traverse `root` and record all access paths to mutable containers (`list`, `dict`, `set`, `bytearray`, `deque`) using deterministic path notation (`"$"`, `"$[0]"`, `"$['key']"`, `"$.attr"`).
   - Recurse into `tuple` and `__dict__` instances to catch shared mutables nested inside immutable wrappers.
   - Stop recursion on already-visited mutable containers while still recording the duplicate/cyclic path.
   - Return `{id(obj): sorted_paths}` containing **only** mutable containers reachable via 2 or more paths.

5. **`safe_clone_with_sharing[T](obj: T, *, share_immutable: bool = True, max_depth: int = 64) -> T`**
   - Validate `max_depth >= 0` (else `ValueError`) and raise `RecursionError` if traversal exceeds `max_depth`.
   - Clone mutable containers (`list`, `dict`, `set`, `bytearray`, `deque` preserving `maxlen`) while preserving internal graph topology (shared mutables stay shared in the clone, disconnected from the original) and handling cyclic graphs—including cycles passing through tuples.
   - When `share_immutable=True`, preserve exact object identity (`is`) for immutable leaves (`int`, `float`, `str`, `bytes`, `None`, `range`, `frozenset`) and tuples whose elements are all unchanged.
   - When `share_immutable=False`, rebuild tuples, frozensets, and mutable containers into fresh objects.
