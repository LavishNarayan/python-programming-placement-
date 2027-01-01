# Day 7 (Topic 01) — LEGB Scope Resolution, Closures, Cell Objects & `nonlocal` vs. `global`

## 1. CPython & Memory Mental Model

### Scope Is Decided at Compile Time, Not Run Time

When CPython compiles a function body (`Python/symtable.c`), it builds a **symbol table** and classifies every name **once**, statically. The rule is simple: *if a name is bound anywhere in the function body (assignment, `for` target, `import`, `def`, `class`, `with ... as`, `except ... as`, walrus `:=`, `del`), it is **local for the entire function***. The bytecode opcode is then fixed:

| Classification | Opcode (read / write / delete) | Storage | Relative Speed |
| :--- | :--- | :--- | :--- |
| **L**ocal | `LOAD_FAST` / `STORE_FAST` / `DELETE_FAST` | `f_localsplus[i]` C array slot in the frame | Fastest (array index) |
| **E**nclosing (free / cell var) | `LOAD_DEREF` / `STORE_DEREF` / `DELETE_DEREF` | `PyCellObject` → `ob_ref` | Fast (1 extra pointer hop) |
| **G**lobal | `LOAD_GLOBAL` / `STORE_GLOBAL` | `func.__globals__` dict | Slower (dict lookup; 3.11+ inline-cached by dict version) |
| **B**uilt-in | `LOAD_GLOBAL` (falls through globals → `builtins` dict) | `builtins.__dict__` | Slowest of the four (two dict probes, cached) |
| Unknown / class body / `exec` | `LOAD_NAME` / `STORE_NAME` | `locals()` dict then globals then builtins | Dynamic, slow |

**Lookup speed hierarchy:** `LOAD_FAST` < `LOAD_DEREF` < `LOAD_GLOBAL` (cached) < `LOAD_GLOBAL` (builtin) < `LOAD_NAME`. Python 3.11+ specializes `LOAD_GLOBAL` into `LOAD_GLOBAL_MODULE` / `LOAD_GLOBAL_BUILTIN` using `dk_version` keys-version tags, narrowing the gap, but a local remains fastest because no hashing or version check is needed.

```python
def outer():
    x = 1            # x is a CELL variable of outer (captured by inner)
    def inner():
        return x     # x is a FREE variable of inner -> LOAD_DEREF
    return inner
```

Disassembly (3.12) essentials:

```text
outer:   MAKE_CELL x            # wrap x in a PyCellObject on function entry
         LOAD_CLOSURE x         # push the cell (not its value!)
         BUILD_TUPLE 1
         LOAD_CONST <code inner>
         MAKE_FUNCTION 8 (closure)
inner:   COPY_FREE_VARS 1       # copy closure cells into the new frame
         LOAD_DEREF x
```

### `PyCellObject` & `__closure__` Internals

A **cell** is a tiny heap object (`Include/cellobject.h`) holding exactly one field: `PyObject *ob_ref` (plus the 16-byte object header — 24 bytes total on 64-bit). It exists so that **multiple frames can share one mutable binding** of a variable whose stack frame may already be gone.

- The enclosing function's code object lists captured names in `co_cellvars`; the inner function's code object lists them in `co_freevars`.
- `MAKE_CELL` creates the cell when the outer frame starts (copying in any argument value). `LOAD_CLOSURE` pushes the **cell itself** into a tuple. `MAKE_FUNCTION` with the closure flag stores that tuple in `function.__closure__`.
- Upon each call, `COPY_FREE_VARS` copies the cell pointers from `__closure__` into the new frame's free-variable slots, so `LOAD_DEREF` does `cell->ob_ref`.
- `fn.__closure__[0].cell_contents` reads the current value (raises `ValueError` if the cell is empty, i.e. the variable is not yet bound). `cell_contents` is also writable (3.7+) and deletable.
- Closures capture **variables (cells), not values**. This one fact explains late-binding and `nonlocal`.

```text
outer frame slot 'x' ─┐
                      ▼
              ┌────────────────┐        inner.__closure__ = (cell,)
              │ PyCellObject   │◄────── inner frame free slot 'x'
              │ ob_ref ──► 1   │◄────── sibling closures share the SAME cell
              └────────────────┘
```

### `nonlocal` vs. `global`

| Statement | Effect at compile time | Target namespace | Requirements |
| :--- | :--- | :--- | :--- |
| `global x` | Marks `x` as explicit global → `LOAD/STORE_GLOBAL` | `func.__globals__` (module dict) | None; creates the global on first store |
| `nonlocal x` | Marks `x` as free → `LOAD/STORE_DEREF` | Nearest enclosing **function** scope's cell | `x` must already be bound in an enclosing function scope (else `SyntaxError: no binding for nonlocal 'x' found`); cannot reach module level |

Without either declaration, `x += 1` inside the inner function makes `x` **local** (an augmented assignment is a binding), so the first read raises `UnboundLocalError`.

## 2. Naive vs. Production-Grade Code

### Pattern A: Module-Level Counter vs. Closure State

```python
# Naive: module-global mutable state — shared by every user of the module,
# hostile to tests, and racy without a lock.
_failures = 0
def record_failure() -> int:
    global _failures
    _failures += 1
    return _failures

# Production: private state per instance + explicit lock.
import threading

def make_failure_tripwire(threshold: int):
    count = 0
    lock = threading.Lock()
    def record_failure() -> bool:
        nonlocal count
        with lock:
            count += 1
            return count >= threshold
    return record_failure
```

### Pattern B: Late-Binding Loop Closure Fix

```python
# Naive: every lambda shares ONE cell for `i`; after the loop it holds 2.
handlers = [lambda: i for i in range(3)]      # [2, 2, 2]

# Fix A: bind the value at definition time via a default argument.
handlers = [lambda i=i: i for i in range(3)]  # [0, 1, 2]

# Fix B: factory function creates a fresh cell per call.
def make(i): return lambda: i
handlers = [make(i) for i in range(3)]

# Fix C: functools.partial binds arguments eagerly.
```

### Pattern C: Hot-Loop Global Caching

```python
# Naive: LOAD_GLOBAL + LOAD_ATTR every iteration
def norm_naive(xs):
    return [math.sqrt(x) for x in xs]

# Production: hoist to a local (LOAD_FAST) for CPU-bound inner loops
def norm_fast(xs, _sqrt=math.sqrt):
    return [_sqrt(x) for x in xs]
```

## 3. Time, Space & GIL Impact

- **Time:** `LOAD_FAST` ≈ one array index. `LOAD_DEREF` adds one dereference of the cell. `LOAD_GLOBAL` is a (cached) dict probe; uncached builtin lookups probe two dicts. Differences are tens of nanoseconds — relevant only in tight CPU loops, but hoisting globals/attributes into locals is the classic micro-optimization.
- **Space:** each captured variable costs one 24-byte cell plus one tuple slot in `__closure__` (tuple header 40 B + 8 B per cell on 3.12). A closure also keeps **everything its cells reference** alive.
- **Closure memory-leak risks:**
  1. A cell keeps its referent alive for the closure's lifetime. Capturing a large DataFrame, tensor, or request object "just to read one field" pins it. Capture only the small value you need (`n = len(big)` then close over `n`).
  2. Cycles: a closure stored on an object that it also captures (`self` in a callback stored in `self.handlers`) forms a reference cycle that needs the cyclic GC, delaying release of big buffers.
  3. Unbounded callback registries / `lru_cache` on closures / decorators that keep per-call state in the cell grow without bound.
  4. Exceptions: the `except E as e` name is deleted at block exit precisely to avoid a frame↔traceback cycle; don't capture `e` in a closure that outlives the block.
- **GIL thread-safety of `nonlocal` increments:** `count += 1` compiles to `LOAD_DEREF; LOAD_CONST; BINARY_OP (+=); STORE_DEREF` — **four bytecodes, not one**. The GIL can switch threads between any two bytecodes (eval-breaker checks on backward jumps / calls and the 5 ms switch interval), so two threads can both read `5` and both write `6` → lost update. Single bytecodes like `list.append` are atomic; `x += 1` is **not**. Protect read-modify-write with `threading.Lock`, or use `itertools.count()` / `queue.Queue` / an atomic-by-construction structure. Free-threaded builds (PEP 703, 3.13t+) make unsynchronized sharing even less forgiving.

## 4. Production Backend & AI/ML Use Cases

### Backend Engineering (70%)

- **FastAPI dependency factories:** `def require_scope(scope: str): async def dep(user = Depends(get_user)): ...; return dep` returns a closure parameterized per route (`Depends(require_scope("billing:write"))`). The closure captures `scope` in a cell, yielding distinct, cacheable dependency callables with no globals. Same pattern: per-route rate limiters, per-tenant DB session factories, retry/telemetry decorators (Module 03 Topic 03).
- **Stateful middleware / circuit breakers:** a closure holding `failures`, `opened_at` via `nonlocal` gives encapsulated state without a class; add a `Lock` when the callable runs on a thread pool.
- **Config binding at startup:** factory functions capture validated settings once, avoiding repeated global lookups per request.
- **Logging/metrics context:** closures capturing a bound logger or metric handle keep hot paths free of dict lookups.

### AI & ML Systems (30%)

- **PyTorch forward hooks:** `def make_hook(name, store): def hook(module, inputs, output): store[name] = output.detach(); return hook` then `layer.register_forward_hook(make_hook(n, feats))`. The closure carries the layer name and sink. **Late-binding trap:** registering hooks in a loop with a bare `lambda` captures the loop variable, so all hooks write to the last layer's name — use a factory or default-argument binding. **`.detach()`** (or `.item()`/`.cpu()`) is mandatory: storing the raw output in a captured dict retains the autograd graph and all intermediate activations across iterations → GPU OOM.
- **Learning-rate / warmup schedules and metric accumulators** as closures (`make_ema(decay)`), and `functools.partial`-style collate functions capturing tokenizer and max length for `DataLoader` workers (closures don't pickle under `spawn`; prefer `partial` of a top-level function or a callable class for multiprocessing).
- **Streaming drift / anomaly monitors** over model-output statistics or latency with O(1) rolling state (the checkpoint).

## 5. FAANG Interview Traps

1. **Unreachable-branch `UnboundLocalError`:** scope is static, so an assignment that can never execute still makes the name local.
   ```python
   x = 10
   def f():
       print(x)        # UnboundLocalError: cannot access local variable 'x'
       if False:
           x = 1       # never runs, but 'x' is local for the WHOLE function
   ```
   The same happens with `x += 1` on a global without a `global` declaration, or `del x` later in the body.
2. **Late-binding loop closures:** `[lambda: i for i in range(3)]` → `[2, 2, 2]`. Closures capture the *variable*, evaluated at call time. Fix with default args, factories, or `partial`. (PEP 709 inlines comprehensions in 3.12 but the captured `i` still becomes a shared cell.)
3. **Autograd graph retention via captured state:** appending `loss` (a tensor with `grad_fn`) to a list held in a closure/hook keeps the entire graph alive every step. Store `loss.item()` or `.detach()`.
4. **Mutate vs. rebind:** `nonlocal`/`global` is needed only to **rebind** a name. Mutating the object it refers to needs no declaration:
   ```python
   def outer():
       items, total = [], 0
       def add(v):
           items.append(v)      # mutation — works without nonlocal
           total += v           # rebinding — UnboundLocalError without nonlocal
   ```
   Corollary: `nonlocal` cannot skip to module scope, and a cell is shared by *all* closures created in the same outer call (two inner functions mutate the same variable), but **not** across separate outer calls.
5. **`__closure__` is read-only but cells are writable:** `fn.__closure__ = ...` raises `AttributeError`, while `cell.cell_contents = v` succeeds — useful for tests, dangerous in production.
6. **Class bodies don't create enclosing scopes:** methods cannot see names defined in the class body; a comprehension inside a class body evaluates only its outermost iterable in class scope.

## 6. Checkpoint Challenge

Implement `make_drift_detector` in [`checkpoint.py`](checkpoint.py) using only the Python 3.12+ standard library and **closure state** (no classes, no module globals):

```python
def make_drift_detector(
    *,
    window_size: int,
    threshold_multiplier: float = 2.0,
) -> Callable[[float], tuple[bool, float]]: ...
```

### Specification

1. **Validation (raised at factory call time, not first use):**
   - `window_size` must be an `int` (not `bool`) `>= 1`, otherwise `ValueError`.
   - `threshold_multiplier` must be a finite number `> 0`, otherwise `ValueError`.
2. **Returned callable `detect(value: float) -> tuple[bool, float]`** returns `(is_anomaly, rolling_mean)`:
   - `rolling_mean` is the mean of the window **after** `value` has been added (and the oldest value evicted, if the window was full). During warmup it is the mean of all values seen so far.
   - **Warmup:** while fewer than `window_size` values had been observed *before* this call, `is_anomaly` is `False`.
   - **Anomaly check uses the *prior* rolling mean** (the mean of the full window *before* adding `value`): `is_anomaly = value > threshold_multiplier * prior_mean`. The new value must never dilute its own baseline.
3. **O(1) per call:** maintain a running sum (and a bounded `collections.deque`) updated incrementally on insert/evict — never `sum(window)` per call.
4. **Isolation:** each factory call owns independent state; two detectors never share windows or sums.
5. Use `nonlocal` for any rebinding of closure variables.

Run the verification suite locally with:

```bash
pytest module-03/topic-01-legb-closures-scope/test_checkpoint.py
```
