# 1-Month FAANG Python Sprint — Progress Tracker

**Track:** 70% Production Backend Engineering / 30% AI & ML Systems  
**Runtime Target:** CPython 3.12+  
**Review Bar:** Staff / Principal Engineer & FAANG Bar-Raiser

---

## Current Active Topic

- **Status:** In Progress
- **Started:** 2026-12-28
- **Module:** Module 01 — Core Foundations & CPython Execution Model
- **Topic:** Topic 01 — Bytecode, PVM & Variables as Object References
- **Active Checkpoint:** `register_middleware` in `checkpoint.py`

---

## Completed Topics Log

| Date | Module | Topic | Artifact Path | Key Takeaways |
| :--- | :--- | :--- | :--- | :--- |
| _Pending_ | `module-01` | Topic 01 — Bytecode, PVM & Variables as Object References | `module-01/topic-01-bytecode-pvm-references/` | _In progress (`register_middleware` checkpoint)_ |

---

## 9-Module Curriculum Roadmap

1. **Module 01 — Core Foundations & CPython Execution Model**
   - [ ] **Topic 01:** Bytecode, PVM & Variables as Object References *(In Progress)*
   - [ ] **Topic 02:** Mutability, Object Identity (`is` vs `==`) & Interning
   - [ ] **Topic 03:** Shallow vs. Deep Copy & Memory Aliasing
   - [ ] **Topic 04:** Comprehensions, Generator Expressions & Extended Unpacking
2. **Module 02 — Built-in Data Structures & Internal Mechanics**
   - [ ] `list` & `tuple` internals (`PyObject*` arrays, over-allocation, Big-O)
   - [ ] `dict` & `set` internals (compact hash tables, open addressing, collisions)
   - [ ] `str` & `bytes` internals (PEP 393 representation, concatenation traps)
   - [ ] `collections`, `heapq` & `bisect` in production
3. **Module 03 — Functions, Scope & Production Decorators**
   - [ ] LEGB, closures, cell objects & late-binding traps
   - [ ] `functools` (`wraps`, `lru_cache`, `partial`, `singledispatch`)
   - [ ] Production decorators (retry, rate-limit, auth, telemetry)
4. **Module 04 — OOP, Data Model & Clean Interfaces**
   - [ ] Core dunders & Python Data Model protocols
   - [ ] MRO (C3 linearization), descriptors & `__slots__`
   - [ ] `dataclass`, `typing.Protocol` & Pydantic v2 validation
5. **Module 05 — Iterators, Generators, Streaming & Memory Management**
   - [ ] Iterator protocol, `yield` / `yield from` & `itertools`
   - [ ] Context managers (`contextlib`, `AsyncExitStack`)
   - [ ] Reference counting, cyclic GC, `tracemalloc` & `cProfile`
6. **Module 06 — Concurrency, Parallelism & AsyncIO**
   - [ ] The GIL, I/O vs CPU-bound workloads & C-extension GIL release
   - [ ] `asyncio` event loop, `TaskGroup`, `Semaphore` & cancellation
   - [ ] `threading` vs `multiprocessing` (`ThreadPoolExecutor` / `ProcessPoolExecutor`)
7. **Module 07 — Production Backend Engineering**
   - [ ] FastAPI & Django/DRF architecture
   - [ ] Async SQLAlchemy, transactions & N+1 query elimination
   - [ ] Redis, Celery/ARQ, `mypy`, `pytest`, Docker & backend security
8. **Module 08 — AI/ML & Numerical Python**
   - [ ] NumPy vectorization, contiguous buffers, views & strides
   - [ ] Pandas vs Polars tabular pipelines
   - [ ] PyTorch basics (`autograd`, `no_grad`, device memory)
   - [ ] FastAPI model/LLM serving, streaming & dynamic micro-batching
9. **Module 09 — FAANG Interview Readiness**
   - [ ] Pythonic DSA templates & CPython internals traps
   - [ ] Backend LLD (LRU cache, rate limiter, job queue)
   - [ ] AI/ML & RAG system design
