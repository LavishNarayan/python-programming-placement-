# Autonomous 30-Day FAANG Python Sprint (70% Backend · 30% AI/ML)

An automated daily Python study pipeline powered by **GitHub Actions** and the **Google Gemini API (`google-genai`)**. Every evening at **8:00 PM IST (`14:30 UTC`)**, the workflow selects the next incomplete topic from [`curriculum.json`](curriculum.json), generates a Staff / FAANG Bar-Raiser lesson package, compiles and runs `pytest` verification checks, updates [`PROGRESS.md`](PROGRESS.md), and pushes the verified lesson directly to `main`.

---

## Quick Setup (2 Steps)

### Step 1: Add `GEMINI_API_KEY` to GitHub Repository Secrets
1. Generate an API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. In this GitHub repository, navigate to **Settings** → **Secrets and variables** → **Actions** → **New repository secret**:
   - **Name:** `GEMINI_API_KEY`
   - **Secret:** *(paste your Gemini API key)* → click **Add secret**.

### Step 2: Trigger an Immediate Test Run (Optional)
1. Open the **Actions** tab in GitHub and select **Daily FAANG Python Lesson**.
2. Click **Run workflow** → **Run workflow** on branch `main` to immediately generate **Day 1** without waiting for 8:00 PM IST.

---

## Daily Generated Artifacts (`module-XX/topic-YY-<slug>/`)

Each daily run creates a self-contained topic folder containing 5 files:
- `notes.md` — CPython & memory mental model, naive vs. production code, time/space/GIL analysis, Backend + AI/ML production use cases, FAANG interview traps, and checkpoint specification.
- `examples.py` — Runnable Python 3.12+ script comparing naive vs. production-grade patterns.
- `checkpoint.py` — Clean, unsolved practice stub with Python 3.12+ type annotations and `TODO` markers.
- `solution.py` — Staff / Bar-Raiser reference implementation.
- `test_solution.py` — Automated `pytest` suite verifying edge cases and invariants against `solution.py`.

---

## Curriculum Overview (9 Modules · 30 Days)

| Module | Focus Area | Days |
| :--- | :--- | :--- |
| **Module 01** | Core Foundations & CPython Execution Model (Bytecode, PVM, References, Copying, Comprehensions) | Days 1–3 |
| **Module 02** | Built-in Data Structures & Internal Mechanics (`list`/`tuple`/`str`, Hash Tables, `collections`/`heapq`/`bisect`) | Days 4–6 |
| **Module 03** | Functions, Scope & Production Decorators (LEGB, Closures, `functools`, Retry/Rate-Limit/Auth/Telemetry) | Days 7–9 |
| **Module 04** | OOP, Data Model & Clean Interfaces (Dunders, MRO, Descriptors, `__slots__`, `dataclass`, `Protocol`, Pydantic v2) | Days 10–12 |
| **Module 05** | Iterators, Generators, Streaming ETL, Context Managers, GC & Profiling (`tracemalloc`/`cProfile`) | Days 13–15 |
| **Module 06** | Concurrency, Parallelism & AsyncIO (GIL, `asyncio` Event Loop/`TaskGroup`/`Semaphore`, `threading`/`multiprocessing`) | Days 16–18 |
| **Module 07** | Production Backend Engineering (FastAPI, Django/DRF, Async SQLAlchemy/N+1, Redis, Celery/ARQ, `mypy`/`pytest`/Docker/Security) | Days 19–24 |
| **Module 08** | AI/ML & Numerical Python (NumPy Strides, Pandas vs. Polars, PyTorch Autograd, FastAPI/ONNX/vLLM & Micro-batching) | Days 25–28 |
| **Module 09** | FAANG Interview Readiness (Python DSA Templates, Internals Traps, Backend LLD & AI/ML System Design) | Days 29–30 |

---

## DSA Practice Progress

| Date (IST) | Problem | Category | Difficulty | Brute-Force (Time / Space) | Optimal (Time / Space) | Solution & Tests |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-30 | LeetCode 42 — Trapping Rain Water | Arrays / Two Pointers | Hard | `O(n²)` / `O(1)` | `O(n)` / `O(1)` | [`trapping_rain_water.py`](dsa/arrays/trapping_rain_water.py) · [`test_trapping_rain_water.py`](dsa/arrays/test_trapping_rain_water.py) |
