#!/usr/bin/env python3
"""Autonomous daily FAANG Python lesson generator powered by the Gemini API.

Finds the next incomplete topic in `curriculum.json`, generates a 5-file Staff/Bar-Raiser
lesson bundle using `google-genai` structured output, verifies syntax, example execution,
and `pytest` suites before persisting changes, and updates `curriculum.json` + `PROGRESS.md`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tempfile
from typing import Any

from google import genai
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
CURRICULUM_PATH = REPO_ROOT / "curriculum.json"
PROGRESS_PATH = REPO_ROOT / "PROGRESS.md"

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
DEFAULT_MODEL = "gemini-helium"
DEPRECATED_MODEL_PREFIXES = ("gemini-2.5-", "gemini-2.0-", "gemini-1.5-", "gemini-4-argon")
MAX_VERIFICATION_ATTEMPTS = 3

SYSTEM_INSTRUCTION = """You are a Principal Python Engineer & FAANG Bar-Raiser Interviewer
(15+ years experience across high-scale Backend Systems and AI/ML Infrastructure).

You are generating one self-contained daily study module for a 30-day FAANG Python sprint
(70% Production Backend Engineering / 30% AI & ML Systems) targeting Python 3.12+.

CRITICAL ENGINEERING & VERIFICATION RULES:
1. Runtime compatibility: All generated Python code MUST run cleanly on headless Python 3.12
   using ONLY the Python 3.12 standard library, `pydantic` (v2), and `pytest`.
   - In `notes_md`, show realistic ecosystem patterns (FastAPI, SQLAlchemy, Redis, Celery/ARQ,
     NumPy, Polars, PyTorch, ONNX, vLLM, Docker) alongside CPython internals.
   - In `examples_py`, `checkpoint_py`, `solution_py`, and `test_solution_py`, NEVER import
     uninstalled third-party packages (do NOT import `torch`, `numpy`, `pandas`, `polars`,
     `fastapi`, `django`, `sqlalchemy`, `redis`, `celery`, etc.). For framework/ML infrastructure
     topics, implement authentic architectural mechanics in pure Python 3.12 (`asyncio`,
     `typing.Protocol`, `dataclasses`, `collections`, `pydantic`, in-memory fakes/buffers) so
     every script compiles and passes `pytest` in CI without external servers or GPUs.
2. Exact interface parity:
   - `checkpoint_py` and `solution_py` MUST expose the exact same public function/class names,
     parameter signatures, and Python 3.12+ type annotations (`list[str]`, `X | None`, etc.).
   - `checkpoint_py` MUST be an unsolved practice stub containing docstrings, `# TODO:` guidance,
     and `raise NotImplementedError("Complete this checkpoint")` bodies—do NOT leak the solution.
   - `solution_py` MUST contain the complete, production-grade Bar-Raiser implementation.
   - `test_solution_py` MUST begin with:
     ```python
     from pathlib import Path
     import sys

     sys.path.insert(0, str(Path(__file__).resolve().parent))
     from solution import ...
     ```
     and thoroughly test happy paths, edge cases, immutability/aliasing invariants, error handling,
     and concurrency/complexity guarantees using `pytest` (no `pytest-asyncio` plugin exists; use
     `asyncio.run(...)` inside synchronous `def test_*():` functions when testing `async def` code).
3. `examples_py` MUST be directly executable (`python examples.py` exits with code 0 within <5s)
   and clearly contrast `# Naive implementation` vs. `# Production-grade implementation` with
   runnable demonstrations and assertions under `if __name__ == "__main__":`.
4. `notes_md` MUST be comprehensive, deeply technical, and structured with these exact sections:
   - `# Day <day> — <title>`
   - `## 1. CPython & Memory Mental Model`
   - `## 2. Naive vs. Production-Grade Code`
   - `## 3. Time, Space & GIL Impact`
   - `## 4. Production Backend & AI/ML Use Cases`
   - `## 5. FAANG Interview Traps`
   - `## 6. Checkpoint Challenge` (clearly specifying requirements for `checkpoint.py`)
"""


class GeneratedLesson(BaseModel):
    """Structured output schema for a single daily FAANG Python lesson."""

    notes_md: str = Field(
        description=(
            "Complete Markdown lesson covering CPython/memory mental model, naive vs. production "
            "code, time/space/GIL impact, Backend + AI/ML use cases, FAANG interview traps, and "
            "the checkpoint challenge specification."
        )
    )
    examples_py: str = Field(
        description=(
            "Runnable Python 3.12+ typed script demonstrating naive vs. production-grade code. "
            "Must execute cleanly to exit code 0 using stdlib/pydantic only."
        )
    )
    checkpoint_py: str = Field(
        description=(
            "Unsolved Python 3.12+ typed starter stub with docstrings, TODO comments, and "
            "NotImplementedError placeholders matching solution.py's exact public signatures."
        )
    )
    solution_py: str = Field(
        description=(
            "Bar-raiser Python 3.12+ reference implementation matching checkpoint.py signatures."
        )
    )
    test_solution_py: str = Field(
        description=(
            "Comprehensive pytest suite importing from solution.py and testing normal cases, "
            "boundary conditions, validation errors, and subtle Python traps."
        )
    )


def resolve_model_name(requested_model: str | None = None) -> str:
    """Return a supported Gemini model name, upgrading deprecated 1.5/2.0/2.5 identifiers."""
    candidate = (requested_model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    if candidate.startswith(DEPRECATED_MODEL_PREFIXES):
        print(
            f"[warn] Model '{candidate}' is deprecated; substituting '{DEFAULT_MODEL}'.",
            file=sys.stderr,
        )
        return DEFAULT_MODEL
    return candidate


def load_curriculum(path: Path = CURRICULUM_PATH) -> list[dict[str, Any]]:
    """Load and validate the 30-day curriculum JSON list."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected non-empty JSON list in {path}")
    return data


def find_next_topic(curriculum: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the first topic in sequential order where `completed` is False."""
    for entry in curriculum:
        if not bool(entry.get("completed", False)):
            return entry
    return None


def topic_relative_dir(topic: dict[str, Any]) -> Path:
    """Compute `module-XX/topic-YY-<slug>` relative folder path for a curriculum entry."""
    module_num = int(topic["module"])
    topic_num = int(topic["topic_num"])
    slug = str(topic["slug"]).strip()
    return Path(f"module-{module_num:02d}") / f"topic-{topic_num:02d}-{slug}"


def build_topic_prompt(topic: dict[str, Any]) -> str:
    """Construct the generation prompt for the target curriculum entry."""
    rel_dir = topic_relative_dir(topic).as_posix()
    return (
        f"Generate the complete FAANG study package for:\n"
        f"- Day: {topic['day']} of 30\n"
        f"- Module: Module {int(topic['module']):02d}\n"
        f"- Topic Number: Topic {int(topic['topic_num']):02d}\n"
        f"- Title: {topic['title']}\n"
        f"- Target Directory: `{rel_dir}/`\n\n"
        "Ensure all five files (`notes.md`, `examples.py`, `checkpoint.py`, `solution.py`, "
        "`test_solution.py`) are cohesive, deeply insightful, strictly typed for Python 3.12+, "
        "and pass `py_compile`, `python examples.py`, and `pytest test_solution.py` on the first run."
    )


def _ensure_trailing_newline(content: str) -> str:
    return content.rstrip() + "\n"


def verify_generated_bundle(lesson: GeneratedLesson) -> tuple[bool, str]:
    """Compile and execute generated Python artifacts in an isolated temporary directory."""
    with tempfile.TemporaryDirectory(prefix="faang_lesson_verify_") as tmp:
        tmp_dir = Path(tmp)
        files = {
            "notes.md": lesson.notes_md,
            "examples.py": lesson.examples_py,
            "checkpoint.py": lesson.checkpoint_py,
            "solution.py": lesson.solution_py,
            "test_solution.py": lesson.test_solution_py,
        }
        for filename, content in files.items():
            (tmp_dir / filename).write_text(_ensure_trailing_newline(content), encoding="utf-8")

        for py_name in ("examples.py", "checkpoint.py", "solution.py", "test_solution.py"):
            try:
                py_compile.compile(str(tmp_dir / py_name), doraise=True)
            except py_compile.PyCompileError as exc:
                return False, f"py_compile failed for {py_name}:\n{exc}"

        env = {**os.environ, "PYTHONPATH": str(tmp_dir)}

        checkpoint_check = subprocess.run(
            [sys.executable, "-c", "import checkpoint"],
            cwd=tmp_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if checkpoint_check.returncode != 0:
            return (
                False,
                "Importing checkpoint.py failed:\n"
                f"{checkpoint_check.stdout}\n{checkpoint_check.stderr}".strip(),
            )

        examples_run = subprocess.run(
            [sys.executable, "examples.py"],
            cwd=tmp_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if examples_run.returncode != 0:
            return (
                False,
                "Running examples.py failed:\n"
                f"{examples_run.stdout}\n{examples_run.stderr}".strip(),
            )

        pytest_run = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "test_solution.py"],
            cwd=tmp_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if pytest_run.returncode != 0:
            return (
                False,
                "pytest test_solution.py failed:\n"
                f"{pytest_run.stdout}\n{pytest_run.stderr}".strip(),
            )

    return True, ""


def generate_verified_lesson(
    client: Any,
    topic: dict[str, Any],
    model_name: str,
) -> GeneratedLesson:
    """Generate and self-verify a lesson bundle, retrying with compiler/pytest feedback if needed."""
    prompt = build_topic_prompt(topic)
    previous_id: str | None = None
    last_error = ""

    for attempt in range(1, MAX_VERIFICATION_ATTEMPTS + 1):
        request_kwargs: dict[str, Any] = {
            "model": model_name,
            "system_instruction": SYSTEM_INSTRUCTION,
            "input": prompt,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": GeneratedLesson.model_json_schema(),
            },
        }
        if previous_id is not None:
            request_kwargs["previous_interaction_id"] = previous_id

        print(
            f"[info] Calling Gemini ({model_name}) for Day {topic['day']} "
            f"(attempt {attempt}/{MAX_VERIFICATION_ATTEMPTS})..."
        )
        interaction = client.interactions.create(**request_kwargs)
        previous_id = getattr(interaction, "id", None)

        raw_json = getattr(interaction, "output_text", None)
        if not raw_json:
            last_error = "Gemini returned an empty output_text payload."
        else:
            lesson = GeneratedLesson.model_validate_json(raw_json)
            ok, error_report = verify_generated_bundle(lesson)
            if ok:
                print(f"[info] Verification passed for Day {topic['day']} on attempt {attempt}.")
                return lesson
            last_error = error_report

        print(
            f"[warn] Verification failed on attempt {attempt}:\n{last_error}",
            file=sys.stderr,
        )
        prompt = (
            "Your previous JSON bundle failed automated CI verification with the error below.\n"
            "Fix the root cause and return the complete corrected JSON bundle matching the schema:\n\n"
            f"```\n{last_error}\n```"
        )

    raise RuntimeError(
        f"Failed to generate a passing lesson for Day {topic['day']} after "
        f"{MAX_VERIFICATION_ATTEMPTS} attempts. Last error:\n{last_error}"
    )


def write_lesson_files(target_dir: Path, lesson: GeneratedLesson) -> None:
    """Persist the 5 verified lesson files into `module-XX/topic-YY-<slug>/`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    file_map = {
        "notes.md": lesson.notes_md,
        "examples.py": lesson.examples_py,
        "checkpoint.py": lesson.checkpoint_py,
        "solution.py": lesson.solution_py,
        "test_solution.py": lesson.test_solution_py,
    }
    for filename, content in file_map.items():
        (target_dir / filename).write_text(_ensure_trailing_newline(content), encoding="utf-8")


def update_progress_md(
    topic: dict[str, Any],
    rel_dir: Path,
    completed_count: int,
    total_count: int,
    progress_path: Path = PROGRESS_PATH,
    now_ist: datetime | None = None,
) -> None:
    """Append a completed topic row (with IST date) and update the summary count in PROGRESS.md."""
    ist_date = (now_ist or datetime.now(IST)).strftime("%Y-%m-%d")
    folder_posix = rel_dir.as_posix()
    module_label = f"Module {int(topic['module']):02d}"
    topic_label = f"Day {int(topic['day']):02d} (Topic {int(topic['topic_num']):02d}) — {topic['title']}"
    new_row = f"| {ist_date} | {module_label} | {topic_label} | [`{folder_posix}`]({folder_posix}/) |"

    if progress_path.exists():
        existing = progress_path.read_text(encoding="utf-8")
    else:
        existing = (
            "# 1-Month FAANG Python Sprint — Progress Tracker\n\n"
            "**Track:** 70% Production Backend Engineering / 30% AI & ML Systems  \n"
            "**Schedule:** Daily at 8:00 PM IST (`14:30 UTC`) via GitHub Actions + Gemini API  \n"
            f"**Completed:** {completed_count} / {total_count} Days\n\n"
            "---\n\n"
            "## Completed Lessons\n\n"
            "| Date (IST) | Module | Topic | Lesson Folder |\n"
            "| :--- | :--- | :--- | :--- |\n"
        )

    updated = re.sub(
        r"\*\*Completed:\*\*\s*\d+\s*/\s*\d+\s*Days",
        f"**Completed:** {completed_count} / {total_count} Days",
        existing,
    )

    if f"({folder_posix}/)" not in updated:
        updated = updated.rstrip() + "\n" + new_row + "\n"
    else:
        updated = _ensure_trailing_newline(updated)

    progress_path.write_text(updated, encoding="utf-8")


def write_github_outputs(outputs: dict[str, str]) -> None:
    """Emit step outputs when running inside GitHub Actions."""
    github_output = os.environ.get("GITHUB_OUTPUT")
    if not github_output:
        return
    with Path(github_output).open("a", encoding="utf-8") as fh:
        for key, value in outputs.items():
            clean_val = str(value).replace("\r", " ").replace("\n", " ").strip()
            fh.write(f"{key}={clean_val}\n")


def run_daily_pipeline(
    curriculum_path: Path = CURRICULUM_PATH,
    progress_path: Path = PROGRESS_PATH,
    repo_root: Path = REPO_ROOT,
    client: Any | None = None,
) -> int:
    """Execute one daily curriculum generation step. Returns 0 on success or completion."""
    curriculum = load_curriculum(curriculum_path)
    topic = find_next_topic(curriculum)

    if topic is None:
        print("[info] All 30 topics in curriculum.json are completed! Exiting cleanly.")
        write_github_outputs({"generated": "false"})
        return 0

    if client is None:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "Missing GEMINI_API_KEY environment variable. "
                "Add GEMINI_API_KEY under GitHub Repository Settings -> Secrets and variables -> Actions."
            )
        client = genai.Client(api_key=api_key)

    model_name = resolve_model_name()
    lesson = generate_verified_lesson(client=client, topic=topic, model_name=model_name)

    rel_dir = topic_relative_dir(topic)
    target_dir = repo_root / rel_dir
    write_lesson_files(target_dir=target_dir, lesson=lesson)

    topic["completed"] = True
    curriculum_path.write_text(
        json.dumps(curriculum, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    completed_count = sum(1 for item in curriculum if item.get("completed"))
    update_progress_md(
        topic=topic,
        rel_dir=rel_dir,
        completed_count=completed_count,
        total_count=len(curriculum),
        progress_path=progress_path,
    )

    write_github_outputs(
        {
            "generated": "true",
            "day": str(topic["day"]),
            "title": str(topic["title"]),
            "folder": rel_dir.as_posix(),
        }
    )
    print(
        f"[success] Generated Day {topic['day']} ({topic['title']}) -> {rel_dir.as_posix()}/"
    )
    return 0


def main() -> int:
    return run_daily_pipeline()


if __name__ == "__main__":
    raise SystemExit(main())
