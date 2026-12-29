"""Module 01, Topic 03 runnable demonstrations:
Comprehensions, Generator Expressions, Walrus Operator & PEP 709.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import dis
import itertools
import types


@dataclass(frozen=True, slots=True)
class InferenceEvent:
    """Parsed model-serving telemetry event."""

    event_id: str
    label: str
    confidence: float


def demo_pep709_inlined_comprehension() -> None:
    print("=== 1. PEP 709 Inlined Comprehension Bytecode (dis.dis) vs. for-loop ===")

    def explicit_for_loop(items: list[int]) -> list[int]:
        squares: list[int] = []
        for x in items:
            if x > 0:
                squares.append(x * x)
        return squares

    def pep709_inlined_comp(items: list[int]) -> tuple[list[int], int]:
        x = 99  # Outer local shadowed by comprehension target `x`
        squares = [x * x for x in items if x > 0]
        return squares, x

    print("Disassembly of pep709_inlined_comp (Python 3.12+):")
    dis.dis(pep709_inlined_comp)

    loop_ops = Counter(instr.opname for instr in dis.get_instructions(explicit_for_loop))
    comp_ops = Counter(instr.opname for instr in dis.get_instructions(pep709_inlined_comp))

    # Comprehension uses dedicated LIST_APPEND without LOAD_ATTR/CALL for list.append
    assert comp_ops["LIST_APPEND"] == 1
    assert comp_ops["LOAD_ATTR"] == 0
    assert loop_ops["LOAD_ATTR"] == 1 and loop_ops["CALL"] == 1

    # PEP 709: zero nested <listcomp> code objects in co_consts; outer `x` isolated via LOAD_FAST_AND_CLEAR
    nested_code_objects = [
        const for const in pep709_inlined_comp.__code__.co_consts if isinstance(const, types.CodeType)
    ]
    assert nested_code_objects == []
    assert comp_ops["LOAD_FAST_AND_CLEAR"] == 1

    sample = [-3, 0, 2, 5]
    squares, outer_x = pep709_inlined_comp(sample)
    assert squares == explicit_for_loop(sample) == [4, 25]
    assert outer_x == 99
    print(f"  Verified: LIST_APPEND=1, nested_code_objects=0, outer x preserved ({outer_x}).\n")


def demo_naive_vs_walrus_streaming_generator() -> None:
    print("=== 2. Naive Eager/Double-Parse vs. Walrus Streaming Generator ===")

    parse_calls = 0

    def parse_inference_event(raw_line: str) -> InferenceEvent | None:
        nonlocal parse_calls
        parse_calls += 1
        stripped = raw_line.strip()
        if not stripped:
            return None
        parts = stripped.split(",")
        if len(parts) != 3:
            return None
        event_id, label, raw_conf = (p.strip() for p in parts)
        if not event_id or not label:
            return None
        try:
            confidence = float(raw_conf)
        except ValueError:
            return None
        return InferenceEvent(event_id=event_id, label=label, confidence=confidence)

    # Naive implementation:
    # - Materializes an eager list (O(N) RAM; impossible on unbounded streams).
    # - Invokes parse_inference_event() up to 3 times for the exact same line!
    def collect_high_confidence_events_naive(
        lines: Iterable[str],
        min_confidence: float = 0.85,
    ) -> list[InferenceEvent]:
        return [
            parse_inference_event(line)  # type: ignore[misc]
            for line in lines
            if parse_inference_event(line) is not None
            and parse_inference_event(line).confidence >= min_confidence  # type: ignore[union-attr]
        ]

    # Production-grade implementation:
    # - Lazy generator expression (O(1) auxiliary space).
    # - Walrus operator (:=) parses each consumed line ONCE and reuses `event`.
    def iter_high_confidence_events(
        lines: Iterable[str],
        min_confidence: float = 0.85,
    ) -> Iterator[InferenceEvent]:
        return (
            event
            for line in lines
            if (event := parse_inference_event(line)) is not None
            and event.confidence >= min_confidence
        )

    sample_log = [
        "   ",
        "malformed-entry",
        "evt-1,cat,0.62",
        "evt-2,fraud,0.94",
        "evt-3,spam,0.91",
    ]

    parse_calls = 0
    naive_out = collect_high_confidence_events_naive(sample_log, min_confidence=0.85)
    naive_parses = parse_calls

    parse_calls = 0
    prod_stream = iter_high_confidence_events(sample_log, min_confidence=0.85)
    assert parse_calls == 0  # Lazy: zero lines parsed before next() is requested!
    prod_out = list(prod_stream)
    prod_parses = parse_calls

    assert naive_out == prod_out
    assert [e.event_id for e in prod_out] == ["evt-2", "evt-3"]
    assert prod_parses == len(sample_log) == 5
    assert naive_parses > prod_parses  # Naive parsed valid lines 3x (10 calls vs 5)!

    # Prove O(1) lazy streaming over an INFINITE telemetry stream
    upstream_drawn = 0

    def infinite_event_feed() -> Iterator[str]:
        nonlocal upstream_drawn
        idx = 1
        while True:
            upstream_drawn += 1
            conf = 0.95 if idx % 2 == 0 else 0.40
            yield f"stream-{idx},intent,{conf}"
            idx += 1

    live_stream = iter_high_confidence_events(infinite_event_feed(), min_confidence=0.90)
    assert upstream_drawn == 0
    first_two = list(itertools.islice(live_stream, 2))
    assert [e.event_id for e in first_two] == ["stream-2", "stream-4"]
    assert upstream_drawn == 4  # Pulled only the 4 raw lines needed for 2 matches!
    print(
        f"  Verified: naive_parses={naive_parses} vs walrus_parses={prod_parses}; "
        f"infinite stream drew {upstream_drawn} lines for 2 matches.\n"
    )


def demo_late_binding_lambda_trap_and_fix() -> None:
    print("=== 3. Late-Binding Lambda Trap in Comprehensions + Production Fixes ===")

    stages = ("validate", "tokenize", "classify")

    # Naive implementation: every lambda closes over the SAME PEP 709 cell `stage` (LOAD_DEREF)
    naive_pipeline: list[Callable[[str], str]] = [
        lambda payload: f"{stage}:{payload}" for stage in stages
    ]
    naive_results = [step("req-7") for step in naive_pipeline]
    assert naive_results == ["classify:req-7", "classify:req-7", "classify:req-7"]
    assert naive_pipeline[0].__code__.co_freevars == ("stage",)

    # Fix A: Bind current iteration value eagerly via default argument (`co_freevars == ()`)
    default_bound_pipeline: list[Callable[[str], str]] = [
        lambda payload, current_stage=stage: f"{current_stage}:{payload}"
        for stage in stages
    ]
    assert default_bound_pipeline[0].__code__.co_freevars == ()

    # Fix B: Factory function allocating a distinct closure cell per stage
    def make_stage_step(bound_stage: str) -> Callable[[str], str]:
        def run(payload: str) -> str:
            return f"{bound_stage}:{payload}"

        return run

    factory_pipeline = [make_stage_step(stage) for stage in stages]

    expected = ["validate:req-7", "tokenize:req-7", "classify:req-7"]
    assert [step("req-7") for step in default_bound_pipeline] == expected
    assert [step("req-7") for step in factory_pipeline] == expected
    print(f"  Verified: naive={naive_results} -> fixed={expected}.\n")


def demo_generator_exhaustion() -> None:
    print("=== 4. Generator Exhaustion Trap vs. Single-Pass Streaming Aggregation ===")

    raw_latencies = ["12.0", "-4.0", "28.0", "20.0"]

    # Naive implementation: consumes a single-pass generator twice -> silent wrong average!
    def compute_mean_and_max_naive(values: Iterable[float]) -> tuple[float, float]:
        total = sum(values)  # First pass exhausts `values` if it is an Iterator!
        peak = max(values, default=0.0)  # Second pass sees an empty iterator -> 0.0!
        count = sum(1 for _ in values)  # Third pass also sees 0 items!
        mean = total / count if count else 0.0
        return mean, peak

    one_shot_gen = (float(raw) for raw in raw_latencies if float(raw) >= 0.0)
    naive_mean, naive_peak = compute_mean_and_max_naive(one_shot_gen)
    assert (naive_mean, naive_peak) == (0.0, 0.0)  # Silent data-loss bug!
    assert list(one_shot_gen) == []  # Generator remains permanently exhausted

    # Production-grade implementation: single-pass O(1)-space streaming reduction
    def compute_mean_and_max_streaming(values: Iterable[float]) -> tuple[float, float]:
        count = 0
        total = 0.0
        peak = 0.0
        for val in values:
            count += 1
            total += val
            if count == 1 or val > peak:
                peak = val
        if count == 0:
            return 0.0, 0.0
        return total / count, peak

    fresh_gen = (lat for raw in raw_latencies if (lat := float(raw)) >= 0.0)
    prod_mean, prod_peak = compute_mean_and_max_streaming(fresh_gen)
    assert (prod_mean, prod_peak) == (20.0, 28.0)
    print(
        f"  Verified: exhausted multi-pass={(naive_mean, naive_peak)} "
        f"vs single-pass streaming={(prod_mean, prod_peak)}."
    )


if __name__ == "__main__":
    demo_pep709_inlined_comprehension()
    demo_naive_vs_walrus_streaming_generator()
    demo_late_binding_lambda_trap_and_fix()
    demo_generator_exhaustion()
    print("\nAll Module 01, Topic 03 demonstrations succeeded.")
