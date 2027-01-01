"""Module 03, Topic 01 Checkpoint: Closure-Based Rolling Drift Detector."""

from __future__ import annotations

from collections.abc import Callable


def make_drift_detector(
    *,
    window_size: int,
    threshold_multiplier: float = 2.0,
) -> Callable[[float], tuple[bool, float]]:
    """Return a stateful `detect(value) -> (is_anomaly, rolling_mean)` closure.

    Specification:
    1. Validation (raise `ValueError` when the factory is called, not on first use):
       - `window_size` must be an `int` (reject `bool`) and `>= 1`.
       - `threshold_multiplier` must be a finite number `> 0` (reject NaN/inf/<= 0).
    2. The returned `detect(value: float) -> tuple[bool, float]`:
       - `rolling_mean` is the mean of the window AFTER `value` is added (and the oldest
         value evicted if the window was already full). During warmup it is the mean of
         all values seen so far.
       - Warmup: while fewer than `window_size` values were observed BEFORE this call,
         `is_anomaly` is `False`.
       - Once the window is full, `is_anomaly = value > threshold_multiplier * prior_mean`,
         where `prior_mean` is the mean of the full window BEFORE adding `value`
         (the new value must never dilute its own baseline).
    3. O(1) time per call: maintain a running sum (plus a bounded `collections.deque`),
       updating incrementally on insert/evict. Do not call `sum()` over the window.
    4. Isolation: every call to `make_drift_detector` owns independent state.
    5. Use closure variables with `nonlocal` for rebinding; no classes, no module globals.

    TODO:
    - Validate parameters and create per-instance closure state (window, running sum).
    - Implement `detect` with `nonlocal` updates and the prior-mean anomaly check.
    - Return `detect`.
    """
    raise NotImplementedError("Complete make_drift_detector in checkpoint.py")
