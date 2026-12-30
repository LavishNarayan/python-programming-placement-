"""Pytest verification suite for Module 02, Topic 02 (`checkpoint.py`)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoint import RequestFingerprint, dedupe_requests


def test_case_insensitive_equality_and_matching_hash() -> None:
    fp_upper = RequestFingerprint("POST", "/V1/Embeddings", "Client-Alpha")
    fp_lower = RequestFingerprint("post", "/v1/embeddings", "client-alpha")
    fp_mixed = RequestFingerprint(method="Post", path="/v1/EMBEDDINGS", client_id="CLIENT-alpha")

    # Original casing is preserved on attributes
    assert fp_upper.method == "POST"
    assert fp_upper.path == "/V1/Embeddings"
    assert fp_upper.client_id == "Client-Alpha"

    # Symmetric + transitive case-insensitive equality and identical hashes
    assert fp_upper == fp_lower == fp_mixed
    assert hash(fp_upper) == hash(fp_lower) == hash(fp_mixed)

    # Works as interchangeable dict keys and set members
    seen = {fp_upper, fp_lower, fp_mixed}
    assert len(seen) == 1

    cache = {fp_upper: "hit-200"}
    assert cache[fp_lower] == "hit-200"
    assert cache[fp_mixed] == "hit-200"


def test_inequality_and_non_fingerprint_comparisons() -> None:
    base = RequestFingerprint("GET", "/v1/users/42", "service-billing")

    assert base != RequestFingerprint("DELETE", "/v1/users/42", "service-billing")
    assert base != RequestFingerprint("GET", "/v1/users/43", "service-billing")
    assert base != RequestFingerprint("GET", "/v1/users/42", "service-auth")

    # Comparing against unrelated types must return False cleanly (via NotImplemented)
    assert (base == ("GET", "/v1/users/42", "service-billing")) is False
    assert (base == "GET /v1/users/42 service-billing") is False
    assert (base == None) is False  # noqa: E711


def test_immutability_enforced_after_construction() -> None:
    fp = RequestFingerprint("GET", "/v1/health", "probe-1")
    initial_hash = hash(fp)

    with pytest.raises((FrozenInstanceError, AttributeError)):
        fp.method = "POST"  # type: ignore[misc]

    with pytest.raises((FrozenInstanceError, AttributeError)):
        fp.path = "/v2/health"  # type: ignore[misc]

    with pytest.raises((FrozenInstanceError, AttributeError)):
        fp.client_id = "probe-2"  # type: ignore[misc]

    with pytest.raises((FrozenInstanceError, AttributeError)):
        del fp.method  # type: ignore[misc]

    assert (fp.method, fp.path, fp.client_id) == ("GET", "/v1/health", "probe-1")
    assert hash(fp) == initial_hash


def test_dedupe_requests_preserves_first_seen_order_and_instances() -> None:
    first_charge = RequestFingerprint("POST", "/v1/Charge", "Merchant-A")
    first_balance = RequestFingerprint("GET", "/v1/Balance", "Merchant-A")
    dup_charge_lower = RequestFingerprint("post", "/v1/charge", "merchant-a")
    other_merchant = RequestFingerprint("POST", "/v1/Charge", "Merchant-B")
    dup_balance_upper = RequestFingerprint("GET", "/V1/BALANCE", "MERCHANT-A")
    dup_charge_mixed = RequestFingerprint("Post", "/V1/charge", "MERCHANT-a")

    # Pass a single-pass generator expression to verify generic Iterable support
    stream = (
        item
        for item in [
            first_charge,
            first_balance,
            dup_charge_lower,
            other_merchant,
            dup_balance_upper,
            dup_charge_mixed,
        ]
    )
    deduped = dedupe_requests(stream)

    assert deduped == [first_charge, first_balance, other_merchant]
    assert len(deduped) == 3
    # Must retain the exact first-seen RequestFingerprint object (and its original casing)
    assert deduped[0] is first_charge
    assert deduped[1] is first_balance
    assert deduped[2] is other_merchant

    # Edge cases: empty and single-element inputs
    assert dedupe_requests([]) == []
    assert dedupe_requests([first_charge]) == [first_charge]


def test_dedupe_requests_linear_time_on_50000_items() -> None:
    # 25,000 unique fingerprints followed by 25,000 case-flipped duplicates = 50,000 items
    originals = [
        RequestFingerprint("Get", f"/V1/Items/{i}", f"Client-{i % 500}")
        for i in range(25_000)
    ]
    duplicates = [
        RequestFingerprint("get", f"/v1/items/{i}", f"client-{i % 500}")
        for i in range(25_000)
    ]
    workload = originals + duplicates

    t0 = time.perf_counter()
    result = dedupe_requests(workload)
    elapsed = time.perf_counter() - t0

    assert len(result) == 25_000
    assert result[0] is originals[0]
    assert result[-1] is originals[-1]
    assert elapsed < 1.5, f"Expected O(N) hash deduplication (<1.5s), took {elapsed:.3f}s"
