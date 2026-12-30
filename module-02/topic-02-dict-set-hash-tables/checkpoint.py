"""Module 02, Topic 02 Checkpoint: Immutable Case-Insensitive Request Fingerprinting."""

from __future__ import annotations

from collections.abc import Iterable


class RequestFingerprint:
    """Immutable, hashable HTTP request fingerprint with case-insensitive identity.

    Specification:
    1. Store `method`, `path`, and `client_id` as read-only `str` attributes,
       preserving the exact strings passed to the constructor
       (e.g., `RequestFingerprint("Post", "/V1/Chat", "Client-A").path == "/V1/Chat"`).
    2. Enforce immutability: attempting to reassign or delete any attribute after
       construction must raise `dataclasses.FrozenInstanceError` or `AttributeError`.
    3. Case-insensitive `__eq__`:
       - Return `True` iff `other` is a `RequestFingerprint` whose `(method, path, client_id)`
         match `self`'s `(method, path, client_id)` case-insensitively.
       - Return `NotImplemented` when `other` is not a `RequestFingerprint`.
    4. Consistent `__hash__`:
       - Must satisfy `fp1 == fp2 => hash(fp1) == hash(fp2)` across all case variations
         so instances work reliably as `dict` keys and `set` members.

    Tip: You may either keep this class definition (using `__slots__` / `@property`
    or custom `__setattr__`/`__delattr__`) or decorate it with
    `@dataclass(frozen=True, slots=True)` and custom `__eq__` / `__hash__`.
    """

    method: str
    path: str
    client_id: str

    def __init__(self, method: str, path: str, client_id: str) -> None:
        # TODO: Store `method`, `path`, and `client_id` without mutating their original
        # casing, and ensure attributes cannot be mutated or deleted after initialization.
        raise NotImplementedError("Complete RequestFingerprint.__init__ in checkpoint.py")

    def __eq__(self, other: object) -> bool:
        # TODO: Compare `(method, path, client_id)` case-insensitively against another
        # `RequestFingerprint`; return `NotImplemented` for unrelated types.
        raise NotImplementedError("Complete RequestFingerprint.__eq__ in checkpoint.py")

    def __hash__(self) -> int:
        # TODO: Return a hash consistent with case-insensitive `__eq__`.
        raise NotImplementedError("Complete RequestFingerprint.__hash__ in checkpoint.py")


def dedupe_requests(
    requests: Iterable[RequestFingerprint],
) -> list[RequestFingerprint]:
    """Deduplicate `requests` in O(N) average time while preserving first-seen order.

    Specification:
    - Accept any `Iterable[RequestFingerprint]` (including lazy iterators/generators).
    - Treat two `RequestFingerprint` items as duplicates whenever `fp1 == fp2`
      (case-insensitive match across `method`, `path`, and `client_id`).
    - Return a `list[RequestFingerprint]` containing only the **first-seen**
      `RequestFingerprint` instance for each unique request in exact first-seen order.
    - Must run in O(N) average time using hash-based lookup (no O(N^2) list scans).

    TODO:
    - Deduplicate `requests` in O(N) time while preserving first-seen instances and order.
    """
    raise NotImplementedError("Complete dedupe_requests in checkpoint.py")
