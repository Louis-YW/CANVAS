"""JSON-lines protocol used by the H1 runner's external reward worker.

The renderer and semantic scorer are intentionally kept outside this release:
they are benchmark- and model-specific components.  A worker can import these
constants and helpers, or implement the same wire format directly.
"""

from __future__ import annotations

import math
from typing import Any, Mapping


READY_PREFIX = "STRICT_AAA_REWARD_READY\t"
RESPONSE_PREFIX = "STRICT_AAA_REWARD_RESPONSE\t"


def bounded_score(value: Any) -> float:
    """Validate and return a finite reward in the closed interval [0, 1]."""

    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("reward scores must be finite values in [0, 1]")
    return score


def ready_message(*, worker: str, scorer_id: str) -> str:
    """Serialize the startup handshake expected by :class:`RewardClient`."""

    import json

    return READY_PREFIX + json.dumps(
        {"ready": True, "worker": worker, "scorer_id": scorer_id},
        ensure_ascii=False,
        sort_keys=True,
    )


def response_message(
    request_id: str, items: list[Mapping[str, Any]], *, error: str | None = None
) -> str:
    """Serialize one score response, preserving worker-defined extra fields."""

    import json

    payload: dict[str, Any] = {
        "request_id": str(request_id),
        "items": list(items),
    }
    if error is not None:
        payload["error"] = str(error)
    return RESPONSE_PREFIX + json.dumps(
        payload, ensure_ascii=False, sort_keys=True
    )
