"""Bonus S3: Strict JSON verifier for `net_quantity` output contract.

Rejects:
- Duplicate keys (via json.loads object_pairs_hook)
- Boolean values (`true`/`false`, even though `isinstance(True, int)` is True in Python)
- Non-integer values (float, string, null, list, dict)
- Wrong values, missing `net_quantity`, extra keys, invalid JSON, or truncated completions
"""

import json
import re

_CANONICAL_INT_RE = re.compile(r"^(?:0|-?[1-9][0-9]*)\Z", re.ASCII)


def _no_duplicate_keys_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_json_net_quantity(text: str) -> int | None:
    """Parse strict JSON object containing only integer field `net_quantity`."""
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text.strip(), object_pairs_hook=_no_duplicate_keys_hook)
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or set(data.keys()) != {"net_quantity"}:
        return None
    value = data["net_quantity"]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Return 1.0 iff completion is non-truncated valid JSON with exact `net_quantity`."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or not _CANONICAL_INT_RE.match(answer):
        return 0.0
    value = parse_json_net_quantity(text)
    if value is not None and str(value) == answer:
        return 1.0
    return 0.0
