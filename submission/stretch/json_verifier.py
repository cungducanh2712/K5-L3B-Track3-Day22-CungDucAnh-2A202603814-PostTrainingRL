"""Stretch S3: Strict JSON output verifier for net_quantity."""

import json
import re

_CANON_INT = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate JSON object keys at any nesting level."""
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant: {token!r}")


def parse_net_quantity_json(text: str) -> int | None:
    """Parse a JSON object containing only an integer 'net_quantity' field.

    Rejects duplicate keys, bool values, floats, strings, missing/extra keys,
    non-standard JSON constants (NaN/Infinity), and non-JSON prose.
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None
    try:
        data = json.loads(
            stripped,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or set(data.keys()) != {"net_quantity"}:
        return None
    val = data["net_quantity"]
    if type(val) is not int:
        return None
    return val


def verify_net_quantity_json(text: str, answer: str, truncated: bool = False) -> float:
    """Verify JSON output against canonical integer answer string."""
    if (
        not isinstance(text, str)
        or not isinstance(answer, str)
        or _CANON_INT.fullmatch(answer) is None
        or type(truncated) is not bool
        or truncated
    ):
        return 0.0
    parsed = parse_net_quantity_json(text)
    if parsed is None:
        return 0.0
    return 1.0 if str(parsed) == answer else 0.0
