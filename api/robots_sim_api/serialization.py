"""JSON / DynamoDB serialization helpers."""
from __future__ import annotations

import math
from decimal import Decimal
from typing import Any


def to_json_safe(value: Any) -> Any:
    """Recursively make a value JSON-safe: non-finite floats -> None, DynamoDB Decimals -> int/float."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {k: to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(v) for v in value]
    return value


def to_ddb(value: Any) -> Any:
    """DynamoDB rejects float and non-finite numbers; convert recursively to Decimal (None for inf/nan)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return Decimal(str(round(value, 6))) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: to_ddb(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_ddb(v) for v in value]
    return value
