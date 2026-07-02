"""Small shared helpers for suite metric modules."""

from __future__ import annotations

from typing import Any

__all__ = ["get_nested"]


def get_nested(mapping: dict[str, Any], dotted_key: str) -> Any:
    current: Any = mapping
    for part in dotted_key.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current
