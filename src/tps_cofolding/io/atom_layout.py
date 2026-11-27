"""Fingerprint of an atom order, written beside reference coordinates.

Collective variables and ``native_x1`` caches are indexed by position in the model's atom order
``(chain_id, resseq, atom_name)``; the fingerprint identifies that order.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence


__all__ = [
    "AtomKey",
    "layout_fingerprint",
    "layout_sidecar_path",
    "write_layout_sidecar",
]

AtomKey = tuple[str, int, str]


def _normalize_key(key: Sequence[Any]) -> AtomKey:
    if len(key) < 3:
        raise ValueError(f"atom key must be (chain, resseq, atom_name); got {key!r}")
    chain = str(key[0]).strip()
    resseq = int(key[1])
    name = str(key[2]).strip().upper()
    return chain, resseq, name


def layout_fingerprint(atom_keys: Sequence[AtomKey] | Sequence[Sequence[Any]]) -> str:
    """Stable SHA-256 of the canonical atom-key sequence."""
    norm = [_normalize_key(k) for k in atom_keys]
    payload = json.dumps(norm, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def layout_sidecar_path(native_x1_path: Path | str) -> Path:
    """Sidecar JSON path next to a ``*_native_x1.npz`` cache."""
    path = Path(native_x1_path)
    # foo_native_x1.npz -> foo_native_x1.layout.json
    return path.with_suffix(".layout.json") if path.suffix == ".npz" else Path(str(path) + ".layout.json")


def write_layout_sidecar(
    native_x1_path: Path | str,
    atom_keys: Sequence[AtomKey] | Sequence[Sequence[Any]],
    *,
    source: str = "",
) -> Path:
    """Write ``{fingerprint, n_atoms, source}`` next to a native cache."""
    path = layout_sidecar_path(native_x1_path)
    payload = {
        "fingerprint": layout_fingerprint(atom_keys),
        "n_atoms": len(list(atom_keys)),
        "source": str(source),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


