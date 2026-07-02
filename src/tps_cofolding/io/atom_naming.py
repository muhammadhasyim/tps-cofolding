"""PDB/mmCIF atom-name helpers for hydrogen vs heavy classification."""

from __future__ import annotations

import re


_HYDROGEN_PREFIX = re.compile(r"^[0-9]*[HD]")


def is_hydrogen_atom_name(atom_name: str) -> bool:
    """Return True if ``atom_name`` looks like a hydrogen (PDB convention)."""
    name = str(atom_name).strip().upper()
    if not name:
        return False
    if name.startswith(("H", "D")):
        return True
    return bool(_HYDROGEN_PREFIX.match(name))


def hydrogen_name_aliases(atom_name: str) -> tuple[str, ...]:
    """Return common PDB alias variants for a hydrogen atom name."""
    name = str(atom_name).strip().upper()
    aliases: list[str] = [name]
    if name.startswith("H") and len(name) > 1 and name[1].isdigit():
        tail = name[1:]
        aliases.append(f"H{tail}")
        aliases.append(tail)
    elif name.startswith("H"):
        aliases.append(f"1{name}")
    if name.startswith("D"):
        aliases.append("H" + name[1:])
    seen: set[str] = set()
    out: list[str] = []
    for a in aliases:
        if a not in seen:
            seen.add(a)
            out.append(a)
    return tuple(out)


def heavy_atom_name_aliases(atom_name: str) -> tuple[str, ...]:
    """Return alias variants for a heavy atom name (identity + stripped spaces)."""
    name = str(atom_name).strip().upper()
    aliases = [name]
    if name != atom_name.strip():
        aliases.append(atom_name.strip())
    seen: set[str] = set()
    out: list[str] = []
    for a in aliases:
        if a not in seen:
            seen.add(a)
            out.append(a)
    return tuple(out)
