"""Every ``torch.load`` of the package refuses pickled code (``weights_only=True``)."""
from __future__ import annotations

import ast
from pathlib import Path

import tps_cofolding

SRC = Path(tps_cofolding.__file__).resolve().parent


def _torch_load_calls() -> list[tuple[str, int, ast.Call]]:
    calls = []
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                calls.append((str(path.relative_to(SRC)), node.lineno, node))
    return calls


def test_every_torch_load_passes_weights_only_true() -> None:
    calls = _torch_load_calls()
    assert len(calls) >= 5
    for rel, line, call in calls:
        flags = [k.value for k in call.keywords if k.arg == "weights_only"]
        assert len(flags) == 1 and isinstance(flags[0], ast.Constant) and flags[0].value is True, f"{rel}:{line}"


def test_no_class_is_allow_listed_for_loading() -> None:
    """A checkpoint of a run holds tensors, numbers, strings and containers of them: nothing is allow-listed."""
    for path in SRC.rglob("*.py"):
        assert "add_safe_globals" not in path.read_text(), path
