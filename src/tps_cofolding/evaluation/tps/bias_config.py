"""Campaign YAML + CLI resolution for TPS eval bias settings."""

from __future__ import annotations

import argparse
from typing import Any


def cli_bias_overrides_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Collect explicit CLI bias overrides (``None`` defaults mean \"use YAML\")."""
    overrides: dict[str, Any] = {}
    if getattr(args, "bias_engine", None) is not None:
        overrides["engine"] = str(args.bias_engine).strip().lower()
    if getattr(args, "kbt", None) is not None:
        overrides["kbt"] = float(args.kbt)
    if getattr(args, "opes_pace", None) is not None:
        overrides["pace"] = int(args.opes_pace)
    if getattr(args, "opes_cv", None) is not None:
        overrides["cvs"] = tuple(args.opes_cv)

    params: dict[str, Any] = {}
    if getattr(args, "barrier", None) is not None:
        params["barrier"] = float(args.barrier)
    if getattr(args, "biasfactor", None) is not None:
        params["biasfactor"] = float(args.biasfactor)
    if params:
        overrides["params"] = params
    return overrides
