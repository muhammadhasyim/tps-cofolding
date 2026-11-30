"""Axis labels for the official two-state RMSD FES plotter."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from tests.local_data import needs_local

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "plot_tm0287v2_official_fes.py"


def _load():
    spec = importlib.util.spec_from_file_location("plot_tm0287v2_official_fes", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@needs_local("third_party/confornets/assets/membrane/references.csv")
def test_axis_labels_follow_state_refs_for_pf0708() -> None:
    mod = _load()
    xlab, ylab = mod.axis_labels_for_target("PF0708")
    assert "6FHZ" in xlab
    assert "3VVS" in ylab
    assert "4Q4A" not in xlab
    assert "6QV1" not in ylab


@needs_local("third_party/confornets/assets/membrane/references.csv")
def test_axis_labels_keep_tm0287v2_crystals() -> None:
    mod = _load()
    xlab, ylab = mod.axis_labels_for_target("TM_0287v2")
    assert "4Q4A" in xlab
    assert "6QV1" in ylab


@needs_local("third_party/confornets/assets/membrane/references.csv")
def test_axis_labels_for_ladder_homologs() -> None:
    mod = _load()
    xlab, ylab = mod.axis_labels_for_target("OCC_13226")
    assert "PF0708IF" in xlab
    assert "PF0708OF" in ylab
    assert "inward" in xlab
    assert "outward" in ylab
