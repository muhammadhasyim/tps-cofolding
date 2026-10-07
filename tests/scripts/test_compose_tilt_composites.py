"""Tilt ladder -> composite cell composition (no GPU, no Slurm)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = _REPO / "scripts"
sys.path.insert(0, str(_SCRIPTS))


def _load():
    spec = importlib.util.spec_from_file_location("compose_tilt_composites", _SCRIPTS / "compose_tilt_composites.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["compose_tilt_composites"] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load()
_SRC = mod.source_path("chignolin", "metad")


def _validation(shifts):
    return {"replicas": {"configs": [{"kbt": 2.49, "score_scale": 1.0 + s, "n_walkers": 7} for s in shifts]}}


def test_ladder_from_validation_requires_base_rung_and_monotone_shifts():
    assert mod.ladder_from_validation(_validation([0.0, -0.1, -0.2])) == pytest.approx([0.0, -0.1, -0.2])
    with pytest.raises(ValueError):
        mod.ladder_from_validation(_validation([-0.05, -0.1]))
    with pytest.raises(ValueError):
        mod.ladder_from_validation(_validation([0.0, -0.2, -0.1]))
    with pytest.raises(ValueError):
        mod.ladder_from_validation(_validation([0.0]))


@pytest.mark.skipif(not _SRC.is_file(), reason="source composite YAML missing")
def test_compose_puts_spare_slots_on_the_base_group_and_sets_the_direction():
    src = yaml.safe_load(_SRC.read_text())
    shifts = [0.0 - 0.01 * i for i in range(20)]
    doc = mod.compose(src, shifts, kernel="metad")
    configs = doc["replicas"]["configs"]
    assert len(configs) == 20
    assert configs[0]["n_walkers"] == 148 - 19
    assert all("n_walkers" not in c for c in configs[1:])
    assert configs[-1]["score_scale"] == pytest.approx(1.0 - 0.19)
    assert doc["adjoint_sde"]["tempering_direction"] == "prefix_velocity"
    assert doc["bias"]["method"] == "opes_composite"
    assert doc["replicas"]["bias_sharing"] == "per_group"
    assert doc["name"].endswith("_tilt")
    assert mod.check(doc) == []
    assert src["replicas"]["configs"][0]["n_walkers"] == 10  # the source is untouched


@pytest.mark.skipif(not _SRC.is_file(), reason="source composite YAML missing")
def test_compose_refuses_a_ladder_that_leaves_no_base_walkers():
    src = yaml.safe_load(_SRC.read_text())
    with pytest.raises(ValueError):
        mod.compose(src, [-0.001 * i for i in range(150)], kernel="metad")
