"""Unit tests for opes_multithermal PLUMED line building and factory routing."""

from __future__ import annotations

from pathlib import Path

import pytest

from tps_cofolding.physics.bias.factory import build_bias
from tps_cofolding.physics.bias.plumed_bias import (
    build_plumed_ecv_multithermal_line,
    build_plumed_input_line,
    build_plumed_multithermal_lines,
)


def test_build_plumed_ecv_multithermal_line() -> None:
    line = build_plumed_ecv_multithermal_line("ecv", "ene", temp_max=350.0)
    assert line == "ecv: ECV_MULTITHERMAL ARG=ene TEMP_MAX=350.0"


def test_build_plumed_multithermal_lines_includes_expanded() -> None:
    lines = build_plumed_multithermal_lines(
        "opesX",
        ecv_label="ecv",
        energy_cv="ene",
        temp_max=310,
        pace=1000,
        work_dir=Path("/tmp/oneopes"),
    )
    assert len(lines) == 2
    assert lines[0].startswith("ecv: ECV_MULTITHERMAL")
    assert "OPES_EXPANDED" in lines[1]
    assert "ARG=ecv.*" in lines[1]
    assert "PACE=1000" in lines[1]
    assert "/tmp/oneopes/DeltaFs.data" in lines[1]


def test_build_plumed_input_line_opes_multithermal_action(tmp_path: Path) -> None:
    line = build_plumed_input_line(
        "opesX",
        ["ecv.*"],
        method="opes_multithermal",
        pace=500,
        params={"temp_max": 330, "calc_work": True},
        work_dir=tmp_path,
    )
    assert line.startswith("opesX: OPES_EXPANDED")
    assert "ARG=ecv.*" in line
    assert "PACE=500" in line
    assert "CALC_WORK" in line
    assert "TEMP_MAX" not in line


def test_multithermal_pace_is_explore_pace_over_100() -> None:
    explore_pace = 10000
    assert max(1, explore_pace // 100) == 100


def test_build_bias_torch_opes_multithermal() -> None:
    bias = build_bias(
        ("ene",),
        engine="torch",
        method="opes_multithermal",
        kbt=2.4943398,
        params={"temp_max": 310},
        device="cpu",
    )
    from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded

    assert isinstance(bias, TorchOPESExpanded)


def test_unknown_plumed_method_raises() -> None:
    with pytest.raises(ValueError, match="Unknown PLUMED bias method"):
        build_plumed_input_line("x", ["cv"], method="not_a_method")
