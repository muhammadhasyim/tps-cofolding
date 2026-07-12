"""Factory smoke tests for PlumedCompositeBias (not numerical parity — see test_plumed_composite_live)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tps_cofolding.physics.bias.plumed_composite import (
    OneOPESPlumedSpec,
    build_oneopes_plumed_bias,
    multicv_aux_count_for_replica,
    _unique_cv_names,
)


@pytest.fixture
def mock_plumed_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    opes_so = tmp_path / "Opes.so"
    opes_so.write_bytes(b"fake")
    monkeypatch.setattr(
        "tps_cofolding.physics.bias.plumed_composite.default_opes_module_path",
        lambda: opes_so,
    )
    session = MagicMock()
    session.add_getter.return_value = None
    monkeypatch.setattr(
        "tps_cofolding.physics.bias.plumed_composite.PlumedMDSession",
        lambda *a, **k: session,
    )
    return session


def test_build_oneopes_plumed_bias_requires_explicit_temp_max(
    mock_plumed_session: MagicMock,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="multithermal_temp_max"):
        build_oneopes_plumed_bias(
            5,
            explore_cvs=("cv1", "cv2"),
            explore_params={"barrier": 30.0},
            work_dir=tmp_path,
        )


def test_build_oneopes_plumed_bias_multithermal_explicit(
    mock_plumed_session: MagicMock,
    tmp_path: Path,
) -> None:
    bias = build_oneopes_plumed_bias(
        5,
        explore_cvs=("cv1", "cv2"),
        explore_params={"barrier": 30.0},
        multithermal_temp_max=330.0,
        work_dir=tmp_path,
    )
    assert bias.spec.multithermal_temp_max == pytest.approx(330.0)
    assert mock_plumed_session.load_module.called


def test_multicv_progressive_aux_blocks(
    mock_plumed_session: MagicMock,
    tmp_path: Path,
) -> None:
    aux = ("cv_aux1", "cv_aux2", "cv_aux3")
    counts = []
    action_lines: list[str] = []
    mock_plumed_session.add_action.side_effect = lambda line: action_lines.append(line)

    for rep in range(8):
        kwargs = dict(
            explore_cvs=("cv1", "cv2"),
            explore_pace=10000,
            explore_params={"barrier": 30.0},
            aux_cvs=aux,
            mode="oneopes_multicv",
            work_dir=tmp_path / f"rep{rep}",
        )
        if rep >= 4:
            kwargs["multithermal_temp_max"] = 310.0 + 20.0 * (rep - 4)
        build_oneopes_plumed_bias(rep, **kwargs)
        counts.append(sum(1 for line in action_lines if "OPES_METAD_EXPLORE" in line))
        action_lines.clear()

    assert counts[0] == 1
    assert counts[1] == 2
    assert counts[2] == 3
    assert counts[3] == 4
    assert counts[7] == 4
    assert multicv_aux_count_for_replica(7, 3) == 3


def test_multicv_aux_pace_and_barrier(
    mock_plumed_session: MagicMock,
    tmp_path: Path,
) -> None:
    action_lines: list[str] = []
    mock_plumed_session.add_action.side_effect = lambda line: action_lines.append(line)
    build_oneopes_plumed_bias(
        3,
        explore_cvs=("cv1", "cv2"),
        explore_pace=10000,
        explore_params={"barrier": 30.0},
        aux_cvs=("aux1", "aux2", "aux3"),
        mode="oneopes_multicv",
        work_dir=tmp_path,
    )
    aux_lines = [ln for ln in action_lines if "opesE" in ln]
    assert len(aux_lines) == 3
    assert all("PACE=20000" in ln for ln in aux_lines)
    assert all("BARRIER=3" in ln for ln in aux_lines)


def test_unique_cv_names_includes_energy() -> None:
    spec = OneOPESPlumedSpec(
        explore_cvs=("a", "b"),
        explore_params={},
        multithermal_temp_max=310.0,
    )
    names = _unique_cv_names(spec)
    assert "ene" in names
    assert names.index("a") < names.index("ene")


def test_multithermal_evaluate_requires_energy(
    mock_plumed_session: MagicMock,
    tmp_path: Path,
) -> None:
    bias = build_oneopes_plumed_bias(
        4,
        explore_cvs=("cv1",),
        multithermal_temp_max=350.0,
        work_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="requires physical energy"):
        bias.evaluate([0.5])
