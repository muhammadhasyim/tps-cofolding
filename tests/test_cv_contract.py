"""CV / PLUMED contract validation tests."""

from __future__ import annotations

import torch

import pytest

from tps_cofolding.physics.bias.cv_contract import validate_cv_bias_contract
from tps_cofolding.physics.bias.factory import build_bias


def test_validate_cv_bias_contract_accepts_matching_names() -> None:
    bias = build_bias(
        ("ligand_rmsd", "ligand_pocket_dist"),
        engine="torch",
        method="opes_metad",
        kbt=2.5,
        params={"barrier": 5.0, "biasfactor": 10.0, "sigma": 0.2},
        device="cpu",
    )

    def cv_fn(coords: torch.Tensor) -> torch.Tensor:
        return torch.tensor([0.1, 0.2], dtype=torch.float64, device=coords.device)

    validate_cv_bias_contract(
        ("ligand_rmsd", "ligand_pocket_dist"),
        bias,
        cv_fn,
        reference_coords=torch.zeros(10, 3, dtype=torch.float64),
    )


def test_validate_cv_bias_contract_rejects_name_mismatch() -> None:
    bias = build_bias(
        ("ligand_rmsd",),
        engine="torch",
        method="opes_metad",
        kbt=2.5,
        params={"barrier": 5.0, "biasfactor": 10.0, "sigma": 0.2},
        device="cpu",
    )

    def cv_fn(coords: torch.Tensor) -> torch.Tensor:
        return torch.tensor(0.1, dtype=torch.float64, device=coords.device)

    with pytest.raises(ValueError, match="CV (name/order|dimension) mismatch"):
        validate_cv_bias_contract(("ligand_rmsd", "ligand_pocket_dist"), bias, cv_fn)


def test_plumed_engine_does_not_wrap_walls_in_composite_bias() -> None:
    from tps_cofolding.physics.bias.plumed_md import PlumedMDSession
    from tps_cofolding.physics.bias.plumed_bias import PlumedBias
    from tps_cofolding.physics.bias.walls import CompositeBias, WallSpec

    try:
        with PlumedMDSession(["ligand_rmsd"], kbt=2.5):
            pass
    except RuntimeError:
        pytest.skip("PLUMED kernel not available")

    bias = build_bias(
        ("ligand_rmsd",),
        engine="plumed",
        method="restraint",
        kbt=2.5,
        params={"at": 0.0, "kappa": 10.0},
        walls=(
            WallSpec(cv="ligand_rmsd", at=1.0, kappa=100.0, kind="upper"),
        ),
    )
    assert isinstance(bias, PlumedBias)
    assert not isinstance(bias, CompositeBias)
