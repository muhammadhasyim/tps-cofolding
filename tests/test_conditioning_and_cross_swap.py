"""Conditioning perturbations + cross-conditioning swap RN tests."""

from __future__ import annotations


import torch

from tps_cofolding.backends.boltz2.conditioning import IdentityConditioning, perturbation_from_id
from tps_cofolding.tps.path import TPSPath
from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.tps.state import ReplicaState
from tps_cofolding.enhanced.replica_exchange.acceptance import _conditioning_swap_log_path


def test_perturbation_from_id_identity() -> None:
    assert isinstance(perturbation_from_id("full_msa"), IdentityConditioning)
    assert isinstance(perturbation_from_id("boltz2"), IdentityConditioning)


def test_replica_config_conditioning_id() -> None:
    cfg = ReplicaConfig.from_dict({"kbt": 1.0, "conditioning_id": "shallow_msa_8"})
    assert cfg.conditioning_id == "shallow_msa_8"
    cfg2 = ReplicaConfig.from_dict({"kbt": 1.0})
    assert cfg2.conditioning_id == "full_msa"


def test_conditioning_swap_zero_when_ids_match() -> None:
    path = TPSPath(
        trajectory=torch.zeros(3, 1, 2, 3),
        sigmas=torch.tensor([2.0, 1.0, 0.0]),
    )
    left = ReplicaState(
        config=ReplicaConfig(kbt=1.0, conditioning_id="full_msa"),
        path=path,
    )
    right = ReplicaState(
        config=ReplicaConfig(kbt=1.0, conditioning_id="full_msa"),
        path=path,
    )
    assert _conditioning_swap_log_path(left, right) == 0.0


def test_conditioning_swap_uses_path_density_fn() -> None:
    path_i = TPSPath(
        trajectory=torch.zeros(3, 1, 2, 3),
        sigmas=torch.tensor([2.0, 1.0, 0.0]),
    )
    path_j = TPSPath(
        trajectory=torch.ones(3, 1, 2, 3),
        sigmas=torch.tensor([2.0, 1.0, 0.0]),
    )
    left = ReplicaState(
        config=ReplicaConfig(kbt=1.0, conditioning_id="full_msa"),
        path=path_i,
    )
    right = ReplicaState(
        config=ReplicaConfig(kbt=1.0, conditioning_id="shallow_msa_8"),
        path=path_j,
    )

    def density(path: TPSPath, *, conditioning_id: str) -> float:
        # Toy: density depends on path sum and conditioning string length.
        base = float(path.trajectory.sum().item())
        return -0.1 * base - 0.01 * len(conditioning_id)

    delta = _conditioning_swap_log_path(left, right, path_density_fn=density)
    # log P^{ci}(Xj) + log P^{cj}(Xi) - log P^{ci}(Xi) - log P^{cj}(Xj)
    expected = (
        density(path_i, conditioning_id="shallow_msa_8")
        + density(path_j, conditioning_id="full_msa")
        - density(path_i, conditioning_id="full_msa")
        - density(path_j, conditioning_id="shallow_msa_8")
    )
    assert abs(delta - expected) < 1e-12


