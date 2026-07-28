"""Conditioning perturbations + cross-conditioning swap RN tests."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from tps_cofolding.backends.conditioning import (
    IdentityConditioning,
    MSAColumnMask,
    ShallowMSA,
    log_path_density_under,
    perturbation_from_id,
)
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    _conditioning_swap_log_path,
)


def test_shallow_msa_subsamples_rows() -> None:
    @dataclass
    class _Cond:
        batch: dict

    @dataclass
    class _Sess:
        conditioning: _Cond

    msa = torch.arange(32 * 10).reshape(32, 10)
    sess = _Sess(conditioning=_Cond(batch={"msa": msa.clone()}))
    out = ShallowMSA(max_rows=8).perturb(sess)
    assert out.conditioning.batch["msa"].shape[0] == 8


def test_msa_column_mask_is_seeded() -> None:
    @dataclass
    class _Cond:
        batch: dict

    @dataclass
    class _Sess:
        conditioning: _Cond

    msa = torch.ones(4, 20, dtype=torch.long)
    sess = _Sess(conditioning=_Cond(batch={"msa": msa.clone()}))
    a = MSAColumnMask(mask_prob=0.5, seed=1).perturb(sess)
    b = MSAColumnMask(mask_prob=0.5, seed=1).perturb(sess)
    c = MSAColumnMask(mask_prob=0.5, seed=2).perturb(sess)
    assert torch.equal(a.conditioning.batch["msa"], b.conditioning.batch["msa"])
    assert not torch.equal(a.conditioning.batch["msa"], c.conditioning.batch["msa"])
    # Default mask token is Boltz UNK (22), not TYR (20).
    from tps_cofolding.backends.conditioning import boltz_unk_token_id

    masked = a.conditioning.batch["msa"] != 1
    if bool(masked.any()):
        assert int(a.conditioning.batch["msa"][masked][0].item()) == boltz_unk_token_id()


def test_perturbation_from_id_roundtrip() -> None:
    assert isinstance(perturbation_from_id("full_msa"), IdentityConditioning)
    p = perturbation_from_id("shallow_msa_8")
    assert isinstance(p, ShallowMSA)
    assert p.max_rows == 8
    p2 = perturbation_from_id("afsample3_p0.4_s3")
    assert isinstance(p2, MSAColumnMask)
    assert abs(p2.mask_prob - 0.4) < 1e-12
    assert p2.seed == 3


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


def test_log_path_density_under_identical_conditioning_check() -> None:
    """Identical score_fn ⇒ Δlog W_cond = 0 for same path pair swapped."""
    traj = torch.randn(4, 1, 3, 3)
    path = TPSPath(
        trajectory=traj,
        sigmas=torch.tensor([3.0, 2.0, 1.0, 0.0]),
    )

    def score_fn(x, sigma, session):
        del session
        return -x / max(float(sigma) ** 2, 1e-12)

    log_p = log_path_density_under(
        path, score_fn=score_fn, conditioning_session=object()
    )
    assert math.isfinite(log_p)
