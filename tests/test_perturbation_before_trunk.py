"""Ensure MSA perturbations are applied to feats *before* the trunk, not after."""

from __future__ import annotations

from pathlib import Path

import torch

from tps_cofolding.backends.boltz.boltz2_trunk import boltz2_trunk_to_network_kwargs
from tps_cofolding.backends.conditioning import (
    ConforNetPhi,
    ShallowMSA,
    apply_feats_perturbation,
    boltz_unk_token_id,
    perturbation_from_id,
)


def _fake_boltz_feats(*, n_msa: int = 32, n_res: int = 8) -> dict:
    """Minimal Boltz-shaped feats dict (no model required)."""
    b = 1
    msa = torch.randint(0, 20, (b, n_msa, n_res), dtype=torch.long)
    return {
        "msa": msa,
        "msa_mask": torch.ones(b, n_msa, n_res),
        "msa_paired": torch.zeros(b, n_msa, n_res),
        "has_deletion": torch.zeros(b, n_msa, n_res),
        "deletion_value": torch.zeros(b, n_msa, n_res),
        "profile": torch.zeros(b, n_res, 33),
        "deletion_mean": torch.zeros(b, n_res),
        "token_pad_mask": torch.ones(b, n_res),
        "atom_pad_mask": torch.ones(b, n_res * 3),
        "token_bonds": torch.zeros(b, n_res, n_res),
        "type_bonds": torch.zeros(b, n_res, n_res, dtype=torch.long),
    }


def test_apply_feats_perturbation_shallow_changes_msa() -> None:
    feats = _fake_boltz_feats()
    pert = ShallowMSA(max_rows=8)
    out = apply_feats_perturbation(feats, pert)
    assert out["msa"].shape[1] == 8
    assert feats["msa"].shape[1] == 32  # original untouched


def test_afsample3_mask_differs_from_vanilla() -> None:
    feats = _fake_boltz_feats(n_msa=4, n_res=20)
    pert = perturbation_from_id("afsample3_p0.5_s1")
    out = pert.perturb_feats(feats)
    assert not torch.equal(out["msa"], feats["msa"])
    # Masked columns are UNK
    col_changed = (out["msa"] != feats["msa"]).any(dim=1).squeeze(0)
    assert bool(col_changed.any())
    masked_cols = torch.where(col_changed)[0]
    for c in masked_cols.tolist():
        assert torch.all(out["msa"][..., c] == boltz_unk_token_id())


def test_boltz2_trunk_signature_accepts_feats_perturbation() -> None:
    import inspect

    sig = inspect.signature(boltz2_trunk_to_network_kwargs)
    assert "feats_perturbation" in sig.parameters
    assert "z_affine_fn" in sig.parameters


def test_confornet_apply_to_z_changes_embedding(tmp_path: Path) -> None:
    ckpt = tmp_path / "affine.pt"
    c = 16
    torch.save(
        {
            "weight": torch.full((c,), 0.5),
            "bias": torch.ones(c),
        },
        ckpt,
    )
    phi = ConforNetPhi(ckpt=ckpt)
    z = torch.ones(1, 4, 4, c)
    z2 = phi.apply_to_z(z)
    assert not torch.allclose(z2, z)
    assert torch.allclose(z2, z * 0.5 + 1.0)
