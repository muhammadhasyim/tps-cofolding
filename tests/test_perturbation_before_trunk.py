"""The hook that perturbs the input features runs before the trunk; the identity is the one perturbation here."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.backends.boltz2.trunk import boltz2_trunk_to_network_kwargs
from tps_cofolding.backends.boltz2.conditioning import apply_feats_perturbation, perturbation_from_id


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


def test_identity_perturbation_copies_the_features() -> None:
    feats = _fake_boltz_feats()
    out = apply_feats_perturbation(feats, perturbation_from_id("boltz2"))
    assert out is not feats and out["msa"] is not feats["msa"]
    assert torch.equal(out["msa"], feats["msa"])


@pytest.mark.parametrize("cid", ["shallow_msa_8", "afsample3_p0.5_s1", "msa_column_mask"])
def test_msa_perturbations_are_refused_by_name(cid: str) -> None:
    with pytest.raises(ValueError, match="does not include"):
        perturbation_from_id(cid)


def test_boltz2_trunk_signature_accepts_feats_perturbation() -> None:
    import inspect

    sig = inspect.signature(boltz2_trunk_to_network_kwargs)
    assert "feats_perturbation" in sig.parameters
    assert "z_affine_fn" in sig.parameters
