"""Fail-fast guards + registry tests for the perturbation-as-model matrix."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.backends.conditioning import (
    MSAColumnMask,
    ShallowMSA,
    boltz_unk_token_id,
    perturbation_from_id,
)
from tps_cofolding.backends.decaf.sampler_core import DeCAFSamplerCore
from tps_cofolding.config.model_registry import (
    READY_MODEL_IDS,
    all_model_ids,
    require_ready_model,
)
from tps_cofolding.config.target_registry import (
    MATRIX_TARGET_IDS,
    require_target,
)
from tps_cofolding.evaluation.suite.baseline_runner import (
    _reject_placeholder_ensemble,
)


def test_ready_models_include_phase2_backends() -> None:
    expected = {
        "boltz2",
        "shallow_msa_8",
        "afsample3_p0.2",
        "confornet_phi",
        "decaf",
        "protenix",
        "of3p",
    }
    assert expected <= set(READY_MODEL_IDS)
    assert "of3p_confornet_tm0287v2" in READY_MODEL_IDS
    assert "of3p_confornet_pf0708" in READY_MODEL_IDS
    assert len(all_model_ids()) == len(READY_MODEL_IDS)
    assert require_ready_model("decaf").pixi_env == "decaf"
    assert require_ready_model("of3p").pixi_env == "of3p"
    assert require_ready_model("protenix").pixi_env == "protenix"


def test_require_ready_model_rejects_unknown() -> None:
    with pytest.raises(KeyError):
        require_ready_model("not_a_real_model")


def test_matrix_targets_are_seventeen() -> None:
    assert len(MATRIX_TARGET_IDS) >= 17
    for tid in MATRIX_TARGET_IDS:
        spec = require_target(tid)
        assert spec.campaign_yaml.name.endswith(".yaml")
        assert spec.manifest.suffix == ".yaml"


def test_registries_resolve_17x4() -> None:
    for mid in READY_MODEL_IDS:
        require_ready_model(mid)
    for tid in MATRIX_TARGET_IDS:
        require_target(tid)


def test_boltz_unk_token_is_22_not_tyr() -> None:
    unk = boltz_unk_token_id()
    assert unk == 22
    # TYR is 20 in Boltz; masking must not use it.
    assert unk != 20


def test_msa_column_mask_writes_unk_on_batched_boltz_layout() -> None:
    # Real Boltz layout: (B, N_MSA, N_RES)
    msa = torch.ones(1, 4, 16, dtype=torch.long)
    profile = torch.zeros(1, 16, 33)
    deletion_mean = torch.zeros(1, 16)
    batch = {
        "msa": msa,
        "msa_mask": torch.ones_like(msa),
        "msa_paired": torch.zeros_like(msa),
        "has_deletion": torch.zeros_like(msa),
        "deletion_value": torch.zeros_like(msa, dtype=torch.float32),
        "profile": profile,
        "deletion_mean": deletion_mean,
    }
    out = MSAColumnMask(mask_prob=1.0, seed=0).perturb_feats(batch)
    assert torch.all(out["msa"] == boltz_unk_token_id())
    # profile recomputed: one-hot of UNK along residue axis
    assert out["profile"].shape == profile.shape


def test_shallow_msa_does_not_truncate_residues() -> None:
    msa = torch.arange(1 * 32 * 10).reshape(1, 32, 10)
    profile = torch.randn(1, 10, 33)
    deletion_mean = torch.randn(1, 10)
    batch = {
        "msa": msa,
        "msa_mask": torch.ones_like(msa),
        "msa_paired": torch.zeros_like(msa),
        "has_deletion": torch.zeros_like(msa),
        "deletion_value": torch.zeros_like(msa, dtype=torch.float32),
        "profile": profile.clone(),
        "deletion_mean": deletion_mean.clone(),
    }
    out = ShallowMSA(max_rows=8).perturb_feats(batch)
    assert out["msa"].shape == (1, 8, 10)
    # Residue axis preserved
    assert out["profile"].shape[-2] == 10
    assert out["deletion_mean"].shape[-1] == 10


def test_confornet_requires_ckpt_by_default() -> None:
    with pytest.raises(ValueError, match="confornet_ckpt"):
        perturbation_from_id("confornet_phi")


def test_placeholder_ensemble_rejected(tmp_path: Path) -> None:
    path = tmp_path / "tps_terminal_ensemble.npz"
    np.savez(
        path,
        coords=np.zeros((2, 64, 3), dtype=np.float32),
        weights=np.ones(2, dtype=np.float32) / 2,
        placeholder=np.int8(1),
    )
    data = np.load(path)
    with pytest.raises(ValueError, match="placeholder"):
        _reject_placeholder_ensemble(data, path)


def test_decaf_infer_spatial_shape_raises_without_mask() -> None:
    from types import SimpleNamespace

    core = object.__new__(DeCAFSamplerCore)
    core.conditioning = SimpleNamespace(network_condition_kwargs={"feats": {}})
    with pytest.raises(RuntimeError, match="atom_pad_mask"):
        DeCAFSamplerCore._infer_spatial_shape(core)


def test_of3p_trunk_has_no_near_identity_fallback() -> None:
    """OF3p trunk must use diffusion_module, never x*0.98 or a 128-atom default."""
    import inspect

    from tps_cofolding.backends.of3p import trunk as of3p_trunk

    src = inspect.getsource(of3p_trunk)
    assert "x_noisy * 0.98" not in src
    assert "diffusion_module" in src
    assert 'get("n_atoms", 128)' not in src
    assert "run_trunk_with_confornet" in src
