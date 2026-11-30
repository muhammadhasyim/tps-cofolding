"""PF0708 ConforNet adapter registration and PAIR_PRE application."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.config.model_registry import (
    READY_MODEL_IDS,
    get_model,
    pf0708_confornet_ckpt,
    require_ready_model,
)
from tps_cofolding.paths import repo_root
from tests.local_data import needs_local

_REPO = repo_root()
_CKPT = pf0708_confornet_ckpt()
_MDFA_QUERY = _REPO / "data" / "of3p_queries" / "confornets" / "mdfA.json"


@needs_local("outputs/campaigns/membrane/membrane_paper_colabfold_dist/PF0708/diversity/membrane/PF0708/seed_0/PF0708_step_20_confornet_0.pt")
def test_of3p_confornet_pf0708_registered_and_ckpt_exists() -> None:
    spec = require_ready_model("of3p_confornet_pf0708")
    assert spec.model_id == "of3p_confornet_pf0708"
    assert spec.backend == "of3p"
    assert spec.conditioning_id == "of3p_confornet_pf0708"
    assert spec.pixi_env == "of3p"
    assert spec.ready is True
    assert spec.confornet_ckpt is not None
    assert spec.confornet_ckpt == _CKPT
    assert spec.confornet_ckpt.is_file()
    assert "of3p_confornet_pf0708" in READY_MODEL_IDS
    tm = get_model("of3p_confornet_tm0287v2")
    assert spec.backend == tm.backend
    assert spec.pixi_env == tm.pixi_env


@needs_local("outputs/campaigns/membrane/membrane_paper_colabfold_dist/PF0708/diversity/membrane/PF0708/seed_0/PF0708_step_20_confornet_1.pt")
def test_of3p_confornet_pf0708_pair_partner_registered() -> None:
    """The diversity pair's second network (inward-facing steer) is its own ready model on its own checkpoint."""
    spec = require_ready_model("of3p_confornet_pf0708_1")
    first = require_ready_model("of3p_confornet_pf0708")
    assert spec.backend == first.backend == "of3p"
    assert spec.pixi_env == first.pixi_env
    assert spec.confornet_ckpt == pf0708_confornet_ckpt(1)
    assert spec.confornet_ckpt.name == "PF0708_step_20_confornet_1.pt"
    assert spec.confornet_ckpt.is_file()
    assert spec.confornet_ckpt != first.confornet_ckpt


def test_pf0708_adapter_affine_is_non_identity() -> None:
    """The step-20 PF0708 checkpoint must load as a real W,b affine (of3p env)."""
    pytest.importorskip("confornet")
    from tps_cofolding.backends.of3p.trunk import _load_confornet

    spec = require_ready_model("of3p_confornet_pf0708")
    assert spec.confornet_ckpt is not None
    net = _load_confornet(spec.confornet_ckpt, c_z=128, device=torch.device("cpu"))
    eye = torch.eye(128)
    assert not torch.allclose(net.W.detach().cpu(), eye)
    z = torch.randn(1, 6, 6, 128, dtype=torch.float32)
    out = net(z)
    assert out.shape == z.shape
    assert not torch.allclose(out, z)


@pytest.mark.slow
def test_load_of3p_trunk_applies_pf0708_adapter_pair_pre_on_mdfa() -> None:
    """load_of3p_trunk_and_conditioning must inject the PF0708 adapter at PAIR_PRE.

    Uses mdfA (not PF0708) so the transfer question is the same as the campaign:
    the adapter is applied to a different sequence. Marked slow: full OF3 trunk.
    """
    pytest.importorskip("openfold3")
    pytest.importorskip("confornet")
    from confornet.core.confornet import ConforNet
    from confornet.core.trunk import ConforNetMode
    from tps_cofolding.backends.cache_paths import default_of3p_checkpoint
    from tps_cofolding.backends.of3p.trunk import load_of3p_trunk_and_conditioning
    from tps_cofolding.config.model_registry import require_ready_model

    of3_ckpt = default_of3p_checkpoint()
    if not of3_ckpt.is_file():
        pytest.skip(f"OF3 checkpoint missing: {of3_ckpt}")
    if not _MDFA_QUERY.is_file():
        pytest.skip(f"mdfA query missing: {_MDFA_QUERY}")
    spec = require_ready_model("of3p_confornet_pf0708")
    assert spec.confornet_ckpt is not None and spec.confornet_ckpt.is_file()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    calls: list[tuple[tuple[int, ...], str]] = []
    original = ConforNet.forward

    def _forward(self: ConforNet, x: torch.Tensor) -> torch.Tensor:
        calls.append((tuple(x.shape), str(ConforNetMode.PAIR_PRE)))
        return original(self, x)

    ConforNet.forward = _forward  # type: ignore[method-assign]
    try:
        _denoise, cond, n_atoms = load_of3p_trunk_and_conditioning(
            query_json=_MDFA_QUERY,
            checkpoint=of3_ckpt,
            device=device,
            cfg={
                "confornet_ckpt": spec.confornet_ckpt,
                "num_recycles": 0,
            },
        )
    finally:
        ConforNet.forward = original  # type: ignore[method-assign]

    assert n_atoms > 0
    assert cond.z is not None
    assert len(calls) >= 1
    pair_shape = calls[0][0]
    assert len(pair_shape) >= 3
    assert pair_shape[-2] == pair_shape[-3]
    assert torch.isfinite(cond.z).all()
