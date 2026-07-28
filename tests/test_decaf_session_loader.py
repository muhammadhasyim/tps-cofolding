"""DeCAF session loader smoke tests."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from tps_cofolding.backends.decaf.boltz1_trunk import boltz1_trunk_to_network_kwargs


def test_boltz1_trunk_to_network_kwargs_keys() -> None:
    import torch

    feats = {
        "token_pad_mask": torch.ones(1, 4),
        "token_bonds": torch.zeros(1, 4, 4),
    }
    s_inputs = torch.randn(1, 4, 8)
    z_init = torch.randn(1, 4, 4, 16)
    model = MagicMock()
    model.input_embedder.return_value = s_inputs
    model.s_init.return_value = torch.randn(1, 4, 8)
    model.z_init_1.return_value = z_init
    model.z_init_2.return_value = z_init
    model.rel_pos.return_value = torch.zeros_like(z_init)
    model.token_bonds.return_value = torch.zeros_like(z_init)
    model.s_recycle.side_effect = lambda x: x
    model.z_recycle.side_effect = lambda x: x
    model.s_norm.side_effect = lambda x: x
    model.z_norm.side_effect = lambda x: x
    model.no_msa = True
    model.is_pairformer_compiled = False
    model.use_kernels = False
    s_out = torch.randn(1, 4, 8)
    z_out = torch.randn(1, 4, 4, 16)
    model.pairformer_module.return_value = (s_out, z_out)
    nck = boltz1_trunk_to_network_kwargs(model, feats, recycling_steps=0, multiplicity=1)
    assert set(nck.keys()) == {
        "s_inputs",
        "s_trunk",
        "z_trunk",
        "relative_position_encoding",
        "feats",
        "multiplicity",
    }


@pytest.mark.integration
@pytest.mark.slow
def test_build_decaf_session_smoke() -> None:
    pytest.importorskip("huggingface_hub")

    from tps_cofolding.backends.decaf.session import build_decaf_session
    from tps_cofolding.paths import repo_root

    yaml_path = repo_root() / "data" / "boltz_yamls" / "torchmd" / "chignolin.yaml"
    if not yaml_path.is_file():
        pytest.skip("chignolin boltz yaml missing")
    try:
        import torch
    except ImportError:
        pytest.skip("torch missing")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out = repo_root() / ".cache" / "decaf_smoke"
    session = build_decaf_session(
        yaml_path=yaml_path,
        cache=repo_root() / ".cache" / "decaf",
        boltz_run_dir=out / "boltz_results_chignolin",
        device=device,
        num_sampling_steps=4,
        multiplicity=1,
    )
    from tps_cofolding.backends.factory import build_tps_kernel_from_session

    kernel = build_tps_kernel_from_session(
        session, "decaf_boltz1", n_sde_steps=4, require_layout=False
    )
    path = kernel.generate_path(batch_size=1, score_scale=1.0)
    assert path.trajectory.ndim == 4
    assert torch.isfinite(path.terminal).all()
