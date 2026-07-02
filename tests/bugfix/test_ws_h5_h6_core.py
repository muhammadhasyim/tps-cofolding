"""WS-H5/H6 bug audit: behavioral tests for core factory and inference helpers."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from tps_cofolding.core import boltz_interface, factory, time_embed
from tps_cofolding.core.inference import adjoint_rollout_factory, boltz_eval_session
from tps_cofolding.training.adjoint_symmetry import AdjointSymmetryConfig


# --- boltz_interface.py -------------------------------------------------------


def test_network_condition_kwargs_for_batch_none_returns_none() -> None:
    assert boltz_interface.network_condition_kwargs_for_batch(None, torch.zeros(4, 1, 3)) is None


def test_network_condition_kwargs_for_batch_session_style_sets_multiplicity() -> None:
    x_batch = torch.zeros(8, 10, 3)
    nck = {
        "s_trunk": torch.zeros(1, 5, 32),
        "multiplicity": 1,
    }
    out = boltz_interface.network_condition_kwargs_for_batch(nck, x_batch)
    assert out is not None
    assert out["multiplicity"] == 8
    assert out["s_trunk"].shape[0] == 1


def test_network_condition_kwargs_for_batch_micro_batch_sets_multiplicity_one() -> None:
    x_batch = torch.zeros(4, 10, 3)
    nck = {"s_trunk": torch.zeros(4, 5, 32)}
    out = boltz_interface.network_condition_kwargs_for_batch(nck, x_batch)
    assert out is not None
    assert out["multiplicity"] == 1


def test_network_condition_kwargs_for_batch_mismatch_raises() -> None:
    x_batch = torch.zeros(8, 10, 3)
    nck = {"s_trunk": torch.zeros(3, 5, 32)}
    with pytest.raises(RuntimeError, match="s_trunk batch dim"):
        boltz_interface.network_condition_kwargs_for_batch(nck, x_batch)


def test_network_condition_kwargs_for_rollout_eval_slices_expanded_trunk() -> None:
    x_batch = torch.zeros(1, 10, 3)
    nck = {
        "s_trunk": torch.arange(8).view(8, 1, 1).float(),
        "s_inputs": torch.arange(16).view(8, 2).float(),
        "feats": {"token_pad_mask": torch.ones(8, 4)},
        "diffusion_conditioning": {"pair_mask": torch.ones(8, 4, 4)},
        "multiplicity": 8,
    }
    out = boltz_interface.network_condition_kwargs_for_rollout_eval(nck, x_batch)
    assert out is not None
    assert out["multiplicity"] == 1
    assert out["s_trunk"].shape[0] == 1
    assert out["s_inputs"].shape[0] == 1
    assert out["feats"]["token_pad_mask"].shape[0] == 1
    assert out["diffusion_conditioning"]["pair_mask"].shape[0] == 1
    assert torch.allclose(out["s_trunk"], nck["s_trunk"][:1])


def test_network_condition_kwargs_for_rollout_eval_does_not_mutate_input() -> None:
    x_batch = torch.zeros(1, 10, 3)
    nck = {"s_trunk": torch.zeros(8, 5, 32), "multiplicity": 8}
    original_shape = nck["s_trunk"].shape
    boltz_interface.network_condition_kwargs_for_rollout_eval(nck, x_batch)
    assert nck["s_trunk"].shape == original_shape


def test_assert_boltz_batch_contract_accepts_session_style() -> None:
    coords = torch.zeros(8, 10, 3)
    nck = {
        "s_trunk": torch.zeros(1, 5, 32),
        "multiplicity": 8,
        "feats": {"token_pad_mask": torch.ones(1, 4)},
    }
    boltz_interface.assert_boltz_batch_contract(nck, coords)


def test_assert_boltz_batch_contract_rejects_mismatch() -> None:
    coords = torch.zeros(8, 10, 3)
    nck = {
        "s_trunk": torch.zeros(1, 5, 32),
        "multiplicity": 1,
        "feats": {"token_pad_mask": torch.ones(1, 4)},
    }
    with pytest.raises(AssertionError, match="s_trunk.shape\\[0\\]=1"):
        boltz_interface.assert_boltz_batch_contract(nck, coords)


def test_assert_boltz_batch_contract_validates_token_pad_mask() -> None:
    coords = torch.zeros(8, 10, 3)
    nck = {
        "s_trunk": torch.zeros(1, 5, 32),
        "multiplicity": 8,
        "feats": {"token_pad_mask": torch.ones(4, 4)},
    }
    with pytest.raises(AssertionError, match="token_pad_mask"):
        boltz_interface.assert_boltz_batch_contract(nck, coords)


# --- factory.py ----------------------------------------------------------------


@pytest.mark.parametrize(
    "architecture",
    ["boltz_endpoint", "edm_bare"],
)
def test_resolve_bm_architecture_accepts_supported(architecture: str) -> None:
    assert factory.resolve_bm_architecture({"architecture": architecture}) == architecture


@pytest.mark.parametrize(
    "architecture",
    ["boltz_endpoint_adapter", "boltz_endpoint_amber", "boltz_endpoint_phys", "unknown"],
)
def test_resolve_bm_architecture_rejects_legacy_or_unknown(architecture: str) -> None:
    with pytest.raises(ValueError):
        factory.resolve_bm_architecture({"architecture": architecture})


def test_apply_edm_bare_defaults_pins_bridge_matching_settings() -> None:
    bm_cfg: dict = {"architecture": "edm_bare", "control_adapter": {"enabled": True}}
    factory.apply_edm_bare_defaults(bm_cfg)
    assert bm_cfg["bm_loss_mode"] == "precond_head_fast"
    assert bm_cfg["bridge_sigma_sampling"] == "edm_log_normal"
    assert bm_cfg["train_control_adapter"] is False
    assert bm_cfg["control_adapter"]["enabled"] is False
    assert bm_cfg["rollout_sampler"] == "edm_bridge"
    assert bm_cfg["rollout_integrator"] == "heun"
    assert bm_cfg["rollout_n_sde_steps"] == 32


def test_apply_bm_architecture_defaults_marks_config_applied() -> None:
    bm_cfg = {"architecture": "boltz_endpoint"}
    arch = factory.apply_bm_architecture_defaults(bm_cfg)
    assert arch == "boltz_endpoint"
    assert bm_cfg["_architecture_defaults_applied"] is True
    assert bm_cfg["control_adapter"]["enabled"] is False


def test_apply_bms_training_defaults_noop_outside_bms_mode() -> None:
    sde_cfg = {"training_mode": "asbs", "corrector": {"enabled": True}}
    factory.apply_bms_training_defaults(sde_cfg)
    assert sde_cfg["corrector"]["enabled"] is True


def test_apply_bms_training_defaults_pins_bms_flags() -> None:
    sde_cfg = {"training_mode": "bms", "corrector": {"enabled": True}}
    factory.apply_bms_training_defaults(sde_cfg)
    assert sde_cfg["corrector"]["enabled"] is False
    assert sde_cfg["train_boltz_corrector"] is False
    assert sde_cfg["asbs"]["M_crt"] == 0
    assert sde_cfg["karras_head_mode"] == "boltz_y"


def test_apply_asbs_corrector_defaults_when_enabled() -> None:
    sde_cfg = {"corrector": {"enabled": True}}
    factory.apply_asbs_corrector_defaults(sde_cfg)
    assert sde_cfg["corrector"]["architecture"] == "boltz_endpoint_shared"
    assert sde_cfg["corrector"]["sigma_cond"] == "sigma_min"
    assert sde_cfg["train_boltz_corrector"] is True


def test_build_adjoint_symmetry_config_reads_nested_flag() -> None:
    cfg = {"symmetry": {"se3_augmentation": True}}
    sym = factory.build_adjoint_symmetry_config(cfg)
    assert isinstance(sym, AdjointSymmetryConfig)
    assert sym.se3_augmentation is True
    assert sym.enabled() is True


def test_ram_endpoint_adapter_defaults_for_endpoint_adjoint() -> None:
    out = factory.ram_endpoint_adapter_defaults({"enabled": False})
    assert out["control_param"] == "endpoint"
    assert out["use_blended_endpoint"] is False
    assert out["endpoint_self_conditioning"] is True
    assert out["force_fp32"] is True


def test_maybe_build_control_adapter_returns_none_when_disabled() -> None:
    cfg = {"control_adapter": {"enabled": False}}
    assert factory.maybe_build_control_adapter(cfg, torch.device("cpu")) is None


def test_validate_edm_bare_asbs_config_rejects_enabled_adapter() -> None:
    sde_cfg = {
        "control_adapter": {"enabled": True, "control_param": "edm_bare"},
        "corrector": {"enabled": True, "architecture": "boltz_endpoint_shared"},
    }
    with pytest.raises(ValueError, match="control_adapter.enabled=false"):
        factory._validate_edm_bare_asbs_config(sde_cfg)


def test_validate_bms_training_config_rejects_enabled_corrector() -> None:
    sde_cfg = {
        "training_mode": "bms",
        "corrector": {"enabled": True},
        "source": {},
    }
    with pytest.raises(ValueError, match="corrector.enabled=false"):
        factory._validate_bms_training_config(sde_cfg)


# --- time_embed.py -------------------------------------------------------------


def test_sinusoidal_time_embedding_rejects_non_positive_dim() -> None:
    with pytest.raises(ValueError, match="timestep_dim must be positive"):
        time_embed._sinusoidal_time_embedding(torch.tensor([0.5]), 0)


def test_sinusoidal_time_embedding_even_dim_shape_and_dtype() -> None:
    t = torch.tensor([0.0, 1.0], dtype=torch.float64)
    emb = time_embed._sinusoidal_time_embedding(t, 4)
    assert emb.shape == (2, 4)
    assert emb.dtype == torch.float64


def test_sinusoidal_time_embedding_odd_dim_pads_last_column() -> None:
    t = torch.tensor([0.5])
    emb = time_embed._sinusoidal_time_embedding(t, 5)
    assert emb.shape == (1, 5)
    assert emb[0, -1].item() == pytest.approx(0.0)


def test_sinusoidal_time_embedding_dim_one_returns_scalar_column() -> None:
    t = torch.tensor([0.25, 0.75])
    emb = time_embed._sinusoidal_time_embedding(t, 1)
    assert emb.shape == (2, 1)
    assert torch.allclose(emb.squeeze(-1), t.to(torch.float32))


def test_sinusoidal_time_embedding_zero_time_has_zero_sin_terms() -> None:
    emb = time_embed._sinusoidal_time_embedding(torch.zeros(1), 4)
    half = 4 // 2
    assert torch.allclose(emb[0, :half], torch.zeros(half))
    assert torch.allclose(emb[0, half:2 * half], torch.ones(half))


# --- adjoint_rollout_factory.py ------------------------------------------------


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        ({"rollout": {"use_fkc_opes": True, "use_tps_opes": True}}, "fkc_opes"),
        ({"rollout": {"use_tps_opes": True}}, "tps_opes"),
        ({}, "am_sde"),
    ],
)
def test_infer_default_sample_mode(cfg: dict, expected: str) -> None:
    assert adjoint_rollout_factory.infer_default_sample_mode(cfg) == expected


@pytest.mark.parametrize(
    ("rollout_cfg", "sde_cfg", "expected"),
    [
        ({"integrator": "euler"}, None, "euler"),
        ({}, {"integrator": "heun"}, "heun"),
        ({}, {}, "heun"),
    ],
)
def test_resolve_rollout_integrator_from_cfg(
    rollout_cfg: dict,
    sde_cfg: dict | None,
    expected: str,
) -> None:
    assert (
        adjoint_rollout_factory._resolve_rollout_integrator_from_cfg(
            rollout_cfg,
            sde_cfg,
        )
        == expected
    )


def test_resolve_rollout_integrator_from_cfg_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown integrator"):
        adjoint_rollout_factory._resolve_rollout_integrator_from_cfg(
            {"integrator": "rk4"},
            None,
        )


def test_build_opes_rollout_fn_requires_am_sde() -> None:
    cfg = {"rollout": {"use_tps_opes": True, "use_am_sde": False}}
    with pytest.raises(RuntimeError, match="requires rollout.use_am_sde: true"):
        adjoint_rollout_factory.build_opes_rollout_fn_from_cfg(
            cfg=cfg,
            sde_cfg={},
            sys_cfg={},
            bundle=MagicMock(),
            adapter=None,
            device=torch.device("cpu"),
            z_np=MagicMock(),
            cache=None,
            n_structures=1,
            sigma_max_ram=1.0,
            tau=1.0,
            offload_boltz=False,
            mode="tps_opes",
            controller=MagicMock(),
            schedule=MagicMock(),
            x_dirac=torch.zeros(1, 4, 3),
        )


def test_build_opes_rollout_fn_passes_integrator_from_sde_cfg() -> None:
    mock_bias_cv = MagicMock(return_value=(MagicMock(), MagicMock()))
    mock_build_tps = MagicMock(return_value=MagicMock())
    cfg = {"rollout": {"use_am_sde": True}}
    sde_cfg = {"integrator": "euler"}
    with patch.dict(
        sys.modules,
        {"tps_cofolding.training.rollout_opes": MagicMock(
            build_am_sde_tps_rollout_fn=mock_build_tps,
            build_opes_bias_and_cv_fn=mock_bias_cv,
            build_am_sde_tube_tps_rollout_fn=MagicMock(),
        )},
    ):
        adjoint_rollout_factory.build_opes_rollout_fn_from_cfg(
            cfg=cfg,
            sde_cfg=sde_cfg,
            sys_cfg={},
            bundle=MagicMock(),
            adapter=None,
            device=torch.device("cpu"),
            z_np=MagicMock(),
            cache=None,
            n_structures=2,
            sigma_max_ram=3.0,
            tau=0.5,
            offload_boltz=True,
            mode="tps_opes",
            controller=MagicMock(),
            schedule=MagicMock(),
            x_dirac=torch.zeros(1, 4, 3),
        )
    _, kwargs = mock_build_tps.call_args
    assert kwargs["integrator"] == "euler"


def test_mlip_backend_name_defaults_to_amber_gb_cuda() -> None:
    assert adjoint_rollout_factory._mlip_backend_name({}) == "amber_gb_cuda"


def test_mlip_backend_name_reads_system_block() -> None:
    cfg = {"system": {"mlip_backend": "mace"}}
    assert adjoint_rollout_factory._mlip_backend_name(cfg) == "mace"


# --- boltz_eval_session.py -----------------------------------------------------


def test_resolve_boltz_yaml_override_must_exist(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    with pytest.raises(FileNotFoundError, match="boltz_yaml override not found"):
        boltz_eval_session._resolve_boltz_yaml({}, tmp_path / "campaign.yaml", missing)


def test_resolve_boltz_yaml_requires_system_key(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text("system: {}\n")
    with pytest.raises(KeyError, match="system.boltz_yaml is required"):
        boltz_eval_session._resolve_boltz_yaml({}, campaign, None)


def test_resolve_boltz_yaml_finds_repo_relative_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    campaign_dir = repo / "data" / "campaigns" / "eval"
    campaign_dir.mkdir(parents=True)
    boltz_yaml = repo / "data" / "boltz_yamls" / "target.yaml"
    boltz_yaml.parent.mkdir(parents=True)
    boltz_yaml.write_text("x: 1\n")
    campaign = campaign_dir / "campaign.yaml"
    campaign.write_text("system:\n  boltz_yaml: data/boltz_yamls/target.yaml\n")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "tps_cofolding.core.inference.boltz_eval_session.repo_root",
        lambda: repo,
    )

    resolved = boltz_eval_session._resolve_boltz_yaml(
        {"boltz_yaml": "data/boltz_yamls/target.yaml"},
        campaign,
        None,
    )
    assert resolved == boltz_yaml.resolve()


def test_resolve_boltz_yaml_finds_campaign_relative_path(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "study"
    campaign_dir.mkdir()
    boltz_yaml = campaign_dir / "local_boltz.yaml"
    boltz_yaml.write_text("x: 1\n")
    campaign = campaign_dir / "campaign.yaml"
    campaign.write_text("system:\n  boltz_yaml: local_boltz.yaml\n")

    resolved = boltz_eval_session._resolve_boltz_yaml(
        {"boltz_yaml": "local_boltz.yaml"},
        campaign,
        None,
    )
    assert resolved == boltz_yaml.resolve()


def test_resolve_boltz_prep_dir_defaults_to_out_dir(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text("system: {}\n")
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    resolved = boltz_eval_session._resolve_boltz_prep_dir({}, campaign, out_dir)
    assert resolved == (out_dir / "boltz_prep").resolve()


def test_resolve_boltz_prep_dir_resolves_repo_relative_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    campaign_dir = repo / "data" / "campaigns" / "eval"
    campaign_dir.mkdir(parents=True)
    prep_dir = repo / "cache" / "boltz_prep" / "trypsin"
    prep_dir.mkdir(parents=True)
    campaign = campaign_dir / "campaign.yaml"
    campaign.write_text(
        "system:\n  boltz_prep_dir: cache/boltz_prep/trypsin\n",
    )

    monkeypatch.setattr(
        "tps_cofolding.core.inference.boltz_eval_session.repo_root",
        lambda: repo,
    )

    resolved = boltz_eval_session._resolve_boltz_prep_dir(
        {"boltz_prep_dir": "cache/boltz_prep/trypsin"},
        campaign,
        tmp_path / "out",
    )
    assert resolved == prep_dir.resolve()


def test_resolve_boltz_prep_dir_keeps_absolute_path(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text("system: {}\n")
    absolute = tmp_path / "absolute_prep"
    absolute.mkdir()
    resolved = boltz_eval_session._resolve_boltz_prep_dir(
        {"boltz_prep_dir": str(absolute)},
        campaign,
        tmp_path / "out",
    )
    assert resolved == absolute.resolve()


def test_load_adjoint_checkpoint_refuses_pretrained_only_v1() -> None:
    session = MagicMock()
    with pytest.raises(NotImplementedError, match="Checkpoint loading is disabled"):
        boltz_eval_session.load_adjoint_checkpoint(session, "/tmp/fake.pt")


def test_build_adjoint_inference_session_delegates_to_build_boltz_eval_session(
    tmp_path: Path,
) -> None:
    with patch.object(
        boltz_eval_session,
        "build_boltz_eval_session",
        return_value=MagicMock(),
    ) as mock_build:
        out = boltz_eval_session.build_adjoint_inference_session(
            tmp_path / "campaign.yaml",
            out_dir=tmp_path / "out",
            device="cpu",
        )
        mock_build.assert_called_once()
        assert out is mock_build.return_value


def test_adjoint_inference_session_alias_matches_boltz_eval_session() -> None:
    assert boltz_eval_session.AdjointInferenceSession is boltz_eval_session.BoltzEvalSession
