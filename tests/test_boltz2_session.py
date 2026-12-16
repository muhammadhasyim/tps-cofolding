"""The Boltz-2 session builder: what it calls, in which order, with which arguments, and what it refuses.

The model load is replaced by a stub, so the test needs neither the weights nor a GPU.
"""
from __future__ import annotations

import dataclasses
import random
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz2 import session as session_mod
from tps_cofolding.backends.boltz2.session import Boltz2Session, build_boltz2_session, resolve_n_sde_steps
from tps_cofolding.campaign.load import load_yaml
from tps_cofolding.diffusion import seeds as random_seeds

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "reproduce" / "campaigns" / "matrix" / "oneopes_chignolin_opes_metad.yaml"
ATOMIC_NUMBERS = np.array([7, 6, 6, 8, 1, 0, 0], dtype=np.int64)

needs_campaign = pytest.mark.skipif(not CAMPAIGN.is_file(), reason="the reproduction inputs are not in this tree")


def _stub_bundle() -> types.SimpleNamespace:
    diffusion = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(0.5))
    diffusion.train()
    network_kwargs = {
        "s_inputs": torch.zeros(2),
        "s_trunk": torch.zeros(2),
        "s_atom": None,
        "feats": {"atom_pad_mask": torch.ones(1, 7)},
        "multiplicity": 1,
        "diffusion_conditioning": {"q": torch.ones(1)},
        "z": torch.zeros(2),
        "relative_position_encoding": torch.zeros(1),
    }
    return types.SimpleNamespace(
        batch={"ref_element": object()},
        atom_mask=torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]]),
        network_kwargs=network_kwargs,
        core=types.SimpleNamespace(diffusion=diffusion),
    )


@pytest.fixture
def recorded(monkeypatch, tmp_path):
    """Replace everything the builder calls by recording stubs; return the list of calls and the stub bundle."""
    calls: list[tuple[str, tuple, dict]] = []
    bundle = _stub_bundle()

    def build(**kwargs):
        calls.append(("build_boltz_inference_session", (), kwargs))
        return bundle

    def seed_all(seed):
        calls.append(("seed_all", (seed,), {}))
        random_seeds.seed_all(seed)

    def atomic_numbers(batch):
        calls.append(("atomic_numbers_from_boltz_batch", (batch,), {}))
        return ATOMIC_NUMBERS.copy()

    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path / "boltz_cache"))
    monkeypatch.setattr("tps_cofolding.backends.boltz2.inference.build_boltz_inference_session", build)
    monkeypatch.setattr(
        "tps_cofolding.backends.boltz2.runtime_env.configure_runtime_defaults",
        lambda: calls.append(("configure_runtime_defaults", (), {})),
    )
    monkeypatch.setattr(session_mod, "seed_all", seed_all)
    monkeypatch.setattr(
        torch, "set_float32_matmul_precision", lambda mode: calls.append(("set_float32_matmul_precision", (mode,), {}))
    )
    monkeypatch.setattr("tps_cofolding.backends.boltz2.network_kwargs.atomic_numbers_from_boltz_batch", atomic_numbers)
    return calls, bundle


@needs_campaign
def test_call_order_and_model_load_arguments(recorded, tmp_path, monkeypatch):
    calls, bundle = recorded
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = load_yaml(CAMPAIGN)

    session = build_boltz2_session(CAMPAIGN, out_dir=tmp_path, device="cpu", cfg=cfg, seed=11, multiplicity=1)

    assert [name for name, _, _ in calls] == [
        "configure_runtime_defaults",
        "seed_all",
        "build_boltz_inference_session",
        "atomic_numbers_from_boltz_batch",
    ]
    assert calls[1][1] == (11,)
    assert calls[2][2] == {
        "yaml_path": ROOT / "reproduce" / "inputs" / "boltz" / "chignolin.yaml",
        "cache": tmp_path / "boltz_cache",
        "boltz_prep_dir": ROOT / "reproduce" / "data" / "boltz_prep" / "torchmd",
        "device": torch.device("cpu"),
        "diffusion_steps": 200,
        "recycling_steps": 3,
        "activation_checkpointing": True,
        "inference_dtype": torch.bfloat16,
        "compile_model": True,
        "compile_mode": "reduce-overhead",
        "compile_batch_pad": None,
        "boltz_all_atom": False,
        "extend_all_atom": False,
        "use_msa_server": True,
        "msa_server_url": "https://api.colabfold.com",
        "multiplicity": 1,
        "feats_perturbation": None,
        "z_affine_fn": None,
        "ccd_cif_path": None,
    }
    assert calls[3][1] == (bundle.batch,)

    assert isinstance(session, Boltz2Session)
    assert [f.name for f in dataclasses.fields(session)] == [
        "cfg", "yaml_path", "bundle", "atom_mask", "z_np", "n_real", "device",
        "network_condition_kwargs", "recycling_steps", "n_sde_steps", "cache",
    ]
    assert session.cfg is cfg
    assert session.yaml_path == CAMPAIGN
    assert session.bundle is bundle
    assert torch.equal(session.atom_mask, bundle.atom_mask)
    assert np.array_equal(session.z_np, ATOMIC_NUMBERS)
    assert session.n_real == 5
    assert session.device == torch.device("cpu")
    assert list(session.network_condition_kwargs) == [
        "s_inputs", "s_trunk", "s_atom", "feats", "multiplicity", "diffusion_conditioning",
    ]
    assert all(session.network_condition_kwargs[k] is bundle.network_kwargs[k] for k in session.network_condition_kwargs)
    assert session.recycling_steps == 3
    assert session.n_sde_steps == 200
    assert session.cache == tmp_path / "boltz_cache"


@needs_campaign
def test_score_network_is_left_in_eval_mode(recorded, tmp_path):
    _, bundle = recorded
    assert bundle.core.diffusion.training
    build_boltz2_session(CAMPAIGN, out_dir=tmp_path, device="cpu")
    assert not any(m.training for m in bundle.core.diffusion.modules())


@needs_campaign
def test_nothing_draws_random_numbers_after_the_seed(recorded, tmp_path):
    build_boltz2_session(CAMPAIGN, out_dir=tmp_path, device="cpu", seed=5)
    after = (random.random(), float(np.random.rand()), float(torch.rand(())))
    random_seeds.seed_all(5)
    assert after == (random.random(), float(np.random.rand()), float(torch.rand(())))


@needs_campaign
def test_matmul_precision_is_set_before_the_seed_when_cuda_is_available(recorded, tmp_path, monkeypatch):
    calls, _ = recorded
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    build_boltz2_session(CAMPAIGN, out_dir=tmp_path, device="cpu", seed=5)
    assert [name for name, _, _ in calls][:3] == [
        "configure_runtime_defaults", "set_float32_matmul_precision", "seed_all",
    ]
    assert calls[1][1] == ("high",)


@needs_campaign
def test_walker_count_argument_wins_over_the_file_and_is_validated(recorded, tmp_path):
    calls, _ = recorded
    cfg = load_yaml(CAMPAIGN)
    cfg["system"]["tps_walkers"] = 4
    build_boltz2_session(CAMPAIGN, out_dir=tmp_path, device="cpu", cfg=cfg)
    build_boltz2_session(CAMPAIGN, out_dir=tmp_path, device="cpu", cfg=cfg, multiplicity=9)
    builds = [kw for name, _, kw in calls if name == "build_boltz_inference_session"]
    assert [kw["multiplicity"] for kw in builds] == [4, 9]
    with pytest.raises(ValueError, match="must be >= 1"):
        build_boltz2_session(CAMPAIGN, out_dir=tmp_path, device="cpu", cfg=cfg, multiplicity=0)


@pytest.mark.parametrize(
    ("section", "key", "value", "named"),
    [
        ("system", "denoiser_variant", "ipa", "system.denoiser_variant"),
        ("system", "denoiser_variant", {"variant": "equiformer"}, "system.denoiser_variant"),
        ("system", "boltz_ipa_endpoint", True, "system.boltz_ipa_endpoint"),
        ("adjoint_sde", "training_mode", "bms", "adjoint_sde.training_mode"),
        ("adjoint_sde", "control_adapter", {"enabled": True}, "adjoint_sde.control_adapter"),
        ("bridge_matching", "control_adapter", {"enabled": True}, "bridge_matching.control_adapter"),
    ],
)
def test_settings_of_the_training_code_are_refused_before_anything_runs(recorded, tmp_path, section, key, value, named):
    calls, _ = recorded
    cfg = {"system": {"boltz_yaml": "missing.yaml"}, section: {}}
    cfg[section][key] = value
    with pytest.raises(ValueError, match=named.replace(".", r"\.")):
        build_boltz2_session(tmp_path / "run.yaml", out_dir=tmp_path, device="cpu", cfg=cfg, seed=3)
    assert calls == []


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("system", "boltz_ipa_endpoint", False),
        ("system", "denoiser_variant", None),
        ("adjoint_sde", "training_mode", ""),
        ("adjoint_sde", "control_adapter", {"enabled": False}),
        ("adjoint_sde", "control_adapter", {}),
    ],
)
def test_switched_off_training_settings_are_accepted(section, key, value):
    cfg = {"system": {}, section: {}}
    cfg[section][key] = value
    session_mod._refuse_unsupported_settings(cfg)


def test_resolve_n_sde_steps():
    assert resolve_n_sde_steps(None, None) == 64
    assert resolve_n_sde_steps({"n_sde_steps": 200}, {"n_sde_steps": 100}) == 200
    assert resolve_n_sde_steps({}, {"n_sde_steps": "100"}) == 100
    assert resolve_n_sde_steps({"n_sde_steps": " "}, {}) == 64


@needs_campaign
def test_boltz_method_and_use_potentials_forward_when_configured(recorded, tmp_path, monkeypatch):
    calls, _ = recorded
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = load_yaml(CAMPAIGN)
    cfg["system"] = {
        **dict(cfg.get("system") or {}),
        "boltz_method": "X-RAY DIFFRACTION",
        "boltz_use_potentials": True,
    }
    build_boltz2_session(CAMPAIGN, out_dir=tmp_path, device="cpu", cfg=cfg, seed=7, multiplicity=1)
    kwargs = calls[2][2]
    assert kwargs["override_method"] == "x-ray diffraction"
    assert kwargs["use_potentials"] is True
