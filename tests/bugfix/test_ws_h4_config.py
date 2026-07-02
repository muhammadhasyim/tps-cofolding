"""Workstream H4 bugfix tests: config and compat helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from tps_cofolding.compat.sdp_backends import (
    configure_sdp_for_campaign,
    force_math_sdp_backends,
    is_td_potential_campaign_cfg,
    is_td_potential_control_param,
    math_sdpa_context,
)
from tps_cofolding.config import boltz_all_atom, cache_paths, yaml_config


# --- sdp_backends ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("control_param", "expected"),
    [
        ("td_potential", True),
        ("time_dependent_potential", True),
        ("TD_POTENTIAL", True),
        ("other", False),
        (None, False),
        ("", False),
    ],
)
def test_is_td_potential_control_param(control_param: str | None, expected: bool) -> None:
    assert is_td_potential_control_param(control_param) is expected


def test_is_td_potential_campaign_cfg_detects_nested_control_param() -> None:
    cfg = {
        "adjoint_sde": {
            "control_adapter": {"control_param": "td_potential"},
        },
    }
    assert is_td_potential_campaign_cfg(cfg) is True


@pytest.mark.parametrize(
    "cfg",
    [
        {},
        {"adjoint_sde": "not-a-mapping"},
        {"adjoint_sde": {"control_adapter": "not-a-mapping"}},
        {"adjoint_sde": {"control_adapter": {"control_param": "other"}}},
    ],
)
def test_is_td_potential_campaign_cfg_rejects_non_td(cfg: dict) -> None:
    assert is_td_potential_campaign_cfg(cfg) is False


def test_configure_sdp_for_campaign_noop_for_non_td() -> None:
    with patch(
        "tps_cofolding.compat.sdp_backends.force_math_sdp_backends"
    ) as mock_force:
        assert configure_sdp_for_campaign({}) is False
        mock_force.assert_not_called()


def test_configure_sdp_for_campaign_applies_math_kernel() -> None:
    cfg = {
        "adjoint_sde": {
            "control_adapter": {"control_param": "time_dependent_potential"},
        },
    }
    with patch(
        "tps_cofolding.compat.sdp_backends.force_math_sdp_backends"
    ) as mock_force:
        assert configure_sdp_for_campaign(cfg) is True
        mock_force.assert_called_once_with(reason="td_potential campaign")


def test_force_math_sdp_backends_configures_cuda_when_available() -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    force_math_sdp_backends(reason="unit test")
    assert torch.backends.cuda.flash_sdp_enabled() is False
    assert torch.backends.cuda.mem_efficient_sdp_enabled() is False
    assert torch.backends.cuda.math_sdp_enabled() is True


def test_math_sdpa_context_runs_without_error() -> None:
    import torch
    import torch.nn.functional as F

    q = torch.randn(1, 2, 4, requires_grad=True)
    k = torch.randn(1, 2, 4, requires_grad=True)
    v = torch.randn(1, 2, 4, requires_grad=True)

    with math_sdpa_context():
        out = F.scaled_dot_product_attention(q, k, v)
    assert out.shape == (1, 2, 4)


# --- boltz_all_atom --------------------------------------------------------------


def test_boltz_all_atom_enabled_defaults_false() -> None:
    assert boltz_all_atom.boltz_all_atom_enabled() is False
    assert boltz_all_atom.boltz_all_atom_enabled({}) is False


def test_boltz_all_atom_enabled_respects_explicit_true() -> None:
    assert boltz_all_atom.boltz_all_atom_enabled({"boltz_all_atom": True}) is True
    assert boltz_all_atom.boltz_all_atom_enabled({"system": {"boltz_all_atom": True}}) is True


def test_boltz_all_atom_enabled_respects_explicit_false() -> None:
    assert boltz_all_atom.boltz_all_atom_enabled({"boltz_all_atom": False}) is False


def test_configure_boltz_all_atom_env_sets_flag_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    monkeypatch.delenv("BOLTZ_ALL_ATOM", raising=False)
    assert boltz_all_atom.configure_boltz_all_atom_env({"boltz_all_atom": True}) is True
    assert os.environ["BOLTZ_ALL_ATOM"] == "1"


def test_configure_boltz_all_atom_env_clears_flag_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    monkeypatch.setenv("BOLTZ_ALL_ATOM", "1")
    assert boltz_all_atom.configure_boltz_all_atom_env({"boltz_all_atom": False}) is False
    assert "BOLTZ_ALL_ATOM" not in os.environ


def test_configure_boltz_all_atom_env_default_clears_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    monkeypatch.setenv("BOLTZ_ALL_ATOM", "1")
    assert boltz_all_atom.configure_boltz_all_atom_env() is False
    assert "BOLTZ_ALL_ATOM" not in os.environ


def test_configure_amoeba_yaml_for_all_atom() -> None:
    src = {"h_placement_device": "cuda", "other": 1}
    out_disabled = boltz_all_atom.configure_amoeba_yaml_for_all_atom(src, {})
    assert "all_atom_mode" not in out_disabled
    out_enabled = boltz_all_atom.configure_amoeba_yaml_for_all_atom(
        src,
        {"boltz_all_atom": True},
    )
    assert out_enabled["all_atom_mode"] is True
    assert out_enabled["other"] == 1
    assert "h_placement_device" not in out_enabled
    assert src["h_placement_device"] == "cuda"


def test_configure_mace_yaml_for_all_atom_preserves_existing_require_charges() -> None:
    src = {"require_charges": False, "model": "mace"}
    out = boltz_all_atom.configure_mace_yaml_for_all_atom(src, {})
    assert out["require_charges"] is False
    assert out["model"] == "mace"


def test_configure_mace_yaml_for_all_atom_defaults_require_charges() -> None:
    out = boltz_all_atom.configure_mace_yaml_for_all_atom({}, {"boltz_all_atom": True})
    assert out["require_charges"] is True


def test_configure_amber_yaml_for_all_atom() -> None:
    out = boltz_all_atom.configure_amber_yaml_for_all_atom(
        {"platform": "CUDA"},
        {"boltz_all_atom": True},
    )
    assert out["all_atom_mode"] is True
    assert out["platform"] == "CUDA"


def test_validate_mace_polar_requires_all_atom_is_noop() -> None:
    boltz_all_atom.validate_mace_polar_requires_all_atom({})


# --- cache_paths -----------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_cache_path_caches() -> None:
    cache_paths.repo_cache_root.cache_clear()
    yield
    cache_paths.repo_cache_root.cache_clear()


def test_repo_cache_root_default_under_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TPS_COFOLDING_CACHE_ROOT", raising=False)
    monkeypatch.delenv("GENAI_TPS_CACHE_ROOT", raising=False)
    root = cache_paths.repo_cache_root()
    assert root.name == ".cache"
    assert root.parent == cache_paths._detect_repo_root()


def test_repo_cache_root_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom = tmp_path / "my-cache"
    monkeypatch.setenv("TPS_COFOLDING_CACHE_ROOT", str(custom))
    assert cache_paths.repo_cache_root() == custom.resolve()


def test_repo_cache_root_genai_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom = tmp_path / "genai-cache"
    monkeypatch.delenv("TPS_COFOLDING_CACHE_ROOT", raising=False)
    monkeypatch.setenv("GENAI_TPS_CACHE_ROOT", str(custom))
    assert cache_paths.repo_cache_root() == custom.resolve()


def test_repo_boltz_cache_dir_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BOLTZ_CACHE", raising=False)
    monkeypatch.delenv("TPS_COFOLDING_CACHE_ROOT", raising=False)
    boltz_dir = cache_paths.repo_boltz_cache_dir()
    assert boltz_dir == (cache_paths.repo_cache_root() / "boltz").resolve()


def test_repo_boltz_cache_dir_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom = tmp_path / "boltz-cache"
    monkeypatch.setenv("BOLTZ_CACHE", str(custom))
    assert cache_paths.repo_boltz_cache_dir() == custom.resolve()


def test_detect_repo_root_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TPS_COFOLDING_REPO_ROOT", str(tmp_path))
    assert cache_paths._detect_repo_root() == tmp_path.resolve()


# --- yaml_config -----------------------------------------------------------------


def test_load_yaml_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("")
    assert yaml_config.load_yaml(path) == {}


def test_load_yaml_rejects_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n")
    with pytest.raises(TypeError, match="Expected YAML mapping"):
        yaml_config.load_yaml(path)


def test_load_yaml_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text("system:\n  name: test\n  steps: 3\n")
    cfg = yaml_config.load_yaml(path)
    assert cfg == {"system": {"name": "test", "steps": 3}}


def test_resolve_recipe_path_absolute_file(tmp_path: Path) -> None:
    recipe = tmp_path / "my_recipe.yaml"
    recipe.write_text("foo: bar\n")
    assert yaml_config.resolve_recipe_path(str(recipe)) == recipe.resolve()


def test_resolve_recipe_path_by_name_under_data_recipes(
    tmp_path: Path,
) -> None:
    recipes = tmp_path / "data" / "recipes"
    recipes.mkdir(parents=True)
    recipe = recipes / "demo.yaml"
    recipe.write_text("overlay: true\n")
    assert yaml_config.resolve_recipe_path("demo", repo_root=tmp_path) == recipe.resolve()


def test_resolve_recipe_path_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Training recipe not found"):
        yaml_config.resolve_recipe_path("missing-recipe", repo_root=tmp_path)


def test_load_recipe_campaign_without_recipe(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text("base: 1\n")
    assert yaml_config.load_recipe_campaign(campaign) == {"base": 1}


def test_load_recipe_campaign_deep_merges_recipe_overlay(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text(
        "system:\n"
        "  name: base\n"
        "  steps: 10\n"
        "keep: base\n"
    )
    recipe = tmp_path / "overlay.yaml"
    recipe.write_text(
        "system:\n"
        "  steps: 20\n"
        "  extra: recipe\n"
        "keep: overlay\n"
    )
    merged = yaml_config.load_recipe_campaign(campaign, recipe=recipe)
    assert merged == {
        "system": {"name": "base", "steps": 20, "extra": "recipe"},
        "keep": "overlay",
    }


def test_load_recipe_campaign_resolves_recipe_name(
    tmp_path: Path,
) -> None:
    recipes = tmp_path / "data" / "recipes"
    recipes.mkdir(parents=True)
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text("a: 1\n")
    recipe = recipes / "patch.yaml"
    recipe.write_text("b: 2\n")
    merged = yaml_config.load_recipe_campaign(campaign, recipe="patch", repo_root=tmp_path)
    assert merged == {"a": 1, "b": 2}


def test_load_recipe_campaign_does_not_mutate_source_files(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text("nested:\n  x: 1\n")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("nested:\n  y: 2\n")
    yaml_config.load_recipe_campaign(campaign, recipe=recipe)
    assert yaml_config.load_yaml(campaign) == {"nested": {"x": 1}}
    assert yaml_config.load_yaml(recipe) == {"nested": {"y": 2}}
