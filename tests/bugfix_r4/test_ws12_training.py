"""Round 4 WS12: training pool, precond stats, rollout steps, energy safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tps_cofolding.training.asbs_rollout_steps import resolve_n_sde_steps
from tps_cofolding.training.bm_target_pool import (
    filter_network_condition_kwargs,
    load_manifest_target_source_map,
)
from tps_cofolding.training.bms_precond_stats import (
    BmsControlPrecondConfig,
    BmsPrecondConfig,
)
from tps_cofolding.training.energy_safety import oracle_nabla_e


def test_load_manifest_target_source_map_skips_rows_without_name(tmp_path: Path) -> None:
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps([{"target_source": "plinder_holo"}, {"name": "a", "target_source": "rcsb"}]),
        encoding="utf-8",
    )
    out = load_manifest_target_source_map(manifest)
    assert out == {"a": "rcsb"}


def test_filter_network_condition_kwargs_accepts_dict_bundle() -> None:
    bundle = {"network_kwargs": {"s_trunk": torch.zeros(1), "noise": 1.0}}
    nck = filter_network_condition_kwargs(bundle)
    assert "s_trunk" in nck
    assert "noise" not in nck


def test_bms_precond_config_parses_yaml_false_log_stats() -> None:
    cfg = BmsPrecondConfig.from_mapping({"log_stats": "false"})
    assert cfg.log_stats is False


def test_bms_control_precond_config_parses_yaml_false_use_analytical() -> None:
    cfg = BmsControlPrecondConfig.from_mapping({"use_analytical_coeffs": "false"})
    assert cfg.use_analytical_coeffs is False


def test_resolve_n_sde_steps_treats_blank_string_as_missing() -> None:
    assert resolve_n_sde_steps({"n_sde_steps": ""}, None) == 64


def test_oracle_nabla_e_zeros_only_unsafe_batch_rows() -> None:
    def energy_fn(x: torch.Tensor) -> torch.Tensor:
        if x[0, 0, 0].item() > 100.0:
            raise ValueError("unsafe")
        return torch.zeros_like(x)

    x = torch.tensor([[[0.0, 0.0, 0.0]], [[999.0, 0.0, 0.0]]], dtype=torch.float32)
    out = oracle_nabla_e(x, energy_fn, mode="label", crash_dist=0.01)
    assert out.shape == x.shape
    assert torch.allclose(out[0], torch.zeros(1, 3))
    assert torch.allclose(out[1], torch.zeros(1, 3))
