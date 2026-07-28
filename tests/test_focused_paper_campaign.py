"""Focused paper campaign registry and YAML resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from tps_cofolding.config.target_registry import FOCUSED_PAPER_TARGET_IDS, require_target


@pytest.mark.parametrize("target_id", FOCUSED_PAPER_TARGET_IDS)
def test_focused_targets_registered(target_id: str) -> None:
    spec = require_target(target_id)
    assert spec.manifest.is_file(), f"missing manifest for {target_id}"


def test_opes_yaml_names_align() -> None:
    from scripts.slurm.resolve_focused_cell import _opes_yaml

    chignolin = require_target("chignolin")
    opes = _opes_yaml(chignolin.campaign_yaml)
    assert opes.name == "oneopes_chignolin_opes_aggressive.yaml"
    assert opes.is_file()


def test_slc39_score_tempering_yaml_exists() -> None:
    path = Path("data/campaigns/studies/oneopes_slc39_score_tempering.yaml")
    assert path.is_file()


def test_opes_yamls_have_no_score_tempering_mode() -> None:
    import yaml

    studies = Path("data/campaigns/studies")
    for path in sorted(studies.glob("*_opes*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        replicas = data.get("replicas") or {}
        assert replicas.get("mode") != "score_tempering", path.name


def test_oneopes_cv_dump_import_without_boltz_runner() -> None:
    """Non-Boltz pixi envs must not pull boltz via tps_runner for CV dumps."""
    import importlib

    mod = importlib.import_module("tps_cofolding.evaluation.tps.oneopes_cv_dump")
    assert hasattr(mod, "try_write_replica0_cv_dump")


def test_retuned_opes_params_for_low_ess_targets() -> None:
    """Chignolin + slc39 OPES YAMLs use gentler bias after ESS/n retune."""
    import yaml

    chignolin = yaml.safe_load(
        Path("data/campaigns/studies/oneopes_chignolin_opes_aggressive.yaml").read_text(
            encoding="utf-8",
        ),
    )
    ch_params = chignolin["bias"]["params"]
    assert ch_params["barrier"] == pytest.approx(20.0)
    assert ch_params["biasfactor"] == pytest.approx(4.0)
    assert ch_params["max_bias_height_kbt"] == pytest.approx(1.0)
    assert ch_params["sigma"] == "ADAPTIVE"
    assert chignolin["study"]["fes"]["dump_grid_min"] == [2.5, 2.5]
    assert chignolin["study"]["fes"]["dump_grid_max"] == [9.0, 9.0]
    assert chignolin["study"]["fes"]["dump_n_bins"] == [160, 160]
    assert chignolin["study"]["fes"]["dump_sigma"] == pytest.approx([0.12, 0.12])
    assert ch_params["sigma_min"] == pytest.approx([0.05, 0.05])

    slc39 = yaml.safe_load(
        Path("data/campaigns/studies/oneopes_slc39_opes.yaml").read_text(
            encoding="utf-8",
        ),
    )
    sl_params = slc39["bias"]["params"]
    assert sl_params["barrier"] == pytest.approx(20.0)
    assert sl_params["biasfactor"] == pytest.approx(4.0)
    assert sl_params["max_bias_height_kbt"] == pytest.approx(1.0)
    assert sl_params["sigma"] == [0.12, 0.12]
    assert slc39["study"]["fes"]["dump_grid_max"] == [2.5, 2.5]


def test_focused_dump_sigma_at_least_bin_width() -> None:
    """dump_sigma must be usable as a KDE bandwidth (not SE-scale)."""
    import yaml

    paths = [
        Path("data/campaigns/studies/oneopes_chignolin_score_tempering_aggressive.yaml"),
        Path("data/campaigns/studies/oneopes_chignolin_opes_aggressive.yaml"),
        Path("data/campaigns/studies/oneopes_cryptic_score_tempering_aggressive.yaml"),
        Path("data/campaigns/studies/oneopes_mdd_1qy1_score_tempering.yaml"),
        Path("data/campaigns/studies/oneopes_mdd_1a9u_score_tempering.yaml"),
        Path("data/campaigns/studies/oneopes_slc39_score_tempering.yaml"),
    ]
    for path in paths:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        fes = data["study"]["fes"]
        lo = fes["dump_grid_min"]
        hi = fes["dump_grid_max"]
        bins = fes["dump_n_bins"]
        sigma = fes["dump_sigma"]
        for i, s in enumerate(sigma):
            bin_w = (float(hi[i]) - float(lo[i])) / float(bins[i])
            assert float(s) >= bin_w - 1e-12, (
                f"{path.name} dump_sigma[{i}]={s} < bin_width={bin_w}"
            )
