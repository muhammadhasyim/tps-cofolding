"""Guardrails for the MEK1 dense stochastic-Heun score ladder."""

from __future__ import annotations

import pytest
import yaml

from scripts.generate_stochastic_heun_dense_yamls import (
    CRYPTIC_BIAS_CVS,
    CRYPTIC_DUMP_CVS,
    CRYPTIC_RG_GRID,
    CRYPTIC_RG_SIGMA,
    DEFAULT_TARGET_KL,
    LIGAND_ORIENTATION_DUMP_CVS,
    PROBE_GAMMAS,
    SYSTEM_SPECS,
    apply_local_explore,
    apply_regrow_exchange,
    apply_uncapped_explore,
    derive_dense_campaign,
    derive_oneopes_like_campaign,
    derive_probe_campaign,
    derive_tube_regrow_test_campaign,
    derive_tube_mw_exchange_test_campaign,
    derive_window_campaign,
    dense_yaml_path,
    load_dense_campaign,
    oneopes_like_yaml_path,
)
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaExchangeConfig,
    validate_score_tempering_config,
)
from tps_cofolding.evaluation.tps.tempering_ladder import adjacent_score_rung_kl
from scripts.dump_neighbour_rejection import neighbour_rejection_table
from tps_cofolding.paths import repo_root


def test_dense_yaml_exists() -> None:
    path = dense_yaml_path(root=repo_root())
    assert path.is_file(), f"missing {path}; run scripts/generate_stochastic_heun_dense_yamls.py"


def test_dense_campaign_uses_stochastic_heun_and_score_mode() -> None:
    campaign = load_dense_campaign(root=repo_root())
    assert campaign["rollout"]["integrator"] == "stochastic_heun"
    assert campaign["replicas"]["mode"] == "score_tempering"
    assert float(campaign["adjoint_sde"]["schedule_power"]) == pytest.approx(0.0)
    cfg = ReplicaExchangeConfig.from_dict(campaign["replicas"])
    validate_score_tempering_config(cfg, n_walkers_per_replica=1)


def test_dense_ladder_is_hotter_than_route_a_and_under_kl_budget() -> None:
    campaign = load_dense_campaign(root=repo_root())
    spec = SYSTEM_SPECS["mek1"]
    gammas = [float(c["score_scale"]) for c in campaign["replicas"]["configs"]]
    assert gammas[0] == pytest.approx(1.0)
    assert gammas[-1] == pytest.approx(spec.default_gamma_hot)
    # Live probe: γ=0.55 exploded the pocket CV, so the hot end sits at 0.70.
    assert gammas[-1] == pytest.approx(0.70)
    assert len(gammas) > 48
    for lo, hi in zip(gammas, gammas[1:], strict=False):
        kl = adjacent_score_rung_kl(lo, hi, spec.default_quadratic)
        assert kl <= DEFAULT_TARGET_KL + 1e-6, f"{lo} -> {hi} costs {kl:.3f} nats"


def test_dense_ladder_is_much_tighter_than_hot48() -> None:
    campaign = load_dense_campaign(root=repo_root())
    spec = SYSTEM_SPECS["mek1"]
    gammas = [float(c["score_scale"]) for c in campaign["replicas"]["configs"]]
    dense_delta = gammas[0] - gammas[1]
    hot48_delta = 0.55 / 47.0
    assert dense_delta < 0.3 * hot48_delta
    assert adjacent_score_rung_kl(gammas[0], gammas[1], spec.default_quadratic) < 1.1
    assert adjacent_score_rung_kl(1.0, 1.0 - hot48_delta, spec.default_quadratic) > 10.0


def test_ligand_systems_dump_orientation_cvs() -> None:
    """MEK1 / 1a9u dump lists include spherical ligand θ, φ for analysis."""
    root = repo_root()
    studies = root / "data" / "campaigns" / "studies"
    mek1_prod = yaml.safe_load(
        (studies / "oneopes_mek1_fzc_score_tempering_prod.yaml").read_text(encoding="utf-8"),
    )
    derived = derive_dense_campaign(mek1_prod, system="mek1")
    for name in LIGAND_ORIENTATION_DUMP_CVS:
        assert name in derived["study"]["fes"]["dump_cvs"]
        assert name in mek1_prod["study"]["fes"]["dump_cvs"]
    onea9u_prod = yaml.safe_load(
        (studies / "oneopes_mdd_1a9u_score_tempering_prod.yaml").read_text(encoding="utf-8"),
    )
    derived_1a9u = derive_dense_campaign(onea9u_prod, system="1a9u")
    for name in LIGAND_ORIENTATION_DUMP_CVS:
        assert name in derived_1a9u["study"]["fes"]["dump_cvs"]
        assert name in onea9u_prod["study"]["fes"]["dump_cvs"]
    for rel in (
        "oneopes_mek1_fzc_mw_r0x10.yaml",
        "oneopes_mek1_fzc_tube_regrow_test.yaml",
        "oneopes_mdd_1a9u_mw_r0x10.yaml",
    ):
        campaign = yaml.safe_load((studies / rel).read_text(encoding="utf-8"))
        dump = campaign["study"]["fes"]["dump_cvs"]
        for name in LIGAND_ORIENTATION_DUMP_CVS:
            assert name in dump, f"{rel} missing {name} in dump_cvs={dump}"


def test_derive_matches_committed_yaml() -> None:
    root = repo_root()
    prod = yaml.safe_load(
        (root / "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml").read_text(
            encoding="utf-8",
        ),
    )
    derived = derive_dense_campaign(prod)
    committed = load_dense_campaign(root=root)
    assert derived["name"] == committed["name"]
    assert derived["rollout"]["integrator"] == committed["rollout"]["integrator"]
    derived_g = [c["score_scale"] for c in derived["replicas"]["configs"]]
    committed_g = [c["score_scale"] for c in committed["replicas"]["configs"]]
    assert derived_g == committed_g


def test_system_registry_covers_five_boltz2_targets_with_class_explode_max() -> None:
    assert set(SYSTEM_SPECS) == {"chignolin", "mek1", "cryptic", "1a9u", "kinase"}
    assert SYSTEM_SPECS["chignolin"].explode_max == pytest.approx(20.0)
    assert SYSTEM_SPECS["mek1"].explode_max == pytest.approx(5.0)
    assert SYSTEM_SPECS["1a9u"].explode_max == pytest.approx(2.5)
    assert SYSTEM_SPECS["cryptic"].explode_max == pytest.approx(2.5)
    assert SYSTEM_SPECS["kinase"].explode_max == pytest.approx(4.0)
    assert SYSTEM_SPECS["chignolin"].default_gamma_hot == pytest.approx(0.85)
    assert SYSTEM_SPECS["mek1"].default_gamma_hot == pytest.approx(0.70)
    assert SYSTEM_SPECS["cryptic"].default_gamma_hot == pytest.approx(0.85)


def test_derive_chignolin_keeps_prod_cvs_and_uses_stochastic_heun() -> None:
    root = repo_root()
    prod = yaml.safe_load(
        (root / "data/campaigns/studies/oneopes_chignolin_score_tempering_prod.yaml").read_text(
            encoding="utf-8",
        ),
    )
    derived = derive_dense_campaign(
        prod,
        system="chignolin",
        quadratic=1.0e5,
        gamma_hot=0.85,
    )
    assert derived["name"] == "oneopes_chignolin_stochastic_heun_dense"
    assert derived["rollout"]["integrator"] == "stochastic_heun"
    assert derived["system"]["boltz_yaml"] == prod["system"]["boltz_yaml"]
    assert derived["study"]["fes"]["dump_cvs"] == prod["study"]["fes"]["dump_cvs"]
    gammas = [float(c["score_scale"]) for c in derived["replicas"]["configs"]]
    assert gammas[0] == pytest.approx(1.0)
    assert gammas[-1] == pytest.approx(0.85)
    assert derived["replicas"]["mode"] == "score_tempering"


def test_derive_cryptic_uses_prod_walls_and_kl_ladder() -> None:
    root = repo_root()
    prod = yaml.safe_load(
        (root / "data/campaigns/studies/oneopes_cryptic_score_tempering_prod.yaml").read_text(
            encoding="utf-8",
        ),
    )
    derived = derive_dense_campaign(
        prod,
        system="cryptic",
        quadratic=3.0e5,
        gamma_hot=0.70,
    )
    assert derived["name"] == "oneopes_cryptic_stochastic_heun_dense"
    assert derived["rollout"]["integrator"] == "stochastic_heun"
    # 1D occupancy / reweight stays on apo RMSD; bias is apo × Rg.
    assert derived["study"]["fes"]["grid_max"] == prod["study"]["fes"]["grid_max"]
    assert derived["study"]["fes"]["reweight_cv"] == "rmsd_to_apo"
    assert derived["bias"]["cvs"] == list(CRYPTIC_BIAS_CVS)
    assert derived["study"]["fes"]["dump_cvs"] == list(CRYPTIC_DUMP_CVS)
    assert "rmsd_to_holo" in derived["study"]["fes"]["dump_cvs"]
    assert derived["bias"]["cvs"] != prod["bias"]["cvs"]
    assert derived["study"]["fes"]["dump_grid_min"] == [0.0, CRYPTIC_RG_GRID[0]]
    assert derived["study"]["fes"]["dump_grid_max"] == [2.5, CRYPTIC_RG_GRID[1]]
    assert derived["bias"]["params"]["sigma"] == [0.15, CRYPTIC_RG_SIGMA]
    gammas = [float(c["score_scale"]) for c in derived["replicas"]["configs"]]
    assert gammas[-1] == pytest.approx(0.70)
    for lo, hi in zip(gammas, gammas[1:], strict=False):
        kl = adjacent_score_rung_kl(lo, hi, 3.0e5)
        assert kl <= 1.0 + 1e-6


def test_committed_cryptic_dense_yaml_matches_rmsd_rg_derive() -> None:
    root = repo_root()
    prod = yaml.safe_load(
        (root / "data/campaigns/studies/oneopes_cryptic_score_tempering_prod.yaml").read_text(
            encoding="utf-8",
        ),
    )
    derived = derive_dense_campaign(prod, system="cryptic")
    committed = load_dense_campaign(root=root, system="cryptic")
    assert committed["bias"]["cvs"] == list(CRYPTIC_BIAS_CVS)
    assert committed["study"]["fes"]["dump_cvs"] == list(CRYPTIC_DUMP_CVS)
    assert committed["bias"]["cvs"] == derived["bias"]["cvs"]
    assert committed["study"]["fes"]["dump_cvs"] == derived["study"]["fes"]["dump_cvs"]
    assert committed["study"]["fes"]["dump_grid_max"] == derived["study"]["fes"]["dump_grid_max"]
    assert committed["bias"]["params"]["sigma"] == derived["bias"]["params"]["sigma"]
    assert committed["replicas"]["configs"] == derived["replicas"]["configs"]


def test_derive_probe_campaign_uses_five_sparse_rungs() -> None:
    root = repo_root()
    prod = yaml.safe_load(
        (root / "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml").read_text(
            encoding="utf-8",
        ),
    )
    derived = derive_probe_campaign(prod, system="mek1")
    assert derived["rollout"]["integrator"] == "stochastic_heun"
    gammas = [float(c["score_scale"]) for c in derived["replicas"]["configs"]]
    assert gammas == list(PROBE_GAMMAS)
    assert derived["name"] == "oneopes_mek1_fzc_stochastic_heun_probe"


def test_derive_window_campaign_takes_hot_end_kl_rungs() -> None:
    root = repo_root()
    prod = yaml.safe_load(
        (root / "data/campaigns/studies/oneopes_cryptic_score_tempering_prod.yaml").read_text(
            encoding="utf-8",
        ),
    )
    derived = derive_window_campaign(
        prod,
        system="cryptic",
        quadratic=3.0e5,
        gamma_hot=0.70,
        n_window=12,
    )
    gammas = [float(c["score_scale"]) for c in derived["replicas"]["configs"]]
    assert gammas[0] == pytest.approx(1.0)
    assert gammas[-1] == pytest.approx(0.70)
    assert len(gammas) == 13
    assert derived["rollout"]["integrator"] == "stochastic_heun"
    for lo, hi in zip(gammas[1:], gammas[2:], strict=False):
        assert adjacent_score_rung_kl(lo, hi, 3.0e5) <= 1.0 + 1e-6


def test_regrow_compare_cells_use_slow_pace_and_occupancy_only_freeze() -> None:
    root = repo_root()
    stems = {
        "chignolin": "oneopes_chignolin_stochastic_heun_dense",
        "mek1": "oneopes_mek1_fzc_stochastic_heun_dense",
        "cryptic": "oneopes_cryptic_stochastic_heun_dense",
        "1a9u": "oneopes_mdd_1a9u_stochastic_heun_dense",
        "kinase": "oneopes_kinase_dfg_stochastic_heun_dense",
    }
    for stem in stems.values():
        for suffix in ("regrow", "regrow_path_weight"):
            name = f"{stem}_{suffix}.yaml"
            campaign = yaml.safe_load((root / "data/campaigns/studies" / name).read_text(encoding="utf-8"))
            assert int(campaign["bias"]["pace"]) == 100
            conv = campaign["study"]["opes_convergence_freeze"]
            assert conv["enabled"] is False
            params = campaign["bias"]["params"]
            assert float(params["compression_threshold"]) == pytest.approx(0.5)
            assert params["recursive_merge_off"] is True
            if suffix == "regrow_path_weight":
                assert params["deposit_weight_mode"] == "path_weight"


def test_dense_campaigns_enable_occupancy_freeze() -> None:
    root = repo_root()
    for key in SYSTEM_SPECS:
        campaign = load_dense_campaign(root=root, system=key)
        freeze = campaign["study"]["occupancy_freeze"]
        assert freeze["enabled"] is True
        assert int(freeze["n_bins"]) == 20
        assert float(freeze["r0_threshold"]) == pytest.approx(0.75)
        assert float(freeze["all_rung_threshold"]) == pytest.approx(0.15)
        assert int(freeze["check_interval"]) == 1
        assert int(campaign["study"]["collect_replica0_interval"]) == 1
        assert campaign["bias"]["params"]["update_until"] is None


def test_derive_ligand_cells_use_box_scaled_contact_sigma() -> None:
    root = repo_root()
    mek1 = derive_dense_campaign(
        yaml.safe_load(
            (root / "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml").read_text(
                encoding="utf-8",
            ),
        ),
        system="mek1",
    )
    a9u = derive_dense_campaign(
        yaml.safe_load(
            (root / "data/campaigns/studies/oneopes_mdd_1a9u_score_tempering_prod.yaml").read_text(
                encoding="utf-8",
            ),
        ),
        system="1a9u",
    )
    assert mek1["bias"]["params"]["sigma"] == [0.15, 18.0]
    assert mek1["bias"]["params"]["sigma_min"] == [0.05, 5.0]
    assert a9u["bias"]["params"]["sigma"] == [0.15, 5.0]
    assert a9u["bias"]["params"]["sigma_min"] == [0.05, 1.5]


def test_derive_dense_injects_occupancy_freeze() -> None:
    root = repo_root()
    prod = yaml.safe_load(
        (root / "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml").read_text(
            encoding="utf-8",
        ),
    )
    derived = derive_dense_campaign(prod)
    freeze = derived["study"]["occupancy_freeze"]
    assert freeze["enabled"] is True
    assert int(freeze["n_bins"]) == 20
    assert float(freeze["r0_threshold"]) == pytest.approx(0.75)
    conv = derived["study"]["opes_convergence_freeze"]
    assert conv["enabled"] is False
    params = derived["bias"]["params"]
    assert float(params["compression_threshold"]) == pytest.approx(0.5)
    assert params["recursive_merge_off"] is True
    assert int(derived["bias"]["pace"]) == 100


def test_dense_yaml_path_is_per_system() -> None:
    root = repo_root()
    assert dense_yaml_path(root=root).name == "oneopes_mek1_fzc_stochastic_heun_dense.yaml"
    assert (
        dense_yaml_path(root=root, system="chignolin").name
        == "oneopes_chignolin_stochastic_heun_dense.yaml"
    )
    assert (
        dense_yaml_path(root=root, system="cryptic").name
        == "oneopes_cryptic_stochastic_heun_dense.yaml"
    )


def test_derive_oneopes_like_chignolin_is_short_local_stack() -> None:
    root = repo_root()
    prod = yaml.safe_load(
        (root / "data/campaigns/studies/oneopes_chignolin_score_tempering_prod.yaml").read_text(
            encoding="utf-8",
        ),
    )
    derived = derive_oneopes_like_campaign(prod, system="chignolin", n_aux=1, n_hot=8)
    gammas = [float(c["score_scale"]) for c in derived["replicas"]["configs"]]
    assert gammas[0] == pytest.approx(1.0)
    assert gammas[1] == pytest.approx(1.0)
    assert len(gammas) <= 16
    assert gammas[-1] == pytest.approx(SYSTEM_SPECS["chignolin"].default_gamma_hot)
    assert derived["bias"]["params"]["local_explore"] is True
    assert derived["bias"]["params"]["oneopes_mode"] == "oneopes_multicv"
    assert derived["bias"]["params"]["aux_cvs"] == ["rg"]
    assert derived["bias"]["params"]["update_until"] is None
    freeze = derived["study"]["occupancy_freeze"]
    assert freeze["enabled"] is True
    assert float(freeze["r0_threshold"]) == pytest.approx(0.5)
    assert derived["study"]["fes"]["estimator"] == "mbar"
    assert derived["study"]["terminal_reshoot_dgamma"] == pytest.approx(0.05)
    cfg = ReplicaExchangeConfig.from_dict(derived["replicas"])
    validate_score_tempering_config(cfg, n_walkers_per_replica=1)
    path = oneopes_like_yaml_path(root=root, system="chignolin")
    assert path.name == "oneopes_chignolin_stochastic_heun_oneopes_like.yaml"
    assert path.is_file(), f"missing {path}; run with --oneopes-like"
    committed = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert committed["name"] == derived["name"]
    assert committed["replicas"] == derived["replicas"]
    assert committed["bias"]["params"]["local_explore"] is True
    assert committed["study"]["terminal_reshoot_dgamma"] == pytest.approx(0.05)


def test_derive_tube_regrow_test_uses_mw_r0x10_with_tube_and_regrow() -> None:
    root = repo_root()
    dense = load_dense_campaign(root=root, system="1a9u")
    derived = derive_tube_regrow_test_campaign(dense, system="1a9u", base_walkers=10)
    assert derived["name"] == "oneopes_mdd_1a9u_tube_regrow_test"
    assert derived["study"]["tube_prob"] == pytest.approx(1.0)
    assert derived["study"]["fes"]["model_fes"]["tempering_mode"] == "mw"
    replicas = derived["replicas"]
    assert replicas["mode"] == "mw"
    assert replicas["bias_sharing"] == "per_group"
    assert replicas["exchange_interval"] == 0
    assert int(replicas["configs"][0]["n_walkers"]) == 10
    regrow = replicas["regrow_exchange"]
    assert regrow["pair_schedule"] == "staggered_neighbor"
    assert int(regrow["regrow_pair_batch"]) == 70
    cfg = ReplicaExchangeConfig.from_dict(replicas)
    assert cfg.mode == "mw"
    assert cfg.replicas[0].n_walkers == 10


def test_derive_tube_mw_exchange_test_uses_mw_exchange_not_regrow() -> None:
    root = repo_root()
    dense = load_dense_campaign(root=root, system="mek1")
    derived = derive_tube_mw_exchange_test_campaign(dense, system="mek1", base_walkers=10)
    assert derived["name"] == "oneopes_mek1_fzc_tube_mw_exchange_test"
    assert derived["study"]["tube_prob"] == pytest.approx(1.0)
    replicas = derived["replicas"]
    assert replicas["mode"] == "mw"
    assert replicas["bias_sharing"] == "global"
    assert replicas["exchange_interval"] == 1
    assert "regrow_exchange" not in replicas
    assert int(replicas["configs"][0]["n_walkers"]) == 10
    assert derived["bias"]["pace"] == 50
    assert derived["bias"]["params"]["deposit_weight_mode"] == "vanilla"


def test_derive_tube_mw_exchange_test_for_1a9u() -> None:
    root = repo_root()
    dense = load_dense_campaign(root=root, system="1a9u")
    derived = derive_tube_mw_exchange_test_campaign(dense, system="1a9u", base_walkers=10)
    assert derived["name"] == "oneopes_mdd_1a9u_tube_mw_exchange_test"
    assert derived["study"]["tube_prob"] == pytest.approx(1.0)
    assert derived["study"]["reshuffle_prob"] == pytest.approx(0.0)
    replicas = derived["replicas"]
    assert replicas["mode"] == "mw"
    assert replicas["bias_sharing"] == "global"
    assert replicas["exchange_interval"] == 1
    assert "regrow_exchange" not in replicas
    assert int(replicas["configs"][0]["n_walkers"]) == 10
    assert derived["bias"]["params"]["deposit_weight_mode"] == "vanilla"
    yaml_path = root / "data" / "campaigns" / "studies" / f"{derived['name']}.yaml"
    assert yaml_path.is_file(), f"missing generated YAML {yaml_path}"


def test_neighbour_rejection_table_ignores_regrow_moves() -> None:
    rows = neighbour_rejection_table(
        [
            {"move": "exchange", "replica_pair": (0, 1), "accepted": True},
            {"move": "exchange", "replica_pair": (0, 1), "accepted": False},
            {"move": "regrow_guided", "replica_pair": (0, 57), "accepted": True},
        ]
    )
    assert rows == [
        {"pair": [0, 1], "n_try": 2, "n_accept": 1, "accept": 0.5, "reject": 0.5},
    ]


def test_cryptic_rg_dump_grid_matches_live_nm_cv() -> None:
    # Native apo Rg is 21.55 Å = 2.155 in the live CV. The old (12, 32) box
    # was Å-scaled and missed every sample.
    assert CRYPTIC_RG_GRID[0] < 2.155 < CRYPTIC_RG_GRID[1]
    assert CRYPTIC_RG_GRID[0] < 3.8 < CRYPTIC_RG_GRID[1]
    assert CRYPTIC_RG_GRID[1] <= 8.0


def test_cryptic_explore_sibling_has_no_hill_cap() -> None:
    path = (
        repo_root()
        / "data"
        / "campaigns"
        / "studies"
        / "oneopes_cryptic_stochastic_heun_dense_explore.yaml"
    )
    assert path.is_file(), f"missing {path}"
    campaign = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "regrow_exchange" not in (campaign.get("replicas") or {})
    cfg = ReplicaExchangeConfig.from_dict(campaign["replicas"])
    assert cfg.regrow_exchange is None
    cap = (campaign.get("bias") or {}).get("params", {}).get("max_bias_height_kbt")
    assert cap is None or float(cap) > 10.0
    cryptic = yaml.safe_load(
        (repo_root() / "data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense.yaml").read_text(
            encoding="utf-8",
        )
    )
    assert [c["score_scale"] for c in campaign["replicas"]["configs"]] == [
        c["score_scale"] for c in cryptic["replicas"]["configs"]
    ]
    assert campaign["study"]["fes"]["dump_grid_min"] == [0.0, CRYPTIC_RG_GRID[0]]
    assert campaign["study"]["fes"]["dump_grid_max"] == [2.5, CRYPTIC_RG_GRID[1]]


def test_committed_dense_yaml_has_no_regrow_block() -> None:
    campaign = load_dense_campaign(root=repo_root())
    assert "regrow_exchange" not in campaign["replicas"]
    cfg = ReplicaExchangeConfig.from_dict(campaign["replicas"])
    assert cfg.regrow_exchange is None


def test_apply_regrow_exchange_parses() -> None:
    campaign = load_dense_campaign(root=repo_root())
    campaign = apply_regrow_exchange(campaign, mode="guided", guide_lambda_cold=0.05)
    cfg = ReplicaExchangeConfig.from_dict(campaign["replicas"])
    assert cfg.regrow_exchange is not None
    assert cfg.regrow_exchange.mode == "guided"
    assert cfg.regrow_exchange.pair_schedule == "staggered_neighbor"
    assert cfg.regrow_exchange.regrow_pair_batch == 12


def test_cryptic_local_explore_sibling_is_unshared_and_uncapped() -> None:
    path = (
        repo_root()
        / "data"
        / "campaigns"
        / "studies"
        / "oneopes_cryptic_stochastic_heun_dense_local_explore.yaml"
    )
    assert path.is_file(), f"missing {path}"
    campaign = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert campaign["bias"]["params"]["local_explore"] is True
    assert "regrow_exchange" not in (campaign.get("replicas") or {})
    assert "terminal_reshoot_dgamma" not in (campaign.get("study") or {})
    cap = (campaign.get("bias") or {}).get("params", {}).get("max_bias_height_kbt")
    assert cap is not None and float(cap) == pytest.approx(1.0)
    cryptic = load_dense_campaign(root=repo_root(), system="cryptic")
    assert [c["score_scale"] for c in campaign["replicas"]["configs"]] == [
        c["score_scale"] for c in cryptic["replicas"]["configs"]
    ]
    assert campaign["study"]["fes"]["dump_grid_min"] == [0.0, CRYPTIC_RG_GRID[0]]
    assert campaign["study"]["fes"]["dump_grid_max"] == [2.5, CRYPTIC_RG_GRID[1]]


def test_dense_ab_siblings_exist_for_every_system() -> None:
    root = repo_root()
    studies = root / "data" / "campaigns" / "studies"
    for key, spec in SYSTEM_SPECS.items():
        dense = load_dense_campaign(root=root, system=key)
        local_path = studies / f"{spec.dense_yaml.replace('.yaml', '')}_local_explore.yaml"
        regrow_path = studies / f"{spec.dense_yaml.replace('.yaml', '')}_regrow.yaml"
        assert local_path.is_file(), f"missing {local_path}"
        assert regrow_path.is_file(), f"missing {regrow_path}"
        local = yaml.safe_load(local_path.read_text(encoding="utf-8"))
        regrow = yaml.safe_load(regrow_path.read_text(encoding="utf-8"))
        assert local["bias"]["params"]["local_explore"] is True
        assert "regrow_exchange" not in (local.get("replicas") or {})
        assert "regrow_exchange" in (regrow.get("replicas") or {})
        assert float(local["study"]["occupancy_freeze"]["r0_threshold"]) == pytest.approx(0.75)
        assert float(regrow["study"]["occupancy_freeze"]["r0_threshold"]) == pytest.approx(0.75)
        if key == "cryptic":
            assert local["bias"]["params"]["sigma"] == [0.15, CRYPTIC_RG_SIGMA]
            assert float(CRYPTIC_RG_SIGMA) < 0.20
        elif key == "mek1":
            assert local["bias"]["params"]["sigma"] == [0.15, 18.0]
        elif key == "1a9u":
            assert local["bias"]["params"]["sigma"] == [0.15, 5.0]
        dense_g = [c["score_scale"] for c in dense["replicas"]["configs"]]
        assert [c["score_scale"] for c in local["replicas"]["configs"]] == dense_g
        assert [c["score_scale"] for c in regrow["replicas"]["configs"]] == dense_g


def test_apply_local_explore_drops_regrow_keeps_hill_cap() -> None:
    campaign = load_dense_campaign(root=repo_root(), system="cryptic")
    campaign = apply_regrow_exchange(campaign, mode="guided")
    campaign = apply_local_explore(campaign)
    assert campaign["bias"]["params"]["local_explore"] is True
    assert float(campaign["bias"]["params"]["max_bias_height_kbt"]) == pytest.approx(1.0)
    assert "regrow_exchange" not in campaign["replicas"]
    assert campaign["name"].endswith("_local_explore")
    shared = apply_uncapped_explore(load_dense_campaign(root=repo_root(), system="cryptic"))
    assert "local_explore" not in shared["bias"]["params"]
    assert shared["name"].endswith("_explore")
