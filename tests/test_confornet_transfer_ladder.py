"""Transfer-ladder ranking and two-state diversity metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.confornet_transfer_ladder import (
    SOURCE_ID,
    TransferRung,
    diversity_index,
    estimate_rmsd_plane_fes,
    hypothesis_decay,
    load_ladder,
    load_rmsd_by_state,
    plot_ladder_fes_grid,
    score_ladder,
    score_rung,
    tm_distance,
    two_state_fractions,
    write_rmsd_plane_fes,
)


def test_source_is_first_rung() -> None:
    ladder = load_ladder()
    assert ladder[0].target_id == SOURCE_ID
    assert ladder[0].tm_avg == 1.0
    assert tm_distance(ladder[0].tm_avg) == 0.0


def test_five_rungs_monotone_in_tm_distance() -> None:
    ladder = load_ladder()
    assert len(ladder) == 5
    dists = [r.tm_distance for r in ladder]
    assert dists == sorted(dists)
    assert ladder[-1].group != "membrane" or ladder[-1].tm_avg < 0.35
    assert ladder[-1].tm_distance > ladder[-2].tm_distance


def test_far_rung_is_eftu_apo_holo() -> None:
    far = load_ladder()[-1]
    assert far.target_id == "P60338"
    assert far.group == "crypticpocket"
    assert far.tau_a == 1.0


def test_diversity_index_balanced_and_collapsed() -> None:
    assert diversity_index(0.5, 0.5) == 1.0
    assert diversity_index(1.0, 0.0) == 0.0
    assert diversity_index(0.0, 0.0) == 0.0
    assert abs(diversity_index(0.8, 0.2) - 0.4) < 1e-12


def test_two_state_fractions_use_tau() -> None:
    rmsd = np.array(
        [
            [0.5, 4.0],
            [0.4, 3.5],
            [3.8, 0.6],
            [4.0, 0.5],
        ],
        dtype=np.float64,
    )
    f0, f1 = two_state_fractions(rmsd, taus=(2.0, 2.0))
    assert f0 == 0.5
    assert f1 == 0.5


def test_score_rung_reports_both_states() -> None:
    rng = np.random.default_rng(0)
    near0 = np.column_stack([rng.uniform(0.0, 1.0, 40), rng.uniform(3.0, 5.0, 40)])
    near1 = np.column_stack([rng.uniform(3.0, 5.0, 40), rng.uniform(0.0, 1.0, 40)])
    rmsd = np.vstack([near0, near1])
    scored = score_rung(rmsd, tau_a=2.0, budget=20, n_boot=50, seed=0)
    assert scored.diversity_index > 0.8
    assert scored.both_states_coverage > 0.8
    assert scored.frac_state_0 > 0.3
    assert scored.frac_state_1 > 0.3


def test_hypothesis_decay_detects_loss_of_diversity() -> None:
    rungs = [
        TransferRung(
            target_id=f"r{i}",
            group="membrane",
            tm_avg=tm,
            tm_distance=tm_distance(tm),
            usalign_seq_id=0.2,
            tau_a=2.0,
            trained_state_ref="6QV1_B",
            state_refs=("a", "b"),
        )
        for i, tm in enumerate((1.0, 0.94, 0.89, 0.82, 0.27))
    ]
    # Diversity collapses as TM-distance grows.
    rmsds = []
    for i, _rung in enumerate(rungs):
        n = 80
        p_other = max(0.0, 0.5 - 0.12 * i)
        n1 = int(round(n * p_other))
        n0 = n - n1
        block0 = np.column_stack([np.full(n0, 0.4), np.full(n0, 4.0)])
        block1 = np.column_stack([np.full(n1, 4.0), np.full(n1, 0.4)])
        rmsds.append(np.vstack([block0, block1]) if n1 else block0)

    result = score_ladder(rungs, rmsds, budget=20, n_boot=40, seed=1)
    assert result.spearman_rho < 0.0
    assert hypothesis_decay(result)
    assert result.rungs[0].diversity_index > result.rungs[-1].diversity_index


def test_hypothesis_decay_false_when_flat() -> None:
    rungs = load_ladder()
    balanced = np.array([[0.3, 4.0], [4.0, 0.3]] * 30, dtype=np.float64)
    result = score_ladder(rungs, [balanced] * 5, budget=10, n_boot=20, seed=0)
    assert not hypothesis_decay(result)


def test_manifest_paths_exist() -> None:
    from tests.conftest import require_repo_path

    root = Path(__file__).resolve().parents[1]
    for rung in load_ladder():
        for rel in rung.pdb_paths:
            require_repo_path(rel)
        require_repo_path(rung.query_json)
        assert (root / rung.query_json).is_file(), rung.query_json


def test_rmsd_plane_fes_has_two_basins() -> None:
    rng = np.random.default_rng(1)
    near0 = np.column_stack([rng.normal(0.4, 0.15, 200), rng.normal(5.0, 0.2, 200)])
    near1 = np.column_stack([rng.normal(5.0, 0.2, 200), rng.normal(0.4, 0.15, 200)])
    rmsd = np.clip(np.vstack([near0, near1]), 0.0, None)
    fes = estimate_rmsd_plane_fes(rmsd, grid_max=8.0, n_bins=32, kbt=1.0)
    assert fes.energy.shape == (32, 32)
    assert np.isfinite(fes.energy).any()
    # Low energy near both reference corners, high in the empty middle.
    ix0 = int(np.argmin(np.abs(fes.x_centres - 0.4)))
    iy0 = int(np.argmin(np.abs(fes.y_centres - 5.0)))
    ix1 = int(np.argmin(np.abs(fes.x_centres - 5.0)))
    iy1 = int(np.argmin(np.abs(fes.y_centres - 0.4)))
    ixm = int(np.argmin(np.abs(fes.x_centres - 3.0)))
    iym = int(np.argmin(np.abs(fes.y_centres - 3.0)))
    assert fes.energy[iy0, ix0] < 2.0
    assert fes.energy[iy1, ix1] < 2.0
    assert fes.energy[iym, ixm] > fes.energy[iy0, ix0] + 2.0


def test_rmsd_plane_fes_matches_confornets_minus_log_count() -> None:
    rmsd = np.array([[0.2, 4.0], [0.3, 4.1], [4.0, 0.2]] * 20, dtype=np.float64)
    fes = estimate_rmsd_plane_fes(rmsd, grid_max=6.0, n_bins=12, kbt=1.0, eps=1e-6)
    counts, _, _ = np.histogram2d(
        rmsd[:, 0], rmsd[:, 1], bins=12, range=[[0.0, 6.0], [0.0, 6.0]]
    )
    expected = -np.log(counts.T + 1e-6)
    expected -= expected.min()
    expected = np.minimum(expected, 11.0)
    np.testing.assert_allclose(fes.energy, expected)
    assert fes.energy.min() == 0.0


def test_load_and_write_rmsd_plane_roundtrip(tmp_path: Path) -> None:
    rmsd = np.array([[0.2, 4.0], [4.0, 0.2]], dtype=np.float64)
    npy = tmp_path / "rmsd_by_state.npy"
    np.save(npy, rmsd)
    np.testing.assert_array_equal(load_rmsd_by_state(npy), rmsd)
    fes = estimate_rmsd_plane_fes(rmsd, grid_max=6.0, n_bins=8)
    out = write_rmsd_plane_fes(fes, tmp_path / "rmsd_plane_fes.npz")
    loaded = np.load(out)
    np.testing.assert_allclose(loaded["energy"], fes.energy)


def test_plot_ladder_fes_grid_writes_png(tmp_path: Path) -> None:
    rungs = load_ladder()
    rmsds = [
        np.array([[0.3, d], [d, 0.3]] * 8, dtype=np.float64)
        for d in (5.0, 4.0, 4.0, 5.0, 2.0)
    ]
    png = tmp_path / "rmsd_plane_fes_grid.png"
    plot_ladder_fes_grid(rungs, rmsds, n_bins=16, path=png)
    assert png.is_file()
    assert png.stat().st_size > 0


def test_ladder_rungs_declare_apo_holo_plane() -> None:
    for rung in load_ladder():
        assert rung.cv_names == ("rmsd_to_state1", "rmsd_to_state2")
        assert rung.fes_grid_max > rung.inter_state_rmsd
        assert len(rung.axis_labels) == 2


def test_ladder_campaigns_have_2d_state_plane() -> None:
    root = Path(__file__).resolve().parents[1]
    import yaml

    for rung in load_ladder():
        assert (root / rung.boltz_yaml).is_file(), rung.boltz_yaml
        path = root / rung.campaign_yaml
        assert path.is_file(), path
        campaign = yaml.safe_load(path.read_text(encoding="utf-8"))
        fes = (campaign.get("study") or {}).get("fes") or {}
        profiles = (fes.get("model_fes") or {}).get("profiles_2d") or []
        assert profiles, path
        cvs = list(profiles[0]["cvs"])
        assert cvs == ["rmsd_to_state1", "rmsd_to_state2"]
        assert profiles[0]["label"] == "state_plane"
        assert list(fes["dump_grid_max"]) == [rung.fes_grid_max, rung.fes_grid_max]
        assert list(profiles[0]["grid_max"]) == [rung.fes_grid_max, rung.fes_grid_max]
        assert campaign["system"]["diffusion_steps"] == 200
        assert campaign["rollout"]["n_sde_steps"] == 200
        assert campaign["rollout"]["recycling_steps"] == 3
        assert campaign["study"]["num_recycles"] == 3
