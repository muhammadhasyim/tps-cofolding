"""Umbrella-window generator, MBAR analysis and submit script (no GPU, no Slurm)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

_REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = _REPO / "scripts"
_SUBMIT = _SCRIPTS / "slurm" / "submit_umbrella_chignolin.sh"
_BASE = _REPO / "data/campaigns/studies/ablation_5x11/oneopes_chignolin_opes_metad.yaml"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gen = _load("umbrella_campaigns")
ana = _load("analyze_umbrella_mbar")


def test_window_centers_include_both_ends_and_validate():
    c = gen.window_centers(3.5, 8.0, 10)
    assert c[0] == 3.5 and c[-1] == 8.0 and len(c) == 10
    assert np.allclose(np.diff(c), 0.5)
    with pytest.raises(ValueError):
        gen.window_centers(1.0, 1.0, 5)
    with pytest.raises(ValueError):
        gen.window_centers(0.0, 1.0, 1)


def test_suggest_kappa_gives_window_std_of_half_spacing():
    kappa = gen.suggest_kappa(0.4, 2.49434)
    assert np.sqrt(2.49434 / kappa) == pytest.approx(0.2)


def test_window_yaml_is_a_restraint_cell_on_one_cv():
    base = yaml.safe_load(_BASE.read_text())
    cfg = gen.build_window_yaml(base, index=3, center=5.25, kappa=40.0, n_walkers=64)
    assert cfg["name"] == "umbrella_chignolin_w03"
    assert cfg["bias"]["method"] == "restraint"
    assert cfg["bias"]["cvs"] == ["d_asp3n_gly7o"]
    assert cfg["bias"]["params"] == {"at": 5.25, "kappa": 40.0}
    assert cfg["study"]["seed"] == base["study"]["seed"] + 3
    assert cfg["study"]["occupancy_freeze"]["enabled"] is False
    assert cfg["study"]["fes"]["estimators"] == ["per_replica"]
    assert [r["n_walkers"] for r in cfg["replicas"]["configs"]] == [64]
    # the base is untouched
    assert base["bias"]["method"] == "opes_metad"


def test_window_bias_builds_the_torch_harmonic_umbrella():
    from tps_cofolding.physics.bias.factory import build_bias
    from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias

    base = yaml.safe_load(_BASE.read_text())
    cfg = gen.build_window_yaml(base, index=0, center=4.0, kappa=40.0)
    b = cfg["bias"]
    bias = build_bias(
        engine=b["engine"], method=b["method"], cvs=b["cvs"], kbt=b["kbt"], params=b["params"],
    )
    assert isinstance(bias, HarmonicUmbrellaBias)
    assert bias.bias_potential(5.0) == pytest.approx(0.5 * 40.0 * 1.0)


def test_write_ladder_round_trips(tmp_path: Path):
    paths = gen.write_ladder(_BASE, tmp_path, lo=3.5, hi=8.0, n_windows=6)
    assert len(paths) == 6 and all(p.is_file() for p in paths)
    ladder = yaml.safe_load((tmp_path / "ladder.yaml").read_text())
    assert [w["output"] for w in ladder["windows"]] == [f"w{i:02d}" for i in range(6)]
    assert ladder["kappa"] == pytest.approx(gen.suggest_kappa(0.9, ladder["kbt"]))
    assert yaml.safe_load(paths[2].read_text())["bias"]["params"]["at"] == ladder["windows"][2]["center"]


def _double_well(x: np.ndarray, kbt: float) -> np.ndarray:
    """Free energy (kJ/mol) with two minima 1.2 kT... scaled to several kT."""
    return 6.0 * kbt * ((x / 2.0) ** 2 - 1.0) ** 2 + 0.6 * kbt * x


def test_mbar_recovers_a_known_double_well():
    kbt = 2.49434
    rng = np.random.default_rng(0)
    grid = np.linspace(-3.5, 3.5, 7001)
    f_true = _double_well(grid, kbt)
    centers = np.linspace(-3.0, 3.0, 13)
    kappa = gen.suggest_kappa(centers[1] - centers[0], kbt, overlap_sigmas=1.6)
    samples = []
    for c in centers:
        logp = -(f_true + 0.5 * kappa * (grid - c) ** 2) / kbt
        p = np.exp(logp - logp.max())
        p /= p.sum()
        samples.append(rng.choice(grid, size=4000, p=p))
    res = ana.mbar_pmf(samples, centers, kappa, kbt, bins=np.linspace(-2.5, 2.5, 26))
    assert res["converged"]
    assert res["min_adjacent_overlap"] > 0.02
    x = np.array(res["x"])
    f = np.array([np.nan if v is None else v for v in res["pmf_kjmol"]])
    ref = _double_well(x, kbt)
    ref = ref - np.nanmin(ref)
    ok = ~np.isnan(f)
    assert ok.sum() >= 20
    assert np.max(np.abs(f[ok] - ref[ok])) < 0.6 * kbt


def test_bias_kbt_is_harmonic():
    assert ana.bias_kbt(np.array([2.0]), 1.0, 4.0, 2.0)[0] == pytest.approx(0.5 * 4.0 * 1.0 / 2.0)


@pytest.mark.skipif(not _SUBMIT.is_file(), reason="submit script missing")
def test_submit_dry_run_lists_one_job_per_window(tmp_path: Path):
    gen.write_ladder(_BASE, tmp_path, lo=3.5, hi=8.0, n_windows=4)
    env = dict(os.environ, DRY_RUN="1", LADDER_DIR=str(tmp_path), OUT_ROOT="outputs/x", N_ROUNDS="10")
    out = subprocess.run(["bash", str(_SUBMIT)], cwd=_REPO, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    lines = [l for l in out.stdout.splitlines() if l.startswith("DRY_RUN:")]
    assert len(lines) == 4
    assert all("run_oneopes_campaign.slurm" in l and "N_ROUNDS=10" in l for l in lines)
    assert "--qos" not in lines[0]


def test_basin_sigma_reads_the_x_marginal_of_a_cv_dump(tmp_path: Path):
    xs = np.linspace(6.0, 6.8, 41)
    ys = np.linspace(2.6, 3.0, 21)
    gx = np.exp(-0.5 * ((xs - 6.4) / 0.05) ** 2)
    gy = np.exp(-0.5 * ((ys - 2.8) / 0.06) ** 2)
    dens = np.outer(gy, gx)  # [row = y][col = x]
    p = tmp_path / "dump.json"
    import json

    p.write_text(json.dumps({"grid0": xs.tolist(), "grid1": ys.tolist(), "density": dens.tolist()}))
    assert gen.basin_sigma_from_dump(p, axis=0) == pytest.approx(0.05, rel=0.02)
    assert gen.basin_sigma_from_dump(p, axis=1) == pytest.approx(0.06, rel=0.05)


def test_kappa_from_sigma_inverts_the_window_width():
    kappa = gen.kappa_from_sigma(0.05, 2.49434)
    assert np.sqrt(2.49434 / kappa) == pytest.approx(0.05)


def test_explicit_centres_override_lo_hi_and_clear_stale_windows(tmp_path: Path):
    gen.write_ladder(_BASE, tmp_path, lo=3.5, hi=8.0, n_windows=5)
    paths = gen.write_ladder(_BASE, tmp_path, centers=[4.5, 6.0], kappa=1000.0)
    assert [p.name for p in sorted(tmp_path.glob("oneopes_umbrella_chignolin_w*.yaml"))] == [p.name for p in paths]
    ladder = yaml.safe_load((tmp_path / "ladder.yaml").read_text())
    assert [w["center"] for w in ladder["windows"]] == [4.5, 6.0]
    assert ladder["kappa"] == 1000.0
