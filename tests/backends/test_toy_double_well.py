"""The analytic double well as a model of the package (``tps_cofolding.backends.toy``).

Three layers are tested:

* the closed forms: score, denoiser, landscape and populations of the two-Gaussian mixture;
* the reference: the terminal distribution of Algorithm 18 on this model, carried through the steps by quadrature;
* the sampler of the package on this model: independent generation straight from the kernel, and independent
  generation, OPES MetaD and the composite method through the study driver, each read back with
  ``tps_cofolding.analysis`` and compared with the reference.

The study driver sets process-wide state (seeds, deterministic algorithms, signal handlers), so every run of it is
a fresh interpreter: ``examples/toy_double_well/run.py`` in a subprocess. Those tests are marked ``slow``; together
they take a few minutes of CPU time.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 2 and numpy 1.26
import pytest
import torch
import yaml

from tps_cofolding.backends.toy import (
    PAPER_SAMPLER,
    DoubleWell,
    build_double_well,
    helmert,
    sampler_params,
    sampler_reference,
    sigma_ladder,
)
from tps_cofolding.backends.toy.reference import spectator_variance, terminal_density

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "toy_double_well"
STANDALONE = ROOT / "reproduce" / "toy_double_well"
SIGMAS = (0.0, 0.01, 0.3, 1.0, 20.0)


def _example_module():
    spec = importlib.util.spec_from_file_location("toy_double_well_example", EXAMPLE / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _env() -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONHASHSEED="0",
               TPS_CROSS_REPLICA_SHOOT_BATCH="64")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    for key in ("TPS_ASYNC_CHECKPOINT", "TPS_MASTER_SEED", "TPS_DETERMINISTIC_ROW_RNG"):
        env.pop(key, None)
    return env


def _run_example(method: str, out: Path, rounds: int, seed: int) -> Path:
    """One run of the study driver on the toy, in its own interpreter; returns the campaign file as run."""
    res = subprocess.run(
        [sys.executable, str(EXAMPLE / "run.py"), method, "--rounds", str(rounds), "--seed", str(seed),
         "--out", str(out)],
        env=_env(), cwd=ROOT, capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"toy run {method} failed:\n{res.stdout[-1500:]}\n{res.stderr[-3000:]}")
    return out.parent / f"{out.name}.campaign.yaml"


# ---- closed forms ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sigma", SIGMAS)
def test_score_is_the_derivative_of_the_log_density(sigma: float) -> None:
    """Closed-form score against a centred finite difference of ln p_sigma, at five noise levels."""
    model = DoubleWell()
    x = np.linspace(-8.0, 8.0, 501)
    h = 1e-5
    numeric = (model.log_density(x + h, sigma) - model.log_density(x - h, sigma)) / (2 * h)
    assert np.max(np.abs(numeric - model.score(x, sigma))) < 1e-7


@pytest.mark.parametrize("sigma", (0.05, 0.7, 3.0))
def test_denoiser_is_the_mean_of_the_data_given_the_noised_point(sigma: float) -> None:
    """``D(s, sigma) = E[s_0 | s]`` by quadrature over the data distribution."""
    model = DoubleWell()
    s0 = np.linspace(-12.0, 12.0, 48001)
    p0 = np.exp(model.log_density(s0))
    for s in (-3.1, -0.4, 0.0, 0.9, 2.2):
        w = p0 * np.exp(-((s - s0) ** 2) / (2 * sigma**2))
        assert abs(_trapezoid(w * s0, s0) / _trapezoid(w, s0) - model.denoiser(s, sigma)) < 1e-9


def test_denoiser_and_score_agree_and_go_to_the_limits() -> None:
    model = DoubleWell()
    x = np.linspace(-5.0, 5.0, 101)
    for sigma in SIGMAS[1:]:
        np.testing.assert_allclose(model.denoiser(x, sigma), x + sigma**2 * model.score(x, sigma), atol=1e-12)
    np.testing.assert_allclose(model.denoiser(x, 1e-9), x, atol=1e-12)  # no noise: the point itself
    assert np.all(np.abs(model.denoiser(x, 1e4)) < 1e-3)  # all noise: the mean of the data


def test_atom_score_is_the_gradient_of_the_log_density_on_atoms() -> None:
    """The score on atoms against finite differences, for three atoms at three noise levels."""
    model = DoubleWell(n_atoms=3, spectator_variance=0.3)
    gen = torch.Generator().manual_seed(3)
    x = 2.0 * torch.randn((4, 3, 3), generator=gen, dtype=torch.float64)

    def log_p(atoms: torch.Tensor, sigma: float) -> np.ndarray:
        u = model.internal(atoms).numpy()
        spectators = -(u**2) / (2 * (model.spectator_variance + sigma**2))
        spectators[:, 0, 0] = 0.0
        return model.log_density(u[:, 0, 0], sigma) + spectators.sum(axis=(1, 2))

    h = 1e-5
    for sigma in (0.0, 0.3, 2.0):
        analytic = model.score_atoms(x, sigma)
        numeric = torch.zeros_like(x)
        for i in range(3):
            for d in range(3):
                dx = torch.zeros_like(x)
                dx[:, i, d] = h
                numeric[:, i, d] = torch.as_tensor((log_p(x + dx, sigma) - log_p(x - dx, sigma)) / (2 * h))
        assert torch.max(torch.abs(analytic - numeric)) < 1e-7
        assert torch.max(torch.abs(analytic.sum(dim=1))) < 1e-12  # no force on the centre


def test_denoiser_on_atoms_follows_a_translation_and_matches_the_scalar_form() -> None:
    model = DoubleWell()
    gen = torch.Generator().manual_seed(5)
    x = 3.0 * torch.randn((6, 2, 3), generator=gen, dtype=torch.float64)
    shift = torch.tensor([[[0.7, -1.3, 2.1]]], dtype=torch.float64)
    sigma = 0.8
    d = model.denoise_atoms(x, sigma)
    torch.testing.assert_close(model.denoise_atoms(x + shift, sigma), d + shift, atol=1e-12, rtol=0)
    np.testing.assert_allclose(model.well_coordinate(d).numpy(),
                               model.denoiser(model.well_coordinate(x).numpy(), sigma), atol=1e-12)
    w = model.spectator_variance
    np.testing.assert_allclose(model.spectator_coordinate(d).numpy(),
                               model.spectator_coordinate(x).numpy() * w / (w + sigma**2), atol=1e-12)
    # per-row noise levels, as a batched step passes them
    sig = torch.tensor([0.1, 0.5, 1.0, 2.0, 5.0, 20.0], dtype=torch.float64)
    rows = torch.stack([model.denoise_atoms(x[i : i + 1], float(sig[i]))[0] for i in range(6)])
    torch.testing.assert_close(model.denoise_atoms(x, sig), rows, atol=1e-12, rtol=0)


def test_helmert_rows_are_orthonormal_and_orthogonal_to_a_translation() -> None:
    for n in (2, 3, 7):
        h = helmert(n)
        np.testing.assert_allclose(h @ h.T, np.eye(n - 1), atol=1e-14)
        np.testing.assert_allclose(h.sum(axis=1), 0.0, atol=1e-14)
    with pytest.raises(ValueError):
        helmert(1)


def test_exact_landscape_and_populations() -> None:
    model = DoubleWell()
    assert model.basin_populations() == (0.5, 0.5)
    s = np.linspace(-9.0, 9.0, 36001)
    p = np.exp(model.log_density(s))
    assert abs(_trapezoid(p, s) - 1.0) < 1e-10
    assert abs(_trapezoid(p * s * s, s) - model.second_moment()) < 1e-9
    assert abs(_trapezoid(p[np.abs(s) < 0.4 + 1e-9], s[np.abs(s) < 0.4 + 1e-9]) - model.barrier_population()) < 1e-7
    f = model.landscape(s)
    assert abs(f.min()) < 1e-6 and abs(s[np.argmin(f)]) == pytest.approx(model.well_position, abs=1e-3)
    assert model.barrier == pytest.approx(float(model.landscape(0.0)))
    assert model.barrier == pytest.approx(3.3069, abs=1e-4)  # a^2 / 2v - ln 2 up to the overlap of the two wells
    draws = model.sample_atoms(200_000, generator=torch.Generator().manual_seed(0))
    well = model.well_coordinate(draws).numpy()
    assert abs((well > 0).mean() - 0.5) < 4 * 0.5 / np.sqrt(len(well))
    assert abs((well**2).mean() - model.second_moment()) < 4 * np.sqrt(8.25 / len(well))


# ---- the reference: what the sampler samples ------------------------------------------------------------------------


def test_reference_density_is_normalised_and_converged_in_the_grid() -> None:
    model = DoubleWell()
    coarse = sampler_reference(model, PAPER_SAMPLER, 64, n_grid=2001)
    fine = sampler_reference(model, PAPER_SAMPLER, 64, n_grid=4001)
    assert abs(fine.mass - 1.0) < 1e-8
    assert fine.basin_populations() == pytest.approx((0.5, 0.5), abs=1e-9)
    assert coarse.moment(2) == pytest.approx(fine.moment(2), rel=1e-6)
    assert coarse.barrier_population() == pytest.approx(fine.barrier_population(), rel=1e-6)
    assert coarse.barrier == pytest.approx(fine.barrier, abs=1e-6)
    assert np.isinf(fine.landscape(50.0))


def test_reference_of_a_single_gaussian_is_the_linear_recursion() -> None:
    """With a = 0 every step is linear, so the quadrature must give the Gaussian of the exact recursion."""
    model = DoubleWell(a=0.0, variance=0.5, spectator_variance=0.5)
    grid, density = terminal_density(model, PAPER_SAMPLER, 64)
    variance = _trapezoid(density * grid**2, grid)
    assert variance == pytest.approx(spectator_variance(model, PAPER_SAMPLER, 64), rel=1e-8)


def test_the_sampler_does_not_sample_the_data_distribution() -> None:
    """Boltz-2 step and noise scales narrow the wells and raise the barrier; more steps do not undo it."""
    model = DoubleWell()
    for steps in (64, 200, 400):
        reference = sampler_reference(model, PAPER_SAMPLER, steps)
        assert reference.barrier - model.barrier > 2.0
        assert reference.spectator_variance < 0.55 * model.spectator_variance
        assert reference.barrier_population() < 0.25 * model.barrier_population()
    assert sampler_reference(model, PAPER_SAMPLER, 200).barrier == pytest.approx(6.165, abs=2e-3)


def test_sampler_parameters_and_noise_levels() -> None:
    ladder = sigma_ladder(PAPER_SAMPLER, 200)
    assert len(ladder) == 201 and ladder[0] == pytest.approx(20.0) and ladder[-2] == pytest.approx(1e-3)
    assert ladder[-1] == 0.0 and all(a > b for a, b in zip(ladder, ladder[1:]))
    toy = build_double_well(n_steps=200)
    schedule = toy.core.schedule
    assert len(schedule) == 200
    noisy = [s for s in schedule if s.noise_var > 0]
    assert all(s.sigma_t > 0.1 for s in noisy) and all(s.sigma_t <= 0.1 for s in schedule[len(noisy):])
    assert noisy[0].t_hat == pytest.approx(1.8 * 20.0, rel=1e-7)
    assert toy.core.af3_params.augmentation == "identity"
    assert sampler_params("paper", eta=1.0).eta == 1.0
    with pytest.raises(ValueError):
        sampler_params("exact")
    campaign = {"system": {"toy": {"a": 1.5, "sampler": {"eta": 1.2, "lambda": 1.0}}}, "rollout": {"n_sde_steps": 32}}
    custom = build_double_well(campaign)
    assert custom.model.a == 1.5 and custom.n_steps == 32
    assert custom.core.af3_params.eta == 1.2 and custom.core.af3_params.lambda_ == 1.0


# ---- the sampler of the package, straight from the kernel -----------------------------------------------------------

N_INDEPENDENT = 40_000


@pytest.fixture(scope="module")
def independent_paths():
    """``N_INDEPENDENT`` independent paths of 64 steps from the Algorithm 18 kernel on the toy."""
    toy = build_double_well(n_steps=64)
    state = torch.random.get_rng_state()
    torch.manual_seed(20261126)
    try:
        path = toy.kernel.generate_path(batch_size=N_INDEPENDENT)
    finally:
        torch.random.set_rng_state(state)
    return toy, path


def test_independent_generation_reproduces_the_populations_and_the_landscape(independent_paths) -> None:
    """40,000 independent paths against the quadrature reference.

    Tolerances are sampling errors: 4 standard errors for the population of a well (0.01), 4.5 binomial standard
    errors for the count of each of 36 bins of width 0.2, and 0.3 kT for the landscape wherever a bin expects at
    least 400 samples (a standard error of 0.05 kT).
    """
    toy, path = independent_paths
    cv = toy.cv_fn(path.trajectory[-1]).numpy()
    well, spectator = cv[:, 0], cv[:, 1]
    n = len(well)
    reference = toy.sampler_reference()
    assert abs((well > 0).mean() - reference.basin_populations()[1]) < 4 * 0.5 / np.sqrt(n)
    edges = np.linspace(-3.6, 3.6, 37)
    counts = np.histogram(well, edges)[0]
    expected = n * np.diff(reference.cdf(edges))
    sd = np.sqrt(expected * (1 - expected / n))
    assert np.all(np.abs(counts - expected) < 4.5 * sd + 1.0)
    populated = expected >= 400
    assert populated.sum() >= 16
    f_run = -np.log(counts[populated] / counts.max())
    f_ref = -np.log(expected[populated] / expected.max())
    assert np.max(np.abs(f_run - f_ref)) < 0.3
    barrier = (np.abs(well) < 0.4).sum()
    p_barrier = reference.barrier_population()
    assert abs(barrier - n * p_barrier) < 4.5 * np.sqrt(n * p_barrier)
    # the spectator is Gaussian with the variance of the linear recursion, and independent of the well
    assert abs(spectator.var() - reference.spectator_variance) < 4.5 * reference.spectator_variance * np.sqrt(2 / n)
    assert abs(np.corrcoef(np.abs(well), spectator**2)[0, 1]) < 4.5 / np.sqrt(n)
    # and the result is not the data distribution: its barrier would hold six times as many samples
    assert barrier < 0.5 * n * toy.model.barrier_population()


def test_paths_carry_the_sampler_inputs_and_replay_from_them(independent_paths) -> None:
    """A stored path is a function of its start and noise: regenerating from them returns the same path."""
    toy, path = independent_paths
    keep = slice(0, 16)
    start = path.trajectory[0][keep]
    eps = [e[keep] for e in path.step_eps]
    again = toy.kernel.generate_suffix(start, 0, step_eps_override=eps)
    torch.testing.assert_close(again.trajectory[-1], path.trajectory[-1][keep], rtol=0, atol=1e-5)
    rotation = path.step_rot[0][keep]
    assert torch.equal(rotation, torch.eye(3).expand_as(rotation))  # the identity frame
    assert torch.count_nonzero(path.step_trans[0][keep]) == 0
    tail = [i for i, s in enumerate(toy.core.schedule) if s.noise_var == 0.0]
    assert tail and all(torch.count_nonzero(path.step_eps[i]) == 0 for i in tail)


def test_tempered_replica_reweights_to_the_base_sampler() -> None:
    """Paths drawn at score scale 0.8 carry exact weights towards the base sampler.

    20,000 paths: the mean weight is 1 and the weighted barrier population is the reference's, each within 4.5
    standard errors, while the unweighted barrier population is more than 1.5 times the reference's (1.9 times
    at these 64 steps; 2.5 times at the 200 steps of the paper).
    """
    campaign = {"adjoint_sde": {"tempering_direction": "prefix_velocity"}, "rollout": {"n_sde_steps": 64}}
    toy = build_double_well(campaign)
    state = torch.random.get_rng_state()
    torch.manual_seed(7)
    try:
        path = toy.kernel.generate_path(batch_size=20_000, score_scale=0.8)
    finally:
        torch.random.set_rng_state(state)
    shift = 0.8 - 1.0
    linear = path.step_score_linear.double().sum(dim=0).numpy()
    quadratic = path.step_score_quadratic.double().sum(dim=0).numpy()
    log_w = -shift * linear + 0.5 * shift**2 * quadratic  # ln of base density over tempered density of the path
    w = np.exp(log_w)
    assert abs(w.mean() - 1.0) < 4.5 * w.std() / np.sqrt(len(w))
    well = toy.cv_fn(path.trajectory[-1]).numpy()[:, 0]
    on_barrier = np.abs(well) < 0.4
    reference = toy.sampler_reference().barrier_population()
    assert on_barrier.mean() > 1.5 * reference
    estimate = np.sum(w * on_barrier) / np.sum(w)
    influence = w * (on_barrier - estimate) / w.mean()
    assert abs(estimate - reference) < 4.5 * influence.std() / np.sqrt(len(w))


# ---- through the study driver ---------------------------------------------------------------------------------------

RUNS = {"iid": (100, 11), "opes_metad": (150, 12), "composite_metad": (120, 13)}


@pytest.fixture(scope="module")
def driver_runs(tmp_path_factory):
    """One run per method through ``run_oneopes_study``; ``method -> (run folder, campaign, toy)``."""
    base = tmp_path_factory.mktemp("toy_runs")
    out = {}
    for method, (rounds, seed) in RUNS.items():
        folder = base / method
        campaign = yaml.safe_load(_run_example(method, folder, rounds, seed).read_text())
        out[method] = (folder, campaign, build_double_well(campaign))
    return out


def _core_error(rec: dict) -> tuple[float, int]:
    """Root-mean-square difference run - reference over the bins below 4 kT, and how many of them are empty."""
    core = rec["sampler"] < 4.0
    filled = core & np.isfinite(rec["run"])
    rms = float(np.sqrt(np.mean((rec["run"][filled] - rec["sampler"][filled]) ** 2)))
    return rms, int((core & ~np.isfinite(rec["run"])).sum())


@pytest.mark.slow
def test_independent_generation_through_the_driver(driver_runs) -> None:
    """100 rounds of 32 walkers, new sampler inputs every round: 3,200 unweighted samples.

    The population of a well is within 4 standard errors (0.035) and the landscape below 4 kT within 0.35 kT
    root-mean-square of the reference (two trial runs gave 0.14 and 0.19).
    """
    folder, campaign, toy = driver_runs["iid"]
    rec = _example_module().recovered(folder, campaign, toy)
    cell = rec["cell"]
    assert cell.kind == "independent" and cell.estimator == "uniform" and cell.n == 3200
    assert cell.cv_names == ("well", "spectator") and cell.plane == ("well", "spectator")
    assert abs(rec["right_basin"] - 0.5) < 4 * 0.5 / np.sqrt(cell.n)
    rms, empty = _core_error(rec)
    assert empty == 0 and rms < 0.35
    spectator = cell.column("spectator")
    assert abs(spectator.var() - rec["reference"].spectator_variance) < 5 * rec["reference"].spectator_variance * np.sqrt(2 / cell.n)


@pytest.mark.slow
def test_opes_run_recovers_the_landscape_after_reweighting(driver_runs) -> None:
    """150 rounds of OPES MetaD with 32 walkers; the last 60 % of the rounds (2,880 samples) are kept.

    The bias must have done its work: the barrier holds more than three times its unbiased share of the kept
    samples. After reweighting, the landscape below 4 kT is within 1 kT root-mean-square of the reference (three
    trial runs gave 0.35 to 0.48), the barrier population is back within a factor of five of the reference, and
    the right well holds 0.5 +- 0.25. The last tolerance is not a sampling error of independent draws: in a run
    this short the split of 32 walkers between the wells (standard deviation 0.09) has only begun to relax.
    """
    folder, campaign, toy = driver_runs["opes_metad"]
    rec = _example_module().recovered(folder, campaign, toy)
    cell = rec["cell"]
    assert cell.kind == "opes" and cell.estimator in ("epoch_mbar", "snis") and cell.n == 32 * 90
    assert cell.ess > 300
    reference = rec["reference"].barrier_population()
    raw_barrier = np.mean(np.abs(cell.column("well")) < 0.4)
    assert raw_barrier > 3.0 * reference
    assert reference / 5.0 < rec["barrier_population"] < 3.0 * reference
    rms, empty = _core_error(rec)
    assert empty == 0 and rms < 1.0
    assert abs(rec["right_basin"] - 0.5) < 0.25


@pytest.mark.slow
def test_composite_run_recovers_the_landscape_after_reweighting(driver_runs) -> None:
    """120 rounds of the composite method: five score-tempered replicas with exchange, OPES MetaD on each.

    The untempered replica (28 walkers, last 60 % of the rounds: 2,016 samples) is reweighted. Tolerances as for
    OPES, with 1.2 kT for the landscape (two trial runs gave 0.34 and 0.72).
    """
    folder, campaign, toy = driver_runs["composite_metad"]
    rec = _example_module().recovered(folder, campaign, toy)
    cell = rec["cell"]
    assert cell.kind == "composite" and cell.n == 28 * 72
    assert set(np.unique(cell.replica)) == {0}
    assert cell.ess > 300
    reference = rec["reference"].barrier_population()
    raw_barrier = np.mean(np.abs(cell.column("well")) < 0.4)
    assert raw_barrier > 3.0 * reference
    assert reference / 5.0 < rec["barrier_population"] < 3.0 * reference
    rms, empty = _core_error(rec)
    assert empty == 0 and rms < 1.2
    assert abs(rec["right_basin"] - 0.5) < 0.25
    summary = json.loads((folder / "oneopes_summary.json").read_text())
    assert summary["n_replicas"] == 5 and summary["progress"]["n_exchange_accepted"] > 0


@pytest.mark.slow
def test_a_fixed_seed_reproduces_the_run_bit_for_bit(tmp_path) -> None:
    """Two runs of 12 rounds with the same seed store the same samples and biases; another seed does not."""
    from tps_cofolding.analysis import newest_cv_dump, read_cv_dump

    def samples(name: str, seed: int) -> np.ndarray:
        _run_example("opes_metad", tmp_path / name, 12, seed)
        rows = read_cv_dump(newest_cv_dump(tmp_path / name)).rows
        return np.array([[r.mc_step, r.walker_idx, *r.cv, r.explore_bias_kbt] for r in rows], dtype=np.float64)

    first, second, other = samples("a", 5), samples("b", 5), samples("c", 6)
    assert first.shape == (12 * 32, 5)
    assert first.tobytes() == second.tobytes()
    assert first.tobytes() != other.tobytes()


@pytest.mark.slow
def test_a_run_started_from_the_command_line_resumes(tmp_path) -> None:
    """A run of 10 rounds is continued to 16 from its checkpoint.

    The kernel of the toy is built by the driver without the record a Boltz-2 kernel brings, so the stored
    compatibility record names the default tempering direction while the resuming run leaves it unset.
    """
    from tps_cofolding.analysis import newest_cv_dump, read_cv_dump

    out = tmp_path / "run"

    def run(rounds: int, *extra: str) -> None:
        res = subprocess.run(
            [sys.executable, "-m", "tps_cofolding.cli.main", "run", str(EXAMPLE / "composite_metad.yaml"),
             "--output", str(out), "--rounds", str(rounds), "--device", "cpu", "--checkpoint-interval", "5", *extra],
            env=_env(), cwd=tmp_path, capture_output=True, text=True,
        )
        assert res.returncode == 0, f"{res.stdout[-1500:]}\n{res.stderr[-3000:]}"

    run(10)
    run(16, "--resume", "required")
    rounds = {r.mc_step for r in read_cv_dump(newest_cv_dump(out)).rows}
    assert min(rounds) == 1 and max(rounds) == 16  # rounds before and after the resume, in one record


@pytest.mark.slow
def test_package_sampler_agrees_with_the_standalone_code(tmp_path) -> None:
    """Shooting moves of the package and of the paper's standalone code, on the same model and parameters.

    32 walkers, 200 rounds, 32 steps, without a bias and under the static bias V = s^2 / 2 kT: acceptance rate,
    rate of basin changes and mean of s^2 agree within 4.5 standard errors of their difference, and without a
    bias both codes accept every move.
    """
    out = tmp_path / "compare.json"
    res = subprocess.run(
        [sys.executable, str(STANDALONE / "compare_with_package.py"), "--rounds", "200", "--walkers", "32",
         "--steps", "32", "--output", str(out)],
        env=_env(), cwd=STANDALONE, capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    cases = json.loads(out.read_text())["cases"]
    assert cases["unbiased"]["standalone"]["acceptance"]["mean"] == 1.0
    assert cases["unbiased"]["package"]["acceptance"]["mean"] == 1.0
    assert cases["unbiased"]["package_acceptance_counted_by_driver"] == 1.0
    harmonic = cases["harmonic"]
    assert 0.2 < harmonic["standalone"]["acceptance"]["mean"] < 0.98
    for case in cases.values():
        for key in ("acceptance", "basin_change", "second_moment"):
            assert abs(case["difference_in_standard_errors"][key]) < 4.5, (key, case)
