"""An Algorithm 18 noise ladder with exchange, end to end on CPU.

The validation campaign goes through the study's kernel builder and round
loop with the Gaussian mock in place of the network. The mock's rungs are
exactly Gaussian, so a ladder with exchange has to swap its rungs and leave the
base rung at the base law: the second moment of its base-rung structures must
match that of an independent draw from the same sampler.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.replica_config import replica_configs_from_campaign
from tps_cofolding.evaluation.tps.stochastic_heun_ladder import af3_noise_ladder_replica_block
from tps_cofolding.evaluation.tps.studies import oneopes as _oneopes
from tps_cofolding.evaluation.tps.studies.oneopes import run_oneopes_study
from tps_cofolding.evaluation.tps.tempering_ladder import _variance_kl_per_dof
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

REPO = Path(__file__).resolve().parents[1]
N_ATOMS = 48
N_STEPS = 16
N_ROUNDS = 30
WALKERS = 48
T_MAX = 1.1
MODE_VARIANCE = 100.0
#: Noisy steps and degrees of freedom the ladder is priced at. The spacing is
#: what is under test, not the mock's cost, so the pair cost is set by hand.
N_NOISY = 12
DOF = 3.0 * N_ATOMS


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ladder_generator():
    return _load("generate_thermal_ladder_campaigns")




@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class _Bundle:
    def __init__(self, core: BoltzSamplerCore) -> None:
        self.core = core
        self.all_atom_topology = None


class _Session:
    def __init__(self, core: BoltzSamplerCore, n_steps: int) -> None:
        self.bundle = _Bundle(core)
        self.n_sde_steps = n_steps


def _mock_core() -> BoltzSamplerCore:
    diffusion = GaussianPosteriorMockDiffusion(mode_variance=MODE_VARIANCE)
    diffusion.gamma_0 = 0.8  # Algorithm 18's own noise injection, as in production
    core = BoltzSamplerCore(
        diffusion, torch.ones(1, N_ATOMS, dtype=torch.float32), {}, multiplicity=1,
        sampling_solver="af3",
    )
    core.build_schedule(N_STEPS)
    return core


def _mock_session(*_args, **_kwargs) -> _Session:
    return _Session(_mock_core(), N_STEPS)


def _cvs(n_columns: int):
    def cv_fn(coords: torch.Tensor) -> torch.Tensor:
        flat = coords.reshape(coords.shape[0], -1)
        return flat[:, :n_columns].to(torch.float64)

    return cv_fn


def _run(cfg: dict, out: Path, seed: int) -> dict:
    n_columns = len(cfg["bias"]["cvs"]) + sum(
        1 for name in cfg["study"]["fes"]["dump_cvs"] if name not in cfg["bias"]["cvs"]
    )
    with patch(
        "tps_cofolding.core.inference.boltz_eval_session.build_boltz_eval_session",
        side_effect=_mock_session,
    ):
        return run_oneopes_study(
            cfg,
            cv_fn=_cvs(n_columns),
            n_rounds=N_ROUNDS,
            checkpoint_interval=N_ROUNDS,
            structure_dump_interval=1,
            output_dir=out,
            device="cpu",
            seed=seed,
        )


def _second_moment(coords: np.ndarray) -> float:
    """Mean square per degree of freedom about the atoms' mean, over structures."""
    x = np.asarray(coords, dtype=np.float64)
    centred = x - x.mean(axis=1, keepdims=True)
    return float((centred**2).sum(axis=(1, 2)).mean() / (3.0 * x.shape[1]))


def _ladder_cell(ladder_generator) -> dict:
    """The generator's own validation cell of a three-rung noise ladder, made tiny."""
    ratio = T_MAX ** 0.25  # two equal gaps from T_rel = 1 to T_MAX in the noise scale
    kl = N_NOISY * DOF * _variance_kl_per_dof(ratio) * 1.001
    replicas = af3_noise_ladder_replica_block(
        t_max=T_MAX, n_noisy=N_NOISY, dof=DOF, target_kl=kl,
        total_walkers=WALKERS, walker_layout="even",
    )
    cfg = ladder_generator.validation_cell(
        "chignolin", knob="noise", direction=None, gate="g0", replicas=replicas,
    )
    cfg["system"]["diffusion_steps"] = N_STEPS
    cfg["rollout"]["n_sde_steps"] = N_STEPS
    # The mock has no topology to write mmCIF from.
    cfg["study"]["structure_dump"]["formats"] = ["npz"]
    return cfg


def test_the_generated_ladder_has_three_rungs_at_equal_cost(ladder_generator) -> None:
    cfg = _ladder_cell(ladder_generator)
    rungs = replica_configs_from_campaign(cfg).replicas
    assert len(rungs) == 3
    assert cfg["rollout"]["integrator"] == "af3"
    assert cfg["replicas"]["exchange_interval"] == 1
    assert sum(r["n_walkers"] for r in cfg["replicas"]["configs"]) == WALKERS
    noise = [r.noise_scale for r in rungs]
    assert noise[0] == 1.0
    assert noise[1] / noise[0] == pytest.approx(noise[2] / noise[1], rel=1e-3)
    assert noise[2] == pytest.approx(math.sqrt(T_MAX), rel=1e-3)


def test_noise_ladder_swaps_and_leaves_the_base_rung_alone(ladder_generator, tmp_path) -> None:
    cfg = _ladder_cell(ladder_generator)
    out = tmp_path / "ladder"
    summary = _run(cfg, out, seed=11)

    progress = summary["progress"]
    assert progress["n_exchange"] > 0
    assert progress["n_exchange_accepted"] > 0
    acceptance = progress["n_exchange_accepted"] / progress["n_exchange"]
    assert 0.1 < acceptance < 0.95, acceptance

    # Base-rung structures of every dumped round, tagged by the noise scale of
    # the rung that holds them when the snapshot is taken.
    dumps = sorted(out.glob("checkpoints/step_*/structures/all_walkers.npz"))
    assert len(dumps) == N_ROUNDS
    base, heated = [], []
    for npz in dumps:
        z = np.load(npz)
        noise = z["noise_scale"]
        base.append(z["coords"][np.isclose(noise, 1.0)])
        heated.append(z["coords"][~np.isclose(noise, 1.0)])
    base_coords = np.concatenate(base)
    heated_coords = np.concatenate(heated)
    assert len(base_coords) == N_ROUNDS * (WALKERS // 3 + WALKERS % 3)

    # An independent draw from the same sampler at the base law.
    torch.manual_seed(212)
    kernel = BoltzHeunKernel(_mock_core(), n_steps=N_STEPS, schedule_power=0.0)
    reference = np.concatenate(
        [
            kernel.generate_path(batch_size=500, score_scale=1.0, noise_scale=1.0)
            .trajectory[-1].reshape(500, N_ATOMS, 3).numpy()
            for _ in range(8)
        ],
    )
    got, want = _second_moment(base_coords), _second_moment(reference)
    assert got == pytest.approx(want, rel=0.05), (got, want)
    # The heated rungs are heated: their structures are wider than the base law.
    assert _second_moment(heated_coords) > want
