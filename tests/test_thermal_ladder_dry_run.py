"""A thermal ladder with exchange, end to end on CPU.

The validation campaign goes through the study's kernel builder and round
loop with the Gaussian mock in place of the network, and the validation
report reads the checkpoint. The mock's rungs are exactly Gaussian, so swaps
between them have to be accepted as often as their cost predicts, and the
base rung has to stay the base law.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.evaluation.tps.stochastic_heun_ladder import thermal_ladder_replica_block
from tps_cofolding.evaluation.tps.studies.oneopes import run_oneopes_study
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

REPO = Path(__file__).resolve().parents[1]
N_ATOMS = 48
N_STEPS = 16
N_ROUNDS = 40
N_RUNGS = 4
WALKERS = 96
BETA_HOT = 0.85
MODE_VARIANCE = 100.0


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pilot_generator():
    return _load("generate_tempering_pilot_campaigns")


@pytest.fixture(scope="module")
def ladder_generator(pilot_generator):
    return _load("generate_thermal_ladder_campaigns")


@pytest.fixture(scope="module")
def report_script():
    return _load("thermal_ladder_validation_report")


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


def _mock_session(*_args, **_kwargs) -> _Session:
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=MODE_VARIANCE),
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
    )
    core.build_schedule(N_STEPS)
    return _Session(core, N_STEPS)


def _cvs(n_columns: int):
    def cv_fn(coords: torch.Tensor) -> torch.Tensor:
        flat = coords.reshape(coords.shape[0], -1)
        return flat[:, :n_columns].to(torch.float64)

    return cv_fn


def _shrink(cfg: dict) -> dict:
    cfg["system"]["diffusion_steps"] = N_STEPS
    cfg["rollout"]["n_sde_steps"] = N_STEPS
    cfg["study"]["structure_dump"]["formats"] = ["npz"]
    return cfg


def _run(cfg: dict, out: Path, seed: int) -> None:
    n_columns = len(cfg["bias"]["cvs"]) + sum(
        1 for name in cfg["study"]["fes"]["dump_cvs"] if name not in cfg["bias"]["cvs"]
    )
    with patch(
        "tps_cofolding.core.inference.boltz_eval_session.build_boltz_eval_session",
        side_effect=_mock_session,
    ):
        run_oneopes_study(
            cfg,
            cv_fn=_cvs(n_columns),
            n_rounds=N_ROUNDS,
            checkpoint_interval=N_ROUNDS,
            structure_dump_interval=N_ROUNDS,
            output_dir=out,
            device="cpu",
            seed=seed,
        )


def _ladder_cell(ladder_generator, direction: str) -> dict:
    # The spacing is set by hand: the mock's cost is not the point here.
    replicas = thermal_ladder_replica_block(
        t_max=1.0 / BETA_HOT,
        quadratic=1.0,
        n_rungs=N_RUNGS,
        direction=direction,
        total_walkers=WALKERS,
        walker_layout="even",
    )
    return _shrink(
        ladder_generator.validation_cell(
            "chignolin", floor=0.0, direction=direction, replicas=replicas,
        ),
    )


def _reference_cell(pilot_generator, direction: str) -> dict:
    """The same sampler with one tempered rung and no exchange."""
    cfg = _shrink(pilot_generator.thermal_cell("chignolin", direction, 0.0))
    cfg["replicas"]["configs"] = [
        {"kbt": cfg["replicas"]["configs"][0]["kbt"], "n_walkers": WALKERS // N_RUNGS},
        {"kbt": cfg["replicas"]["configs"][0]["kbt"], "beta_scale": 0.9, "n_walkers": 2},
    ]
    return cfg


@pytest.mark.parametrize("direction", ["drift", "bandpass"])
def test_ladder_swaps_as_its_cost_predicts_and_leaves_the_base_rung_alone(
    pilot_generator, ladder_generator, report_script, tmp_path, direction,
) -> None:
    ladder = tmp_path / "ladder"
    reference = tmp_path / "reference"
    _run(_ladder_cell(ladder_generator, direction), ladder, seed=11)
    _run(_reference_cell(pilot_generator, direction), reference, seed=12)

    assert report_script.main([str(ladder), "--reference", str(reference)]) == 0
    report = json.loads((ladder / "thermometry" / "validation.json").read_text())

    assert report["n_rungs"] == N_RUNGS
    pairs = report["pairs"]
    assert [tuple(p["rungs"]) for p in pairs] == [(0, 1), (1, 2), (2, 3)]
    share = WALKERS // N_RUNGS
    for pair in pairs:
        # Pairs alternate between sweeps; each sweep tries one swap per walker.
        assert pair["attempts"] == share * N_ROUNDS // 2
        assert pair["mean_acceptance"] == pytest.approx(pair["predicted_acceptance"], abs=0.1)
        assert 0.15 <= pair["mean_acceptance"] <= 0.85
    assert report["swaps"]["passed"] is True

    base = report["base_rung"]
    assert base["n_samples"] == [share * N_ROUNDS, share * N_ROUNDS]
    assert base["passed"] is True, base
    assert report["passed"] is True
