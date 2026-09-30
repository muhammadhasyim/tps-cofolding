"""A pilot cell end to end on CPU, on Algorithm 18.

The generated campaign goes through the study's own kernel builder and round
loop, with the Gaussian mock in place of the Boltz network, and the
thermometer script then reads the checkpoint the study wrote. The mock has
one mode of known variance, so the temperatures have known answers.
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
from tps_cofolding.evaluation.tps.studies import oneopes as _oneopes
from tps_cofolding.evaluation.tps.studies.oneopes import run_oneopes_study
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

REPO = Path(__file__).resolve().parents[1]
#: The integrators the study loop accepts, as the module ships them.
N_ATOMS = 4
N_STEPS = 16
N_ROUNDS = 2
#: Walkers per rung: small, the cost of the mock is the rungs times the steps.
WALKERS = 12
MODE_VARIANCE = 100.0
OVERLAY = ["--overlay-mode-variance", f"{MODE_VARIANCE:g}"]

#: (knob, tilt direction tag, gate tag): one cell of each kind of the pilot.
CELLS = [
    ("noise", None, "g0"),
    ("noise", None, "g3"),
    ("tilt", "pv", "g3"),
    ("tilt", "pns", "g0"),
]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def generator():
    return _load("generate_tempering_pilot_campaigns")


@pytest.fixture(scope="module")
def thermometer():
    return _load("tempering_thermometer")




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
    """What the Boltz kernel builder reads from an evaluation session."""

    def __init__(self, core: BoltzSamplerCore, n_steps: int) -> None:
        self.bundle = _Bundle(core)
        self.n_sde_steps = n_steps


def _mock_session(*_args, **_kwargs) -> _Session:
    diffusion = GaussianPosteriorMockDiffusion(mode_variance=MODE_VARIANCE)
    diffusion.gamma_0 = 0.8  # Algorithm 18's own noise injection, as in production
    core = BoltzSamplerCore(
        diffusion,
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="af3",
    )
    core.build_schedule(N_STEPS)
    return _Session(core, N_STEPS)


def _terminal_cvs(n_columns: int):
    def cv_fn(coords: torch.Tensor) -> torch.Tensor:
        flat = coords.reshape(coords.shape[0], -1)
        return flat[:, :n_columns].to(torch.float64)

    return cv_fn


def _small_cell(generator, knob: str, direction: str | None, gate: str) -> dict:
    cfg = generator.pilot_cell("chignolin", knob, direction, gate)
    cfg["system"]["diffusion_steps"] = N_STEPS
    cfg["rollout"]["n_sde_steps"] = N_STEPS
    for rung in cfg["replicas"]["configs"]:
        rung["n_walkers"] = WALKERS
    # The mock has no topology to write mmCIF from.
    cfg["study"]["structure_dump"]["formats"] = ["npz"]
    return cfg


def _run(cfg: dict, out: Path) -> dict:
    n_columns = len(cfg["bias"]["cvs"]) + sum(
        1 for name in cfg["study"]["fes"]["dump_cvs"] if name not in cfg["bias"]["cvs"]
    )
    with patch(
        "tps_cofolding.core.inference.boltz_eval_session.build_boltz_eval_session",
        side_effect=_mock_session,
    ):
        # The launcher checkpoints the last round of however many it runs.
        return run_oneopes_study(
            cfg,
            cv_fn=_terminal_cvs(n_columns),
            n_rounds=N_ROUNDS,
            checkpoint_interval=N_ROUNDS,
            output_dir=out,
            device="cpu",
            seed=7,
        )


def _manifest(out: Path, thermometer) -> dict:
    ckpt = thermometer.find_checkpoint(out, None)
    return json.loads((ckpt / "manifest.json").read_text())["compatibility"]


@pytest.mark.parametrize(("knob", "direction", "gate"), CELLS)
def test_pilot_cell_runs_on_algorithm_18_and_the_thermometer_reads_every_rung(
    generator, thermometer, tmp_path, knob, direction, gate,
) -> None:
    cfg = _small_cell(generator, knob, direction, gate)
    out = tmp_path / "cell"
    _run(cfg, out)

    assert _manifest(out, thermometer)["kernel_integrator"] == "af3"

    assert thermometer.main(["shell", str(out), *OVERLAY]) == 0
    report = json.loads((out / "thermometry" / "shell.json").read_text())
    n_rungs = len(cfg["replicas"]["configs"])
    assert len(report["rungs"]) == n_rungs
    for rung in report["rungs"]:
        assert rung["n_paths"] == WALKERS
    # TODO(thermometer): once its Algorithm 18 report fields are settled, also
    # assert here that the noise rungs read T = 1 / beta and that the tilt rungs
    # carry the shift of their score_scale (the report's rung keys and the
    # ``n_noisy`` / ``dof`` fields the ladder generator reads are the other
    # agent's; this test only pins that every rung is read).


@pytest.mark.parametrize(("direction", "gate"), [("pv", "g3"), ("pns", "g0"), ("pns", "g3")])
def test_a_tilt_cell_records_its_direction_gate_and_frame(
    generator, thermometer, tmp_path, direction, gate,
) -> None:
    out = tmp_path / "cell"
    _run(_small_cell(generator, "tilt", direction, gate), out)
    compat = _manifest(out, thermometer)
    assert compat["tempering_direction"] == generator.DIRECTIONS[direction]
    assert compat["pcn_noise_frame"] == "holder"
    sigma_off = generator.GATES[gate]
    if sigma_off is None:
        assert not compat.get("tempering_gate")
    else:
        assert compat["tempering_gate"]["sigma_off_below"] == sigma_off


@pytest.mark.parametrize("gate", ["g0", "g3"])
def test_a_noise_cell_records_its_gate_and_frame(generator, thermometer, tmp_path, gate) -> None:
    out = tmp_path / "cell"
    _run(_small_cell(generator, "noise", None, gate), out)
    compat = _manifest(out, thermometer)
    assert compat["pcn_noise_frame"] == "holder"
    sigma_off = generator.GATES[gate]
    if sigma_off is None:
        assert not compat.get("tempering_gate")
    else:
        assert compat["tempering_gate"]["sigma_off_below"] == sigma_off


def test_a_cell_the_study_wrote_feeds_the_gate_report(generator, thermometer, tmp_path) -> None:
    """Study loop -> thermometer -> gate table, with no file written by hand."""
    pytest.skip(
        "TODO(pilot report): the Algorithm 18 gate report is being rewritten "
        "(scripts/tempering_pilot_report.py); re-enable once its decision fields "
        "(knob, direction, gate, t_max) are final and assert them here.",
    )


def test_the_study_loop_resolves_af3() -> None:
    from tps_cofolding.evaluation.tps.studies import oneopes

    assert oneopes.resolve_integrator(
        cli_integrator="heun_churn", rollout_integrator="af3", score_tempering=True,
    ) == "af3"
