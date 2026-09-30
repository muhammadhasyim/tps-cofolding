"""``scripts/tempering_thermometer.py`` on a synthetic cell.

The cell is written the way a OneOPES checkpoint is laid out, from paths the
Gaussian mock kernel sampled, so the temperatures the script reports have
known answers.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.backends.boltz.reverse_sde_sampler import TemperingGate
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.loop import batched_suffix_for_replica
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    _path_payload_from_replica_path,
)
from tps_cofolding.evaluation.tps.tempering_theory import (
    bandpass_amplitude,
    thermal_drift_multiplier,
)
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

REPO = Path(__file__).resolve().parents[2]
N_ATOMS = 4
N_STEPS = 8
WALKERS = 400
BETAS = (1.0, 0.8, 0.6)
# The mock has one mode of variance 100, so the theory overlay follows that
# mode; on a real system the default follows a noise-dominated one.
OVERLAY = ["--overlay-mode-variance", "100"]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location(
        "tempering_thermometer", REPO / "scripts" / "tempering_thermometer.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _mock_core(n_steps: int = N_STEPS, *, n_padding: int = 0) -> BoltzSamplerCore:
    mask = torch.cat([torch.ones(1, N_ATOMS), torch.zeros(1, n_padding)], dim=1)
    core = BoltzSamplerCore(
        GaussianPosteriorMockDiffusion(mode_variance=100.0),
        mask.to(torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
    )
    core.build_schedule(n_steps)
    return core


def _write_cell(
    root: Path,
    *,
    gate: TemperingGate | None = None,
    record: bool = True,
    thermal: bool = True,
    n_steps: int = N_STEPS,
    direction: str = "drift",
    n_padding: int = 0,
) -> Path:
    core = _mock_core(n_steps, n_padding=n_padding)
    core.tempering_gate = gate
    core.tempering_direction = direction
    kernel = BoltzHeunKernel(core, n_steps=n_steps, schedule_power=0.0)
    torch.manual_seed(11)
    replicas = []
    for group, beta in enumerate(BETAS):
        score_scale = (
            1.0 - bandpass_amplitude(beta)
            if direction == "bandpass"
            else thermal_drift_multiplier(beta)
        )
        batched = kernel.generate_path(batch_size=WALKERS, score_scale=score_scale)
        for walker in range(WALKERS):
            payload = _path_payload_from_replica_path(
                batched_suffix_for_replica(batched, walker),
            )
            if not record:
                payload.pop("step_shell_quadratic")
                payload.pop("step_virial")
            payload["config"] = {
                "kbt": 2.5,
                "bias_scale": 1.0,
                "score_scale": float(score_scale),
                "noise_scale": 1.0,
                "beta_scale": float(beta) if thermal else None,
                "tempering_mode": "score",
                "n_walkers": WALKERS,
            }
            payload["group_idx"] = group
            payload["walker_idx"] = walker
            replicas.append(payload)
    ckpt = root / "checkpoints" / "step_000000000010"
    (ckpt / "rank_000").mkdir(parents=True)
    torch.save({"replicas": replicas, "completed_round": 10}, ckpt / "rank_000" / "state.pt")
    manifest = {
        "completed_round": 10,
        "compatibility": {
            "kernel_integrator": "stochastic_heun",
            "schedule_power": None if gate is not None else 0.0,
            "tilt_placement": "innovation",
            "tempering_gate": None if gate is None else gate.canonical_dict(),
            "tempering_direction": None if direction == "drift" else direction,
        },
    }
    (ckpt / "manifest.json").write_text(json.dumps(manifest))
    return root


def _rung(report: dict, beta: float) -> dict:
    return next(r for r in report["rungs"] if abs(r["beta_scale"] - beta) < 1e-9)


def test_shell_report_reads_each_rung_at_one_over_beta(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell")
    assert script.main(["shell", str(cell), *OVERLAY]) == 0
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    assert report["kernel_integrator"] == "stochastic_heun"
    assert report["statistic_source"] == {"shell": "recorded", "virial": "recorded"}
    assert [r["beta_scale"] for r in report["rungs"]] == pytest.approx(list(BETAS))
    readings = []
    for beta in BETAS:
        rung = _rung(report, beta)
        assert rung["n_paths"] == WALKERS
        assert rung["target_temperature"] == pytest.approx(1.0 / beta)
        assert rung["virial_temperature"] == pytest.approx(
            rung["theory_virial_temperature"], rel=0.06,
        )
        assert rung["shell_temperature"] == pytest.approx(
            rung["theory_shell_temperature"], rel=0.06,
        )
        assert abs(rung["applied_shift"] - rung["shift"]) < 4 * rung["applied_shift_stderr"]
        readings.append(rung["shell_temperature"])
    assert readings[0] == pytest.approx(1.0)
    assert readings == sorted(readings)


def test_virial_reads_one_over_beta_on_a_fine_schedule(script, tmp_path) -> None:
    """The headline number: absolute, with no reference to the base rung.

    Eight steps are too coarse for it (the base rung itself reads 1.17); the
    overlay in the tests above carries that offset.
    """
    cell = _write_cell(tmp_path / "cell", n_steps=96)
    script.main(["shell", str(cell), "--window", "0.3", "3", *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    for beta in BETAS:
        assert _rung(report, beta)["virial_temperature"] == pytest.approx(
            1.0 / beta, rel=0.05,
        )


def test_shell_report_writes_the_per_step_profiles(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell")
    script.main(["shell", str(cell), *OVERLAY])
    steps = np.load(cell / "thermometry" / "steps.npz")
    assert steps["sigmas"].shape == (N_STEPS + 1,)
    assert steps["virial_temperature"].shape == (len(BETAS), N_STEPS)
    assert steps["shell_temperature"].shape == (len(BETAS), N_STEPS)
    assert steps["beta_scale"].tolist() == pytest.approx(list(BETAS))
    base_row = steps["shell_temperature"][0]
    assert base_row[1:] == pytest.approx(np.ones(N_STEPS - 1))


def test_shell_report_prices_the_ladder(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell")
    script.main(["shell", str(cell), "--beta-hot", "0.6", "--target-kl", "0.5", *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    base = report["base"]
    assert base["path_quadratic"] > 0
    fractions = base["cumulative_quadratic_by_sigma"]
    assert fractions[-1] == pytest.approx(1.0)
    assert fractions == sorted(fractions)
    implied = report["implied_rungs"]
    assert implied["beta_hot"] == 0.6 and implied["target_kl"] == 0.5
    assert implied["thermal_drift"] >= 2


def test_gated_cell_still_reports_the_shell_below_the_floor(script, tmp_path) -> None:
    gate = TemperingGate(kind="band", sigma_off_below=12.0)
    cell = _write_cell(tmp_path / "cell", gate=gate)
    script.main(["shell", str(cell), "--window", "0.1", "3", *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    assert report["tempering_gate"] == gate.canonical_dict()
    steps = np.load(cell / "thermometry" / "steps.npz")
    assert np.isfinite(steps["shell_temperature"]).all()
    assert steps["gate"].tolist()[:4] == [1.0, 1.0, 1.0, 1.0]
    assert steps["gate"].tolist()[-1] == 0.0
    # The mode has rms 10, so a floor at 12 leaves it less than half heated.
    hot = _rung(report, 0.6)
    assert hot["virial_temperature"] == pytest.approx(
        hot["theory_virial_temperature"], rel=0.06,
    )
    assert 1.05 < hot["virial_temperature"] < 1.0 / 0.6 - 0.1


def test_bandpass_cell_is_read_against_the_bandpass_law(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell", direction="bandpass", n_steps=96)
    script.main(["shell", str(cell), "--window", "0.3", "3", *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    assert report["tempering_direction"] == "bandpass"
    for beta in BETAS:
        rung = _rung(report, beta)
        assert rung["shift"] == pytest.approx(-bandpass_amplitude(beta))
        assert rung["target_temperature"] == pytest.approx(1.0 / beta)
        # The mode has rms 10, so below sigma = 3 it is resolved and reads 1/beta.
        assert rung["virial_temperature"] == pytest.approx(1.0 / beta, rel=0.06)
        assert rung["virial_temperature"] == pytest.approx(
            rung["theory_virial_temperature"], rel=0.05,
        )


def test_bandpass_leaves_the_noise_dominated_shell_at_nominal(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell", direction="bandpass", n_steps=96)
    script.main(["shell", str(cell), "--window", "60", "300", *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    hot = _rung(report, 0.6)
    assert hot["shell_temperature"] == pytest.approx(1.0, abs=0.06)
    assert hot["shell_temperature"] == pytest.approx(
        hot["theory_shell_temperature"], rel=0.05,
    )


def test_bandpass_rung_without_a_recorded_beta_is_relabelled_by_amplitude(
    script, tmp_path,
) -> None:
    cell = _write_cell(tmp_path / "cell", direction="bandpass", thermal=False)
    script.main(["shell", str(cell), *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    assert [r["beta_scale"] for r in report["rungs"]] == pytest.approx(list(BETAS))
    assert not any(r["beta_scale_configured"] for r in report["rungs"])


def test_implied_rungs_price_the_tilt_the_cell_ran(script, tmp_path) -> None:
    beta_hot, target = 0.6, 0.05
    flags = ["--beta-hot", str(beta_hot), "--target-kl", str(target), *OVERLAY]
    counts = {}
    for direction in ("drift", "bandpass"):
        cell = _write_cell(tmp_path / direction, direction=direction)
        script.main(["shell", str(cell), *flags])
        report = json.loads((cell / "thermometry" / "shell.json").read_text())
        quadratic = _rung(report, 1.0)["path_quadratic"]
        span = bandpass_amplitude(beta_hot) if direction == "bandpass" else 0.5 * (1 - beta_hot)
        spacing = np.sqrt(2.0 * target / quadratic)
        implied = report["implied_rungs"]
        assert implied["cell_tilt"] == 1 + int(np.ceil(span / spacing - 1e-12))
        assert implied["cell_tilt_quadratic"] == pytest.approx(quadratic)
        counts[direction] = implied
    assert counts["drift"]["cell_tilt"] == counts["drift"]["thermal_drift"]
    # The band-pass direction costs about 1/2 per resolved mode; the drift
    # direction costs ln(tau_max / a), here 5.5, at under half the shift.
    assert counts["bandpass"]["cell_tilt"] < counts["drift"]["cell_tilt"]


def test_older_checkpoints_fall_back_to_the_stored_path(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell", record=False, thermal=False)
    script.main(["shell", str(cell), *OVERLAY])
    report = json.loads((cell / "thermometry" / "shell.json").read_text())
    assert report["statistic_source"] == {
        "shell": "quadratic_over_gate", "virial": "realized_drift",
    }
    # Legacy rungs carry no beta_scale; it is derived from the drift multiplier.
    assert [r["beta_scale"] for r in report["rungs"]] == pytest.approx(list(BETAS))
    assert not any(r["beta_scale_configured"] for r in report["rungs"])
    hot = _rung(report, 0.6)
    assert hot["shell_temperature"] == pytest.approx(
        hot["theory_shell_temperature"], rel=0.06,
    )


def test_structure_report_reads_the_heated_modes(script, tmp_path) -> None:
    cell = _write_cell(tmp_path / "cell", n_steps=96)
    assert script.main(["structure", str(cell), "--n-modes", "6", "--no-align"]) == 0
    report = json.loads((cell / "thermometry" / "structure.json").read_text())
    assert report["base"]["n_structures"] == WALKERS
    hot = next(r for r in report["rungs"] if abs(r["beta_scale"] - 0.6) < 1e-9)
    assert len(hot["softness"]) == 6
    assert np.mean(hot["softness"]) == pytest.approx(100.0, rel=0.15)
    assert np.mean(hot["variance_ratio"]) == pytest.approx(1.0 / 0.6, rel=0.12)


SHAPED_ATOMS = 45
SHAPED_WALKERS = 60


def _shaped_chain(generator: torch.Generator) -> torch.Tensor:
    """A self-avoiding chain with 1.5-unit bonds: a structure with a shape."""
    atoms = [torch.zeros(3, dtype=torch.float64)]
    while len(atoms) < SHAPED_ATOMS:
        step = torch.randn(3, generator=generator, dtype=torch.float64)
        candidate = atoms[-1] + 1.5 * step / step.norm()
        earlier = torch.stack(atoms[:-1]) if len(atoms) > 1 else candidate.new_zeros(0, 3)
        if earlier.numel() == 0 or float((earlier - candidate).norm(dim=-1).min()) > 2.2:
            atoms.append(candidate)
    return torch.stack(atoms)


def _write_cif(path: Path, coords: torch.Tensor) -> None:
    """Three atoms per residue, N CA C, laid out as the structure dump writes them."""
    columns = (
        "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id",
        "label_comp_id", "label_seq_id", "auth_seq_id", "pdbx_PDB_ins_code",
        "label_asym_id", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
        "label_entity_id", "auth_asym_id", "auth_comp_id", "B_iso_or_equiv",
        "pdbx_PDB_model_num",
    )
    header = ["data_model", "loop_", *(f"_atom_site.{name}" for name in columns)]
    rows = []
    for i, (x, y, z) in enumerate(coords.tolist()):
        name = ("N", "CA", "C")[i % 3]
        seq = i // 3 + 1
        rows.append(
            f"ATOM {i + 1} {name[0]} {name} . ALA {seq} {seq} ? A "
            f"{x:.5f} {y:.5f} {z:.5f} 1 1 A ALA 100.000 1",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(header + rows) + "\n")


def _shaped_round(
    reference: torch.Tensor,
    generator: torch.Generator,
    *,
    amplitude: float,
    n_padding: int,
) -> list[tuple[int, int, float, torch.Tensor]]:
    """One independent draw of every walker: ``(group, walker, beta, terminal)``."""
    out = []
    for group, beta in enumerate(BETAS):
        for walker in range(SHAPED_WALKERS):
            noise = torch.randn(SHAPED_ATOMS, 3, generator=generator, dtype=torch.float64)
            spin, _r = torch.linalg.qr(
                torch.randn(3, 3, generator=generator, dtype=torch.float64),
            )
            if torch.linalg.det(spin) < 0:
                spin[:, 0] = -spin[:, 0]
            terminal = (reference + amplitude / beta**0.5 * noise) @ spin + 3.0
            if n_padding:
                padding = 40.0 + 0.3 * torch.randn(
                    n_padding, 3, generator=generator, dtype=torch.float64,
                )
                terminal = torch.cat([terminal, padding])
            out.append((group, walker, beta, terminal))
    return out


def _write_shaped_cell(
    root: Path,
    *,
    with_cif: bool = True,
    amplitude: float = 0.25,
    n_padding: int = 0,
    n_snapshots: int = 0,
) -> Path:
    """Terminals are one chain plus isotropic noise of variance ``amplitude^2 / beta``.

    ``n_padding`` appends rows that are not atoms but do not sit at the origin
    either, as the churn kernel leaves them: collapsed onto one another.
    ``n_snapshots`` writes that many rounds of structure dumps, each an
    independent draw; the checkpoint holds the last round.
    """
    gen = torch.Generator().manual_seed(21)
    reference = _shaped_chain(gen)
    last_round = 3
    rounds = {
        step: _shaped_round(reference, gen, amplitude=amplitude, n_padding=n_padding)
        for step in range(last_round - max(n_snapshots, 1) + 1, last_round + 1)
    }
    replicas = []
    for group, walker, beta, terminal in rounds[last_round]:
        trajectory = torch.stack([torch.zeros_like(terminal), terminal])[:, None]
        replicas.append(
            {
                "trajectory": trajectory.to(torch.float32),
                "sigmas": torch.tensor([1.0, 0.0]),
                "config": {
                    "kbt": 2.5,
                    "score_scale": float(thermal_drift_multiplier(beta)),
                    "noise_scale": 1.0,
                    "beta_scale": float(beta),
                    "n_walkers": SHAPED_WALKERS,
                },
                "group_idx": group,
                "walker_idx": walker,
            },
        )
    ckpt = root / "checkpoints" / f"step_{last_round:012d}-0123456789ab"
    (ckpt / "rank_000").mkdir(parents=True)
    torch.save(
        {"replicas": replicas, "completed_round": last_round}, ckpt / "rank_000" / "state.pt",
    )
    (ckpt / "manifest.json").write_text(
        json.dumps(
            {"completed_round": last_round, "compatibility": {"tilt_placement": "innovation"}},
        ),
    )
    if n_snapshots:
        for step, walkers in rounds.items():
            snapshot = root / "checkpoints" / f"step_{step:012d}" / "structures"
            snapshot.mkdir(parents=True)
            betas = np.asarray([w[2] for w in walkers])
            np.savez_compressed(
                snapshot / "all_walkers.npz",
                coords=torch.stack([w[3] for w in walkers]).to(torch.float32).numpy(),
                replica_idx=np.asarray([w[0] for w in walkers], dtype=np.int32),
                walker_idx=np.asarray([w[1] for w in walkers], dtype=np.int32),
                mc_step=np.full(len(walkers), step, dtype=np.int32),
                score_scale=np.asarray([thermal_drift_multiplier(b) for b in betas]),
                noise_scale=np.ones(len(walkers)),
                beta_scale=np.where(betas == 1.0, np.nan, betas),
                log_path_weight=np.zeros(len(walkers)),
            )
    if with_cif:
        _write_cif(
            root / "checkpoints" / f"step_{last_round:012d}" / "structures" / "r000_w000.cif",
            rounds[last_round][0][3][:SHAPED_ATOMS],
        )
    return root


def test_structure_report_scores_each_rung_against_the_base_medoid(script, tmp_path) -> None:
    cell = _write_shaped_cell(tmp_path / "cell")
    assert script.main(["structure", str(cell), "--n-modes", "6"]) == 0
    report = json.loads((cell / "thermometry" / "structure.json").read_text())
    assert report["lddt"]["selection"] == "CA"
    assert report["lddt"]["n_atoms"] == SHAPED_ATOMS // 3
    base = report["base"]
    assert base["medoid"]["group_idx"] == 0
    assert 0 <= base["medoid"]["walker_idx"] < SHAPED_WALKERS
    assert 0.6 < base["lddt_to_medoid"] < 1.0
    drops = []
    for beta in BETAS[1:]:
        rung = next(r for r in report["rungs"] if abs(r["beta_scale"] - beta) < 1e-9)
        assert rung["lddt_to_base_medoid"] < base["lddt_to_medoid"]
        assert rung["lddt_drop"] == pytest.approx(
            base["lddt_to_medoid"] - rung["lddt_to_base_medoid"],
        )
        drops.append(rung["lddt_drop"])
    assert 0.0 < drops[0] < drops[1]


def test_structure_report_reads_the_temperature_of_bonds_and_angles(script, tmp_path) -> None:
    cell = _write_shaped_cell(tmp_path / "cell", amplitude=0.03)
    script.main(["structure", str(cell), "--n-modes", "6"])
    report = json.loads((cell / "thermometry" / "structure.json").read_text())
    assert report["base"]["n_bonds"] == SHAPED_ATOMS - 1
    assert report["base"]["n_angles"] >= SHAPED_ATOMS - 2
    for beta in BETAS[1:]:
        rung = next(r for r in report["rungs"] if abs(r["beta_scale"] - beta) < 1e-9)
        # Every mode of this cell is heated, the stiff ones included.
        assert rung["bond_variance_ratio"] == pytest.approx(1.0 / beta, rel=0.15)
        assert rung["angle_variance_ratio"] == pytest.approx(1.0 / beta, rel=0.15)


def test_structure_report_leaves_out_rows_the_dumped_structure_does_not_name(
    script, tmp_path,
) -> None:
    cell = _write_shaped_cell(tmp_path / "cell", amplitude=0.03, n_padding=5)
    script.main(["structure", str(cell), "--n-modes", "6"])
    report = json.loads((cell / "thermometry" / "structure.json").read_text())
    assert report["atoms"] == {"n_rows": SHAPED_ATOMS + 5, "n_atoms": SHAPED_ATOMS, "from": "mmcif"}
    assert report["base"]["n_bonds"] == SHAPED_ATOMS - 1
    rung = next(r for r in report["rungs"] if abs(r["beta_scale"] - 0.6) < 1e-9)
    assert rung["bond_variance_ratio"] == pytest.approx(1.0 / 0.6, rel=0.15)


def test_structure_report_pools_every_dumped_round(script, tmp_path) -> None:
    """Rounds of an unbiased cell with no exchange are independent draws, and
    a few dozen walkers cannot resolve a 10% change of a mode's variance."""
    cell = _write_shaped_cell(tmp_path / "cell", n_snapshots=3)
    script.main(["structure", str(cell), "--n-modes", "6"])
    report = json.loads((cell / "thermometry" / "structure.json").read_text())
    assert report["structures"] == {"from": "snapshots", "n_rounds": 3}
    assert report["base"]["n_structures"] == 3 * SHAPED_WALKERS
    assert [r["n_structures"] for r in report["rungs"]] == [3 * SHAPED_WALKERS] * 2
    assert report["lddt"]["selection"] == "CA"
    for beta in BETAS[1:]:
        rung = next(r for r in report["rungs"] if abs(r["beta_scale"] - beta) < 1e-9)
        assert rung["bond_variance_ratio"] == pytest.approx(1.0 / beta, rel=0.08)

    script.main(["structure", str(cell), "--n-modes", "6", "--latest-only"])
    report = json.loads((cell / "thermometry" / "structure.json").read_text())
    assert report["structures"] == {"from": "checkpoint", "n_rounds": 1}
    assert report["base"]["n_structures"] == SHAPED_WALKERS


def test_structure_report_scores_every_atom_when_no_structure_was_dumped(
    script, tmp_path,
) -> None:
    cell = _write_shaped_cell(tmp_path / "cell", with_cif=False)
    script.main(["structure", str(cell), "--n-modes", "6"])
    report = json.loads((cell / "thermometry" / "structure.json").read_text())
    assert report["lddt"]["selection"] == "all"
    assert report["lddt"]["n_atoms"] == SHAPED_ATOMS
    assert report["lddt"]["source"] is None
    assert report["atoms"] == {
        "n_rows": SHAPED_ATOMS, "n_atoms": SHAPED_ATOMS, "from": "nonzero_rows",
    }
    assert report["structures"] == {"from": "checkpoint", "n_rounds": 1}


class _BoltzLikeCore:
    def _call_denoiser(self, x, sigma, *, batch_size):
        return x * 0.5 + float(sigma) + float(batch_size)


class _GenericCore:
    def call_denoiser(self, x, sigma):
        return x * 0.25 + float(sigma)


class _Kernel:
    def __init__(self, core) -> None:
        self.core = core


class _Wrapped:
    def __init__(self, core) -> None:
        self.inner = _Kernel(core)


def test_denoiser_is_taken_from_the_kernels_own_core(script) -> None:
    x = torch.ones(3, 2, 3)
    boltz = script.denoiser_from_kernel(_Kernel(_BoltzLikeCore()))
    assert torch.equal(boltz(x, 2.0), x * 0.5 + 2.0 + 3.0)
    generic = script.denoiser_from_kernel(_Wrapped(_GenericCore()))
    assert torch.equal(generic(x, 2.0), x * 0.25 + 2.0)
    with pytest.raises(TypeError, match="sampler core"):
        script.denoiser_from_kernel(object())


@pytest.mark.parametrize("n_padding", [0, 3])
def test_model_report_reads_the_stein_ratio_of_each_rung(script, tmp_path, n_padding) -> None:
    cell = _write_cell(tmp_path / "cell", n_steps=96, n_padding=n_padding)
    campaign = tmp_path / "cell.yaml"
    campaign.write_text("name: cell\nsystem: {}\nstudy: {}\n")
    core = _mock_core(96, n_padding=n_padding)
    kernel = BoltzHeunKernel(core, n_steps=96, schedule_power=0.0)
    seen_rows: list[int] = []
    call_denoiser = core._call_denoiser

    def _spy(x, sigma, *, batch_size):
        seen_rows.append(int(x.shape[1]))
        return call_denoiser(x, sigma, batch_size=batch_size)

    core._call_denoiser = _spy
    probes = ["3", "10", "30"]
    with patch(
        "tps_cofolding.evaluation.tps.studies._kernel_build.build_live_kernel_for_backend",
        return_value=(kernel, {}),
    ) as build:
        assert script.main(
            [
                "model", str(cell), "--yaml", str(campaign), "--device", "cpu",
                "--sigma-probe", *probes, "--max-samples", "400", "--batch", "100",
                "--n-probes", "4",
            ],
        ) == 0
    built_with = build.call_args.args[0]
    assert built_with["system"]["boltz_inference_dtype"] == "float32"
    assert built_with["system"]["boltz_compile"] is False
    # The network takes the padded layout it was built for.
    assert set(seen_rows) == {N_ATOMS + n_padding}
    report = json.loads((cell / "thermometry" / "model.json").read_text())
    assert report["n_atoms"] == N_ATOMS
    for beta in BETAS:
        rung = _rung(report, beta)
        assert [p["sigma_probe"] for p in rung["probes"]] == [3.0, 10.0, 30.0]
        for probe in rung["probes"]:
            weight = 100.0 / (100.0 + probe["sigma_probe"] ** 2)
            assert probe["n_samples"] == 400
            assert probe["divergence"] == pytest.approx(
                weight * (3 * N_ATOMS - 3), rel=0.05,
            )
            assert probe["stein_ratio"] == pytest.approx(
                1.0 + (1.0 / beta - 1.0) * weight, rel=0.08,
            )


def test_missing_checkpoint_is_reported(script, tmp_path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        script.main(["shell", str(tmp_path / "empty")])
