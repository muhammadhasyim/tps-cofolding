#!/usr/bin/env python
"""Read the temperature of each rung of a tempered cell from its own model.

Three subcommands, all read-only on the cell except for ``<cell>/thermometry``:

``shell``
    No model calls. From the latest checkpoint it reduces the per-step
    statistics every path carries to a virial temperature (absolute) and a
    noise-shell temperature (relative to the base rung) per rung and per noise
    level, audits the drift shift each rung was actually drawn with, and
    prices the ladder by noise level. The harmonic theory of
    :mod:`tps_cofolding.evaluation.tps.tempering_theory` is evaluated on the
    same schedule, gate and placement as an overlay.

``structure``
    No model calls. Variance of each hot rung along the base rung's principal
    modes, against the softness of each mode; lDDT of every rung against the
    base rung's medoid (C-alpha atoms when the cell dumped an mmCIF at that
    step, every atom otherwise); and the variance of bond and 1-3 distances
    over the base rung's, which is the temperature of the stiffest modes.
    Structures are pooled over every round the cell dumped, which is right
    for cells that redraw every walker each round; ``--latest-only`` reads
    the checkpoint alone.

``model``
    Loads the model. Stein-ratio thermometer at a few probe noise levels on a
    subsample of each rung's terminal structures.

A rung written the legacy way carries no ``beta_scale``; it is derived from
its drift multiplier, so legacy ``score_scale = 0.85`` is reported as
``beta_scale = 0.70``. In a band-pass cell it is derived from the amplitude.

Examples
--------
::

    pixi run python scripts/tempering_thermometer.py shell \\
        outputs/ablation_5x11_adaptive_sigma/mek1/composite_explore

    pixi run python scripts/tempering_thermometer.py model \\
        outputs/tempering_pilot/mek1_floor0p3 \\
        --yaml data/campaigns/studies/tempering_pilot/mek1_floor0p3.yaml \\
        --sigma-probe 0.3 1 3 10 --max-samples 64
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tps_cofolding.backends.boltz.reverse_sde_sampler import (  # noqa: E402
    TemperingGate,
    resolve_tempering_window,
    tempering_gate_value,
)
from tps_cofolding.evaluation.tps import tempering_theory as theory  # noqa: E402
from tps_cofolding.evaluation.tps import thermometry  # noqa: E402
from tps_cofolding.physics.tilt import drift_shift_scale  # noqa: E402

logger = logging.getLogger("tempering_thermometer")
OUT_SUBDIR = "thermometry"
HEUN_INTEGRATORS = frozenset({"stochastic_heun", "heun_sde"})
#: Atoms scored by lDDT when no C-alpha selection is available.
MAX_LDDT_ATOMS = 512
#: Base structures the medoid is chosen among.
MAX_MEDOID_STRUCTURES = 256
#: mmCIF coordinates carry three decimals.
CIF_MATCH_TOLERANCE = 5e-3
#: Sigma bands (upper, lower] in coordinate units, for the per-band tables.
SIGMA_BANDS: tuple[tuple[float, float], ...] = (
    (math.inf, 300.0),
    (300.0, 50.0),
    (50.0, 10.0),
    (10.0, 3.0),
    (3.0, 1.0),
    (1.0, 0.3),
    (0.3, 0.1),
    (0.1, 0.03),
    (0.03, 0.0),
)


@dataclass
class Rung:
    """Every path of one ``(score_scale, noise_scale)`` rung."""

    score_scale: float
    noise_scale: float
    configured_beta: float | None
    direction: str = "drift"
    paths: list[dict[str, Any]] = field(default_factory=list)

    @property
    def shift(self) -> float:
        return float(
            drift_shift_scale(score_scale=self.score_scale, noise_scale=self.noise_scale),
        )

    @property
    def beta_scale(self) -> float:
        if self.configured_beta is not None:
            return float(self.configured_beta)
        if self.direction == "bandpass":
            return 1.0 / theory.bandpass_temperature(-self.shift)
        return theory.beta_from_drift_multiplier(self.score_scale, self.noise_scale)

    @property
    def target_temperature(self) -> float | None:
        """Temperature factor of a fully heated mode; ``None`` if it diverges."""
        if self.configured_beta is not None:
            return 1.0 / float(self.configured_beta)
        if self.direction == "bandpass":
            return theory.bandpass_temperature(-self.shift)
        if 1.0 + 2.0 * self.shift <= 0.0:
            return None
        return theory.continuum_temperature(self.shift, self.noise_scale)

    @property
    def key(self) -> tuple[float, float]:
        return (round(self.score_scale, 9), round(self.noise_scale, 9))

    @property
    def is_base(self) -> bool:
        return abs(self.shift) < 1e-12 and abs(self.noise_scale - 1.0) < 1e-12


def find_checkpoint(cell: Path, name: str | None) -> Path:
    """Checkpoint directory ``name`` of ``cell``, or its most advanced one."""
    root = cell / "checkpoints"
    if name is not None:
        chosen = root / name
        if not chosen.is_dir():
            raise FileNotFoundError(f"no checkpoint {name!r} under {root}")
        return chosen
    candidates = sorted(
        p for p in root.glob("step_*") if any(p.glob("rank_*/state.pt"))
    ) if root.is_dir() else []
    if not candidates:
        raise FileNotFoundError(f"no checkpoint with a rank_*/state.pt under {root}")
    return candidates[-1]


def load_replicas(checkpoint: Path) -> list[dict[str, Any]]:
    """Replica payloads of every rank shard, in shard order."""
    replicas: list[dict[str, Any]] = []
    for shard in sorted(checkpoint.glob("rank_*/state.pt")):
        state = torch.load(shard, map_location="cpu", weights_only=True)
        replicas.extend(state.get("replicas", []))
    if not replicas:
        raise FileNotFoundError(f"checkpoint {checkpoint} holds no replica paths")
    return replicas


def load_compatibility(checkpoint: Path) -> dict[str, Any]:
    manifest = checkpoint / "manifest.json"
    if not manifest.is_file():
        return {}
    return dict(json.loads(manifest.read_text()).get("compatibility") or {})


def tilt_direction(compat: dict[str, Any]) -> str:
    """Tilt direction the cell ran; manifests written before it existed are drift."""
    return str(compat.get("tempering_direction") or "drift")


def group_rungs(replicas: list[dict[str, Any]], direction: str = "drift") -> list[Rung]:
    """Group paths by rung, base rung first, then by falling ``beta_scale``."""
    rungs: dict[tuple[float, float], Rung] = {}
    for rep in replicas:
        cfg = rep.get("config") or {}
        key = (
            round(float(cfg.get("score_scale", 1.0)), 9),
            round(float(cfg.get("noise_scale", 1.0)), 9),
        )
        if key not in rungs:
            beta = cfg.get("beta_scale")
            rungs[key] = Rung(
                score_scale=key[0],
                noise_scale=key[1],
                configured_beta=float(beta) if beta is not None else None,
                direction=direction,
            )
        rungs[key].paths.append(rep)
    return sorted(rungs.values(), key=lambda r: (not r.is_base, -r.beta_scale))


def step_gate(sigmas: list[float], compat: dict[str, Any]) -> list[float]:
    """Gate the sampler applied at each step, rebuilt from the manifest."""
    raw_gate = compat.get("tempering_gate")
    gate = TemperingGate(**raw_gate) if raw_gate else None
    positive = [s for s in sigmas if s > 0.0]
    native_max, native_min = positive[0], positive[-1]
    if compat.get("kernel_integrator") in HEUN_INTEGRATORS or not compat:
        # The Boltz stochastic-Heun path ramps over the schedule's own bounds.
        sigma_max, sigma_min = float(sigmas[0]), float(sigmas[-1])
    else:
        sigma_max, sigma_min = resolve_tempering_window(
            native_max,
            native_min,
            sigma_tempering_max=compat.get("sigma_tempering_max"),
            sigma_tempering_min=compat.get("sigma_tempering_min"),
        )
    power = compat.get("schedule_power")
    return [
        tempering_gate_value(
            float(s),
            gate=gate,
            sigma_max=sigma_max,
            sigma_min=sigma_min,
            power=2.0 if power is None else float(power),
        )
        for s in sigmas[:-1]
    ]


def _stat(rep: dict[str, Any], key: str) -> torch.Tensor | None:
    value = rep.get(key)
    if value is None:
        return None
    return torch.as_tensor(value, dtype=torch.float64).reshape(-1)


def _rung_mean(rung: Rung, key: str) -> torch.Tensor | None:
    rows = [_stat(rep, key) for rep in rung.paths]
    if any(row is None for row in rows):
        return None
    return torch.nanmean(torch.stack(rows), dim=0)


def rung_profiles(
    rung: Rung,
    sigmas: list[float],
    gate: list[float],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, str]]:
    """Per-step ``(virial temperature, shell statistic)`` of one rung."""
    sources: dict[str, str] = {}
    gate_t = torch.tensor(gate, dtype=torch.float64)

    shell = _rung_mean(rung, "step_shell_quadratic")
    sources["shell"] = "recorded"
    if shell is None:
        quadratic = _rung_mean(rung, "step_score_quadratic")
        if quadratic is None:
            raise ValueError("paths carry neither shell nor score quadratic statistics")
        shell = torch.where(
            gate_t > 0.0,
            quadratic / gate_t.clamp(min=1e-300) ** 2,
            torch.full_like(quadratic, float("nan")),
        )
        sources["shell"] = "quadratic_over_gate"

    virial = _rung_mean(rung, "step_virial")
    sources["virial"] = "recorded"
    dof = _rung_mean(rung, "step_noise_dof")
    if virial is None:
        rows = []
        for rep in rung.paths:
            rows.append(
                thermometry.realized_drift_virial(
                    torch.as_tensor(rep["trajectory"]),
                    torch.as_tensor(rep["step_eps"]),
                    torch.tensor(sigmas, dtype=torch.float64),
                    shift=rung.shift,
                    gate=gate,
                    noise_scale=rung.noise_scale,
                    atom_mask=_atom_mask(rep),
                ).mean(dim=1),
            )
        virial = torch.stack(rows).mean(dim=0)
        sources["virial"] = "realized_drift"
    if dof is None:
        n_real = float(_atom_mask(rung.paths[0]).sum())
        dof = torch.full_like(virial, 3.0 * n_real)
    return thermometry.virial_temperature(virial, dof), shell, sources


def _atom_mask(rep: dict[str, Any]) -> torch.Tensor:
    """Real atoms of a stored path: padding stays at the origin throughout."""
    terminal = torch.as_tensor(rep["trajectory"])[-1]
    return (terminal.abs().sum(dim=-1) > 0).to(dtype=torch.float64).reshape(
        terminal.shape[0], -1,
    )[0]


def _window_mean(values: torch.Tensor, sigmas: list[float], lo: float, hi: float) -> float:
    picked = [
        float(v) for v, s in zip(values.tolist(), sigmas[:-1])
        if lo <= s <= hi and math.isfinite(v)
    ]
    return float(np.mean(picked)) if picked else float("nan")


def _band_means(values: torch.Tensor, sigmas: list[float]) -> list[float | None]:
    out: list[float | None] = []
    for hi, lo in SIGMA_BANDS:
        picked = [
            float(v) for v, s in zip(values.tolist(), sigmas[:-1])
            if lo < s <= hi and math.isfinite(v)
        ]
        out.append(float(np.mean(picked)) if picked else None)
    return out


def _theory_profile(
    rung: Rung,
    sigmas: list[float],
    gate: list[float],
    compat: dict[str, Any],
    mode_variance: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Harmonic ``(rung, base)`` shell profiles on the cell's own sampler."""
    integrator = (
        "stochastic_heun"
        if compat.get("kernel_integrator") in HEUN_INTEGRATORS or not compat
        else "euler"
    )
    kwargs = {
        "gate": gate,
        "placement": compat.get("tilt_placement") or "legacy_corrector",
        "integrator": integrator,
        "direction": rung.direction,
    }
    hot = theory.harmonic_mode_temperature(
        sigmas, mode_variance, shift=rung.shift, noise_scale=rung.noise_scale, **kwargs,
    )
    base = theory.harmonic_mode_temperature(sigmas, mode_variance, shift=0.0, **kwargs)
    return (
        torch.tensor(hot.shell_temperature, dtype=torch.float64),
        torch.tensor(base.shell_temperature, dtype=torch.float64),
    )


def shell_report(cell: Path, args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = find_checkpoint(cell, args.checkpoint)
    compat = load_compatibility(checkpoint)
    direction = tilt_direction(compat)
    rungs = group_rungs(load_replicas(checkpoint), direction)
    sigmas = [float(s) for s in torch.as_tensor(rungs[0].paths[0]["sigmas"]).tolist()]
    gate = step_gate(sigmas, compat)
    base_rungs = [r for r in rungs if r.is_base]
    if not base_rungs:
        raise ValueError(f"{cell} has no untempered rung to read the shell against")

    lo, hi = float(args.window[0]), float(args.window[1])
    profiles = [rung_profiles(rung, sigmas, gate) for rung in rungs]
    shell_stack = torch.stack([p[1] for p in profiles])
    shell_ratio = thermometry.shell_temperature_map(
        shell_stack,
        base_mask=torch.tensor([r.is_base for r in rungs]),
    )
    sources = profiles[0][2]

    rows: list[dict[str, Any]] = []
    for idx, rung in enumerate(rungs):
        virial_t = profiles[idx][0]
        theory_hot, theory_base = _theory_profile(
            rung, sigmas, gate, compat, float(args.overlay_mode_variance),
        )
        linear = torch.stack([_stat(rep, "step_score_linear").sum() for rep in rung.paths])
        quadratic = torch.stack(
            [_stat(rep, "step_score_quadratic").sum() for rep in rung.paths],
        )
        row: dict[str, Any] = {
            "beta_scale": rung.beta_scale,
            "beta_scale_configured": rung.configured_beta is not None,
            "score_scale": rung.score_scale,
            "noise_scale": rung.noise_scale,
            "shift": rung.shift,
            "n_paths": len(rung.paths),
            "target_temperature": rung.target_temperature,
            "virial_temperature": _window_mean(virial_t, sigmas, lo, hi),
            "shell_temperature": _window_mean(shell_ratio[idx], sigmas, lo, hi),
            "theory_virial_temperature": _window_mean(theory_hot, sigmas, lo, hi),
            "theory_shell_temperature": _window_mean(
                theory_hot / theory_base, sigmas, lo, hi,
            ),
            "virial_by_band": _band_means(virial_t, sigmas),
            "shell_by_band": _band_means(shell_ratio[idx], sigmas),
            "theory_virial_by_band": _band_means(theory_hot, sigmas),
            "theory_shell_by_band": _band_means(theory_hot / theory_base, sigmas),
            "path_quadratic": float(quadratic.mean()),
        }
        if float(quadratic.sum()) > 0.0:
            audit = thermometry.applied_shift_audit(linear, quadratic)
            row["applied_shift"] = audit.shift
            row["applied_shift_stderr"] = audit.stderr
        rows.append(row)

    base_shell = torch.nanmean(
        torch.stack([shell_stack[i] for i, r in enumerate(rungs) if r.is_base]), dim=0,
    )
    base_quadratic = float(torch.nan_to_num(base_shell).sum())
    cumulative = thermometry.cumulative_quadratic_by_sigma(
        torch.nan_to_num(base_shell), sigmas,
    )
    below = {
        str(edge): float(
            sum(v for v, s in zip(torch.nan_to_num(base_shell).tolist(), sigmas[:-1]) if s < edge)
            / base_quadratic,
        )
        for edge in (1.0, 0.3, 0.1)
    }
    # The tilt the cell ran, gate and direction included, priced on the base rung.
    cell_quadratic = float(
        np.mean([row["path_quadratic"] for row, r in zip(rows, rungs) if r.is_base]),
    )
    hot_shift = (
        theory.bandpass_amplitude(args.beta_hot)
        if direction == "bandpass"
        else abs(theory.thermal_drift_shift(args.beta_hot))
    )
    report = {
        "cell": str(cell),
        "checkpoint": checkpoint.name,
        "kernel_integrator": compat.get("kernel_integrator"),
        "tilt_placement": compat.get("tilt_placement"),
        "tempering_gate": compat.get("tempering_gate"),
        "tempering_direction": direction,
        "schedule_power": compat.get("schedule_power"),
        "statistic_source": sources,
        "window": [lo, hi],
        "overlay_mode_variance": float(args.overlay_mode_variance),
        "sigma_bands": [[None if math.isinf(h) else h, low] for h, low in SIGMA_BANDS],
        "rungs": rows,
        "base": {
            "path_quadratic": base_quadratic,
            "cumulative_quadratic_by_sigma": [float(v) for v in cumulative.tolist()],
            "quadratic_fraction_below_sigma": below,
        },
        "implied_rungs": {
            "beta_hot": float(args.beta_hot),
            "target_kl": float(args.target_kl),
            "cell_tilt": (
                thermometry.rungs_for_shift(
                    cell_quadratic, shift=hot_shift, target_kl=args.target_kl,
                )
                if cell_quadratic > 0.0
                else None
            ),
            "cell_tilt_quadratic": cell_quadratic,
            "thermal_drift": thermometry.implied_rung_count(
                base_quadratic, beta_hot=args.beta_hot, target_kl=args.target_kl,
            ),
            "legacy_score": thermometry.implied_rung_count(
                base_quadratic,
                beta_hot=theory.thermal_drift_multiplier(args.beta_hot),
                target_kl=args.target_kl,
                shift_per_unit=1.0,
            ),
        },
    }
    out = cell / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "shell.json").write_text(json.dumps(report, indent=1) + "\n")
    np.savez_compressed(
        out / "steps.npz",
        sigmas=np.asarray(sigmas),
        gate=np.asarray(gate),
        beta_scale=np.asarray([r.beta_scale for r in rungs]),
        shift=np.asarray([r.shift for r in rungs]),
        virial_temperature=torch.stack([p[0] for p in profiles]).numpy(),
        shell_quadratic=shell_stack.numpy(),
        shell_temperature=shell_ratio.numpy(),
    )
    return report


def _terminal_rows(rung: Rung, max_samples: int | None = None) -> torch.Tensor:
    """Terminal of every path, every coordinate row, padding included."""
    frames = [torch.as_tensor(rep["trajectory"])[-1] for rep in rung.paths]
    stacked = torch.cat([f.reshape(-1, *f.shape[-2:]) for f in frames], dim=0)
    return stacked if max_samples is None else stacked[: int(max_samples)]


def snapshot_dir(checkpoint: Path) -> Path:
    """Structure dump of a checkpoint's step; it sits beside the generation."""
    return checkpoint.parent / checkpoint.name.split("-")[0] / "structures"


@dataclass(frozen=True)
class DumpedAtoms:
    """Atoms of one dumped mmCIF, located in the stored coordinate rows."""

    rows: torch.Tensor
    calpha: torch.Tensor
    source: str


def dumped_atoms(checkpoint: Path, rungs: list[Rung]) -> DumpedAtoms | None:
    """Coordinate rows that are atoms, and which of them are protein C-alpha.

    Atom names come from one mmCIF the cell dumped at this step. Its atoms
    are matched to the stored terminal of the same walker by position, so no
    assumption is made about the order the file lists them in, and rows the
    file does not name (window padding) are left out.
    """
    snapshot = snapshot_dir(checkpoint)
    if not snapshot.is_dir():
        return None
    try:
        import gemmi
        from scipy.spatial import cKDTree
    except ImportError:
        return None
    for rung in rungs:
        for rep in rung.paths:
            if "group_idx" not in rep or "walker_idx" not in rep:
                continue
            cif = snapshot / f"r{int(rep['group_idx']):03d}_w{int(rep['walker_idx']):03d}.cif"
            if not cif.is_file():
                continue
            terminal = torch.as_tensor(rep["trajectory"])[-1].reshape(-1, 3).double().numpy()
            is_calpha, positions = [], []
            for chain in gemmi.read_structure(str(cif))[0]:
                for residue in chain:
                    amino = gemmi.find_tabulated_residue(residue.name).is_amino_acid()
                    for atom in residue:
                        is_calpha.append(amino and atom.name == "CA")
                        positions.append([atom.pos.x, atom.pos.y, atom.pos.z])
            if not positions:
                continue
            distance, index = cKDTree(terminal).query(np.asarray(positions))
            if float(distance.max()) > CIF_MATCH_TOLERANCE or len(set(index.tolist())) != len(index):
                logger.warning("%s does not match the stored terminal; it is ignored", cif)
                return None
            order = np.argsort(index)
            rows = torch.as_tensor(index[order], dtype=torch.int64)
            calpha = torch.nonzero(torch.as_tensor(np.asarray(is_calpha)[order])).reshape(-1)
            return DumpedAtoms(rows=rows, calpha=calpha, source=str(cif))
    return None


def _step_of(name: str) -> int:
    return int(name.split("-")[0].removeprefix("step_"))


def rung_structures(
    cell: Path,
    checkpoint: Path,
    rungs: list[Rung],
    *,
    latest_only: bool,
) -> tuple[dict[tuple[float, float], tuple[torch.Tensor, list[dict[str, Any]]]], dict[str, Any]]:
    """Terminals of every rung, every coordinate row, and who each belongs to.

    Every round dumped up to the checkpoint is pooled. Without dumps, or with
    ``latest_only``, the checkpoint's own paths are used.
    """
    n_rows = int(torch.as_tensor(rungs[0].paths[0]["trajectory"]).shape[-2])
    dumps = [] if latest_only else [
        npz for npz in sorted(cell.glob("checkpoints/step_*/structures/all_walkers.npz"))
        if _step_of(npz.parent.parent.name) <= _step_of(checkpoint.name)
    ]
    if not dumps:
        out = {
            rung.key: (
                _terminal_rows(rung),
                [
                    {
                        "group_idx": rep.get("group_idx"),
                        "walker_idx": rep.get("walker_idx"),
                        "mc_step": None,
                    }
                    for rep in rung.paths
                ],
            )
            for rung in rungs
        }
        return out, {"from": "checkpoint", "n_rounds": 1}
    coords: dict[tuple[float, float], list[torch.Tensor]] = {r.key: [] for r in rungs}
    owners: dict[tuple[float, float], list[dict[str, Any]]] = {r.key: [] for r in rungs}
    for npz in dumps:
        z = np.load(npz)
        if int(z["coords"].shape[1]) != n_rows:
            raise ValueError(
                f"{npz} has {z['coords'].shape[1]} coordinate rows; the checkpoint has {n_rows}",
            )
        noise = z["noise_scale"] if "noise_scale" in z.files else np.ones(len(z["score_scale"]))
        for row, (gamma, c) in enumerate(zip(z["score_scale"], noise, strict=True)):
            key = (round(float(gamma), 9), round(float(c), 9))
            if key not in coords:
                raise ValueError(
                    f"{npz} holds a walker at score_scale {float(gamma):g}, noise_scale "
                    f"{float(c):g}, which is not a rung of the checkpoint",
                )
            coords[key].append(torch.as_tensor(z["coords"][row]))
            owners[key].append(
                {
                    "group_idx": int(z["replica_idx"][row]),
                    "walker_idx": int(z["walker_idx"][row]),
                    "mc_step": int(z["mc_step"][row]),
                },
            )
    out = {
        key: (torch.stack(rows), owners[key]) for key, rows in coords.items() if rows
    }
    return out, {"from": "snapshots", "n_rounds": len(dumps)}


def _mean_and_stderr(values: torch.Tensor) -> tuple[float, float]:
    finite = values[torch.isfinite(values)]
    if int(finite.numel()) == 0:
        return float("nan"), float("nan")
    spread = float(finite.std(unbiased=True)) if int(finite.numel()) > 1 else float("nan")
    return float(finite.mean()), spread / math.sqrt(int(finite.numel()))


def structure_report(cell: Path, args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = find_checkpoint(cell, args.checkpoint)
    rungs = group_rungs(load_replicas(checkpoint), tilt_direction(load_compatibility(checkpoint)))
    base_rungs = [r for r in rungs if r.is_base]
    if not base_rungs:
        raise ValueError(f"{cell} has no untempered rung to take the modes from")
    dumped = dumped_atoms(checkpoint, base_rungs)
    n_rows = int(torch.as_tensor(base_rungs[0].paths[0]["trajectory"]).shape[-2])
    if dumped is not None:
        atom_rows, atoms_from = dumped.rows, "mmcif"
    else:
        atom_rows = torch.nonzero(_atom_mask(base_rungs[0].paths[0])).reshape(-1)
        atoms_from = "nonzero_rows"
    structures, structures_from = rung_structures(
        cell, checkpoint, rungs, latest_only=bool(args.latest_only),
    )
    base = torch.cat([structures[r.key][0][:, atom_rows] for r in base_rungs], dim=0)

    if dumped is not None and int(dumped.calpha.numel()) > 0:
        kind, selection, source = "CA", dumped.calpha, dumped.source
    else:
        kind, source = "all", None
        stride = max(1, math.ceil(int(base.shape[1]) / MAX_LDDT_ATOMS))
        selection = torch.arange(0, int(base.shape[1]), stride)
    medoid = thermometry.medoid_index(base[:MAX_MEDOID_STRUCTURES, selection])
    reference = base[medoid, selection]
    base_scores = thermometry.lddt_to_reference(base[:, selection], reference)
    others = torch.ones(int(base.shape[0]), dtype=torch.bool)
    others[medoid] = False
    base_lddt, base_lddt_stderr = _mean_and_stderr(base_scores[others])
    bonds, angles = thermometry.bonded_pairs(base[medoid])
    owner = [who for r in base_rungs for who in structures[r.key][1]][medoid]

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for rung in rungs:
        if rung.is_base:
            continue
        if rung.key not in structures:
            skipped.append({"beta_scale": rung.beta_scale, "n_structures": 0})
            continue
        hot = structures[rung.key][0][:, atom_rows]
        if int(hot.shape[0]) < int(args.min_walkers):
            skipped.append({"beta_scale": rung.beta_scale, "n_structures": int(hot.shape[0])})
            continue
        softness, ratio = thermometry.mode_variance_ratio(
            base, hot, n_modes=int(args.n_modes), align=not args.no_align,
        )
        lddt, lddt_stderr = _mean_and_stderr(
            thermometry.lddt_to_reference(hot[:, selection], reference),
        )
        rows.append(
            {
                "beta_scale": rung.beta_scale,
                "target_temperature": 1.0 / rung.beta_scale,
                "n_structures": int(hot.shape[0]),
                "softness": [float(v) for v in softness.tolist()],
                "variance_ratio": [float(v) for v in ratio.tolist()],
                "lddt_to_base_medoid": lddt,
                "lddt_stderr": lddt_stderr,
                "lddt_drop": base_lddt - lddt,
                "bond_variance_ratio": thermometry.pair_distance_variance_ratio(
                    base, hot, bonds,
                ),
                "angle_variance_ratio": thermometry.pair_distance_variance_ratio(
                    base, hot, angles,
                ),
            },
        )
    report = {
        "cell": str(cell),
        "checkpoint": checkpoint.name,
        "base": {
            "n_structures": int(base.shape[0]),
            "medoid": owner,
            "lddt_to_medoid": base_lddt,
            "lddt_stderr": base_lddt_stderr,
            "n_bonds": int(bonds.shape[0]),
            "n_angles": int(angles.shape[0]),
        },
        "structures": structures_from,
        "atoms": {"n_rows": n_rows, "n_atoms": int(atom_rows.numel()), "from": atoms_from},
        "lddt": {"selection": kind, "n_atoms": int(selection.numel()), "source": source},
        "aligned": not args.no_align,
        "rungs": rows,
        "skipped_for_too_few_structures": skipped,
    }
    out = cell / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "structure.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def _sampler_core(kernel: Any) -> Any:
    inner = getattr(kernel, "inner", kernel)
    core = getattr(inner, "core", None) or getattr(inner, "_core", None)
    if core is None:
        raise TypeError(f"{type(kernel).__name__} exposes no sampler core")
    return core


def sampler_atom_mask(kernel: Any, fallback: dict[str, Any]) -> torch.Tensor:
    """``(N,)`` mask of real atoms: the sampler's own, else the stored path's."""
    mask = getattr(_sampler_core(kernel), "atom_mask", None)
    if mask is None:
        return _atom_mask(fallback)
    mask = torch.as_tensor(mask).detach().to(device="cpu", dtype=torch.float64)
    return mask.reshape(-1, mask.shape[-1])[0]


def denoiser_from_kernel(kernel: Any):
    """``(x, sigma) -> D`` on the kernel's own sampler core."""
    core = _sampler_core(kernel)
    if hasattr(core, "call_denoiser"):
        return lambda x, sigma: core.call_denoiser(x, float(sigma))
    if hasattr(core, "_call_denoiser"):
        return lambda x, sigma: core._call_denoiser(
            x, float(sigma), batch_size=int(x.shape[0]),
        )
    raise TypeError(f"{type(core).__name__} has no denoiser entry point")


def model_report(cell: Path, args: argparse.Namespace) -> dict[str, Any]:
    from tps_cofolding.evaluation.tps.studies._kernel_build import (
        build_live_kernel_for_backend,
    )
    from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml

    checkpoint = find_checkpoint(cell, args.checkpoint)
    rungs = group_rungs(load_replicas(checkpoint), tilt_direction(load_compatibility(checkpoint)))
    campaign = load_campaign_yaml(args.yaml)
    system = dict(campaign.get("system") or {})
    # The divergence is a small difference of large numbers; bf16 and compiled
    # graphs are both wrong tools for it.
    system["boltz_inference_dtype"] = "float32"
    system["boltz_compile"] = False
    campaign["system"] = system
    kernel, _context = build_live_kernel_for_backend(
        campaign,
        yaml_path=Path(args.yaml),
        device=args.device,
        backend=str((campaign.get("study") or {}).get("backend", "boltz2")),
        score_tempering=True,
        multiplicity=int(args.batch),
    )
    denoise = denoiser_from_kernel(kernel)
    atom_mask = sampler_atom_mask(kernel, rungs[0].paths[0])
    generator = torch.Generator(device=args.device).manual_seed(int(args.seed))
    rows: list[dict[str, Any]] = []
    for rung in rungs:
        terminals = _terminal_rows(rung, args.max_samples).to(device=args.device)
        probes: list[dict[str, Any]] = []
        for sigma in args.sigma_probe:
            chunks = [
                thermometry.stein_ratio(
                    denoise,
                    terminals[i : i + int(args.batch)],
                    float(sigma),
                    n_probes=int(args.n_probes),
                    fd_rel=float(args.fd_rel),
                    atom_mask=atom_mask,
                    generator=generator,
                )
                for i in range(0, int(terminals.shape[0]), int(args.batch))
            ]
            weights = np.asarray([c.n_samples for c in chunks], dtype=float)
            numerator = float(np.average([c.numerator for c in chunks], weights=weights))
            divergence = float(np.average([c.divergence for c in chunks], weights=weights))
            probes.append(
                {
                    "sigma_probe": float(sigma),
                    "stein_ratio": numerator / divergence if divergence else None,
                    "numerator": numerator,
                    "divergence": divergence,
                    "purity": float(
                        np.average([c.purity for c in chunks], weights=weights),
                    ),
                    "n_samples": int(weights.sum()),
                },
            )
        rows.append(
            {
                "beta_scale": rung.beta_scale,
                "target_temperature": 1.0 / rung.beta_scale,
                "probes": probes,
            },
        )
    report = {
        "cell": str(cell),
        "checkpoint": checkpoint.name,
        "n_atoms": int(atom_mask.sum()),
        "rungs": rows,
    }
    out = cell / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("cells", nargs="+", type=Path, help="cell output directories")
        p.add_argument("--checkpoint", default=None, help="checkpoint name; default latest")

    shell = sub.add_parser("shell", help="virial and shell temperatures, no model calls")
    common(shell)
    shell.add_argument(
        "--window", nargs=2, type=float, default=(3.0, 300.0), metavar=("LO", "HI"),
        help="sigma window the per-rung summary is averaged over",
    )
    shell.add_argument(
        "--overlay-mode-variance", type=float, default=1e-4,
        help="data variance of the mode the theory overlay follows; the default "
        "is a mode that stays noise dominated through the window",
    )
    shell.add_argument("--beta-hot", type=float, default=0.7)
    shell.add_argument("--target-kl", type=float, default=1.0)

    structure = sub.add_parser("structure", help="variance along the base rung's modes")
    common(structure)
    structure.add_argument("--n-modes", type=int, default=64)
    structure.add_argument("--min-walkers", type=int, default=8)
    structure.add_argument("--no-align", action="store_true")
    structure.add_argument(
        "--latest-only", action="store_true",
        help="read the checkpoint's walkers only, not every dumped round",
    )

    model = sub.add_parser("model", help="Stein-ratio thermometer; loads the model")
    common(model)
    model.add_argument("--yaml", required=True, help="campaign YAML of the cell")
    model.add_argument("--sigma-probe", nargs="+", type=float, default=[0.3, 1.0, 3.0, 10.0])
    model.add_argument("--max-samples", type=int, default=64)
    model.add_argument("--batch", type=int, default=8)
    model.add_argument("--n-probes", type=int, default=2)
    model.add_argument("--fd-rel", type=float, default=0.05)
    model.add_argument("--seed", type=int, default=0)
    model.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    run = {"shell": shell_report, "structure": structure_report, "model": model_report}[
        args.command
    ]
    for cell in args.cells:
        report = run(Path(cell), args)
        logger.info("%s: wrote %s/%s", args.command, cell, OUT_SUBDIR)
        for row in report.get("rungs", []):
            if args.command == "shell":
                logger.info(
                    "  beta=%.4f  target T=%s  virial T=%.3f  shell T=%.3f  (theory %.3f)",
                    row["beta_scale"],
                    "n/a" if row["target_temperature"] is None
                    else f"{row['target_temperature']:.3f}",
                    row["virial_temperature"],
                    row["shell_temperature"],
                    row["theory_shell_temperature"],
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
