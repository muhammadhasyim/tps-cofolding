"""Multi-action PLUMED OneOPES session (explore + multithermal + walls)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

import torch

from tps_cofolding.physics.bias.plumed_bias import (
    build_plumed_input_line,
    build_plumed_multithermal_lines,
    build_plumed_wall_line,
)
from tps_cofolding.physics.bias.plumed_md import PlumedMDSession, default_opes_module_path
from tps_cofolding.physics.bias.walls import WallSpec

logger = logging.getLogger(__name__)

__all__ = [
    "OneOPESPlumedSpec",
    "PlumedCompositeBias",
    "build_oneopes_plumed_bias",
    "multicv_aux_count_for_replica",
]

_LOG_OVERFLOW_GUARD = 700.0


@dataclass(frozen=True)
class OneOPESPlumedSpec:
    """PLUMED action bundle for one OneOPES replica slot."""

    explore_cvs: tuple[str, ...]
    explore_params: dict[str, Any]
    explore_pace: int = 1
    explore_label: str = "opes"
    walls: tuple[WallSpec, ...] = ()
    multithermal_temp_max: float | None = None
    multithermal_pace: int = 100
    multithermal_label: str = "opesX"
    ecv_label: str = "ecv"
    energy_cv: str = "ene"
    walkers_mpi: bool = False
    kbt: float = 2.4943398
    aux_cvs: tuple[str, ...] = ()
    aux_params: dict[str, Any] = field(default_factory=dict)
    multicv_start_replica: int = 1
    multithermal_start_replica: int = 4


def multicv_aux_count_for_replica(replica_index: int, n_aux_cvs: int) -> int:
    """Progressive MultiCV depth: rep 1→1 aux, rep 2→2, rep ≥3→min(3, n_aux)."""
    rep = int(replica_index)
    if rep < 1 or n_aux_cvs <= 0:
        return 0
    return min(rep, 3, n_aux_cvs)


def _unique_cv_names(spec: OneOPESPlumedSpec) -> tuple[str, ...]:
    names: list[str] = list(spec.explore_cvs)
    for cv in spec.aux_cvs:
        if cv not in names:
            names.append(cv)
    for wall in spec.walls:
        if wall.cv not in names:
            names.append(wall.cv)
    if spec.multithermal_temp_max is not None:
        if spec.energy_cv not in names:
            names.append(spec.energy_cv)
    return tuple(dict.fromkeys(names))


def build_oneopes_plumed_bias(
    replica_index: int,
    *,
    explore_cvs: Sequence[str],
    explore_params: dict[str, Any] | None = None,
    explore_pace: int = 1,
    walls: Sequence[WallSpec] | None = None,
    multithermal_temp_max: float | None = None,
    multithermal_pace: int | None = None,
    multithermal_start_replica: int = 4,
    aux_cvs: Sequence[str] | None = None,
    aux_params: dict[str, Any] | None = None,
    mode: str = "oneopes",
    kbt: float = 2.4943398,
    device: str = "cpu",
    work_dir: str | Path | None = None,
    walkers_mpi: bool = False,
    **engine_kwargs: Any,
) -> PlumedCompositeBias:
    """Build a composite PLUMED OneOPES bias for replica ``replica_index``.

    ``mode=oneopes_multicv`` adds progressive auxiliary ``OPES_METAD_EXPLORE`` blocks
    (CV1 in rep≥1, CV2 in rep≥2, CV3 in rep≥3) with ``BARRIER=3`` and PACE ``2×``
    the leading explore PACE.  Replicas ``>= multithermal_start_replica`` require an
    explicit ``multithermal_temp_max`` (no silent default ladder).
    """
    del device
    rep = int(replica_index)
    params = dict(explore_params or {})
    aux = tuple(aux_cvs or params.pop("aux_cvs", ()) or ())
    aux_cfg = dict(aux_params or params.pop("aux_params", {}) or {})

    mt_temp = multithermal_temp_max
    if mt_temp is None and rep >= int(multithermal_start_replica):
        raise ValueError(
            f"replica {rep} requires explicit multithermal_temp_max in campaign YAML "
            f"(multithermal_start_replica={multithermal_start_replica})",
        )

    use_multicv = mode == "oneopes_multicv" and len(aux) > 0
    if mode == "oneopes_multicv" and not aux:
        logger.warning(
            "mode=oneopes_multicv with no aux_cvs; falling back to leading explore only",
        )

    spec = OneOPESPlumedSpec(
        explore_cvs=tuple(explore_cvs),
        explore_params=params,
        explore_pace=int(explore_pace),
        walls=tuple(walls or ()),
        multithermal_temp_max=mt_temp,
        multithermal_pace=int(multithermal_pace or max(1, explore_pace // 100)),
        walkers_mpi=bool(walkers_mpi),
        kbt=float(kbt),
        aux_cvs=aux if use_multicv else (),
        aux_params=aux_cfg,
        multithermal_start_replica=int(multithermal_start_replica),
    )
    return PlumedCompositeBias(
        spec,
        replica_index=rep,
        work_dir=work_dir,
        **engine_kwargs,
    )


class PlumedCompositeBias:
    """One ``PlumedMDSession`` hosting explore + optional multithermal + walls."""

    def __init__(
        self,
        spec: OneOPESPlumedSpec,
        *,
        replica_index: int = 0,
        work_dir: str | Path | None = None,
        opes_module_path: str | Path | None = None,
        kernel: str | Path | None = None,
        log_file: str | Path | None = None,
        session: PlumedMDSession | None = None,
        restart: bool = False,
        restart_state_files: dict[str, str | Path] | None = None,
        mpi_comm: Any | None = None,
        mpi_multisim_comm: Any | None = None,
    ) -> None:
        self.spec = spec
        self.replica_index = int(replica_index)
        self.kbt = float(spec.kbt)
        self.work_dir = Path(work_dir) if work_dir is not None else Path(".")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.cv_names = _unique_cv_names(spec)
        self._explore_cvs = spec.explore_cvs
        self._aux_labels: tuple[str, ...] = ()
        self._mc_step = 0
        self._action_state_files: dict[str, Path] = {}
        self._replay_log: list[dict[str, Any]] = []

        self._session = session or PlumedMDSession(
            self.cv_names,
            kbt=self.kbt,
            kernel=kernel,
            log_file=log_file,
            restart=restart,
            mpi_comm=mpi_comm,
            mpi_multisim_comm=mpi_multisim_comm,
        )

        module_path = Path(opes_module_path) if opes_module_path is not None else default_opes_module_path()
        if not module_path.exists():
            raise FileNotFoundError(
                f"OPES PLUMED plugin not found at {module_path}. "
                "Build with scripts/build_plumed_opes.sh.",
            )
        self._session.load_module(module_path)

        explore_params = dict(spec.explore_params)
        if spec.walkers_mpi:
            explore_params["walkers_mpi"] = True
        if restart and restart_state_files and spec.explore_label in restart_state_files:
            explore_params["state_rfile"] = str(restart_state_files[spec.explore_label])
        explore_dir = self.work_dir / "explore"
        explore_dir.mkdir(parents=True, exist_ok=True)
        explore_line = build_plumed_input_line(
            spec.explore_label,
            spec.explore_cvs,
            method="opes_explore",
            pace=spec.explore_pace,
            params=explore_params,
            work_dir=explore_dir,
        )
        self._session.add_action(explore_line)
        self._action_state_files[spec.explore_label] = explore_dir / "STATE"

        aux_pace = max(1, 2 * int(spec.explore_pace))
        aux_barrier = float(spec.aux_params.get("barrier", 3.0))
        n_aux = multicv_aux_count_for_replica(self.replica_index, len(spec.aux_cvs))
        aux_labels: list[str] = []
        for idx in range(n_aux):
            label = f"opesE{idx + 1}"
            aux_labels.append(label)
            aux_cv = spec.aux_cvs[idx]
            aux_sigma = spec.aux_params.get("sigma")
            if isinstance(aux_sigma, (list, tuple)) and idx < len(aux_sigma):
                sigma_val = aux_sigma[idx]
            else:
                sigma_val = spec.aux_params.get(f"sigma_{aux_cv}", 0.1)
            aux_dir = self.work_dir / f"aux_{label}"
            aux_dir.mkdir(parents=True, exist_ok=True)
            aux_line_params: dict[str, Any] = {"barrier": aux_barrier, "sigma": sigma_val}
            if restart and restart_state_files and label in restart_state_files:
                aux_line_params["state_rfile"] = str(restart_state_files[label])
            aux_line = build_plumed_input_line(
                label,
                [aux_cv],
                method="opes_explore",
                pace=aux_pace,
                params=aux_line_params,
                work_dir=aux_dir,
            )
            self._session.add_action(aux_line)
            self._action_state_files[label] = aux_dir / "STATE"
        self._aux_labels = tuple(aux_labels)

        for idx, wall in enumerate(spec.walls):
            self._session.add_action(build_plumed_wall_line(f"{spec.explore_label}_wall_{idx}", wall))

        self._multithermal_label = spec.multithermal_label
        self._has_multithermal = spec.multithermal_temp_max is not None
        if self._has_multithermal:
            mt_params: dict[str, Any] = {}
            if spec.walkers_mpi:
                mt_params["walkers_mpi"] = True
            mt_dir = self.work_dir / "multithermal"
            mt_dir.mkdir(parents=True, exist_ok=True)
            if restart and restart_state_files and spec.multithermal_label in restart_state_files:
                mt_params["state_rfile"] = str(restart_state_files[spec.multithermal_label])
            for line in build_plumed_multithermal_lines(
                spec.multithermal_label,
                ecv_label=spec.ecv_label,
                energy_cv=spec.energy_cv,
                temp_max=float(spec.multithermal_temp_max),
                pace=spec.multithermal_pace,
                params=mt_params,
                work_dir=mt_dir,
            ):
                self._session.add_action(line)
            self._action_state_files[spec.multithermal_label] = mt_dir / "STATE"

        try:
            self._n_kernels_getter = self._session.add_getter(f"{spec.explore_label}.nker")
        except (RuntimeError, OSError, ValueError):
            self._n_kernels_getter = None

    def _cv_dict(self, cv: Union[float, torch.Tensor, Sequence[float]]) -> dict[str, float]:
        if isinstance(cv, torch.Tensor):
            vals = [float(v) for v in cv.detach().reshape(-1).tolist()]
        elif isinstance(cv, (list, tuple)):
            vals = [float(v) for v in cv]
        else:
            vals = [float(cv)]
        if len(vals) != len(self._explore_cvs):
            raise ValueError(
                f"expected {len(self._explore_cvs)} explore CV values, got {len(vals)}",
            )
        out = {name: val for name, val in zip(self._explore_cvs, vals, strict=True)}
        return out

    def _stage_values(
        self,
        cv: Union[float, torch.Tensor, Sequence[float]],
        *,
        energy: float | None = None,
        aux_values: dict[str, float] | None = None,
    ) -> list[float]:
        mapping = self._cv_dict(cv)
        if aux_values:
            mapping.update(aux_values)
        if self._has_multithermal:
            if energy is None:
                raise ValueError(
                    "PlumedCompositeBias with multithermal requires physical energy=...",
                )
            mapping[self.spec.energy_cv] = float(energy)
        return [mapping[name] for name in self.cv_names]

    def evaluate(
        self,
        cv: Union[float, torch.Tensor, Sequence[float]],
        *,
        energy: float | None = None,
        aux_values: dict[str, float] | None = None,
        step: int | None = None,
    ) -> float:
        mc_step = int(step) if step is not None else self._mc_step + 1
        return float(
            self._session.evaluate(
                self._stage_values(cv, energy=energy, aux_values=aux_values),
                mc_step,
            ),
        )

    def compute_acceptance_factor(
        self,
        cv_old: Union[float, torch.Tensor],
        cv_new: Union[float, torch.Tensor],
        *,
        energy_old: float | None = None,
        energy_new: float | None = None,
        aux_old: dict[str, float] | None = None,
        aux_new: dict[str, float] | None = None,
    ) -> torch.Tensor:
        step = self._mc_step + 1
        v_old = self.evaluate(cv_old, energy=energy_old, aux_values=aux_old, step=step)
        v_new = self.evaluate(cv_new, energy=energy_new, aux_values=aux_new, step=step)
        exponent = -(v_new - v_old) / self.kbt
        exponent = max(-_LOG_OVERFLOW_GUARD, min(_LOG_OVERFLOW_GUARD, exponent))
        return torch.exp(torch.tensor(exponent, dtype=torch.float64))

    def _expanded_state_ready(self) -> bool:
        if not self._has_multithermal:
            return True
        state_path = self._action_state_files.get(self._multithermal_label)
        if state_path is None or not state_path.is_file() or state_path.stat().st_size == 0:
            return False
        text = state_path.read_text(encoding="utf-8", errors="ignore")
        return "#! FIELDS" in text

    def update(
        self,
        cv_committed: Union[float, torch.Tensor],
        mc_step: int,
        *,
        energy: float | None = None,
        aux_values: dict[str, float] | None = None,
    ) -> None:
        self._mc_step = int(mc_step)
        staged = self._stage_values(cv_committed, energy=energy, aux_values=aux_values)
        self._session.commit(staged, self._mc_step)
        if self._has_multithermal and not self._expanded_state_ready():
            self._replay_log.append(
                {
                    "mc_step": int(mc_step),
                    "values": staged,
                    "energy": energy,
                    "aux_values": aux_values,
                },
            )

    @property
    def n_kernels(self) -> int:
        if self._n_kernels_getter is not None:
            return int(self._n_kernels_getter[0])
        return self._mc_step // max(1, self.spec.explore_pace)

    @property
    def session(self) -> PlumedMDSession:
        return self._session

    @property
    def last_committed_values(self) -> list[float] | None:
        return self._session.last_committed_values

    @property
    def last_committed_step(self) -> int | None:
        return self._session.last_committed_step

    @property
    def auxiliary_labels(self) -> tuple[str, ...]:
        return self._aux_labels

    def request_state_dump(self, step: int) -> None:
        """Arm a PLUMED STATE flush on the next :meth:`update` at ``step``."""
        self._session.request_state_dump(step)

    def save_state(self, dest_dir: str | Path) -> dict[str, Path]:
        """Copy every tracked OPES action STATE file into ``dest_dir``."""
        from tps_cofolding.physics.bias.plumed_state import write_plumed_checkpoint

        dest_root = Path(dest_dir)
        dest_root.mkdir(parents=True, exist_ok=True)
        copied: dict[str, Path] = {}
        for label, live_state in self._action_state_files.items():
            out = dest_root / f"{label}.state"
            copied[label] = write_plumed_checkpoint(self._session, live_state, dest=out)
        return copied

    def finalize(self) -> None:
        self._session.finalize()

    def __enter__(self) -> "PlumedCompositeBias":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.finalize()
