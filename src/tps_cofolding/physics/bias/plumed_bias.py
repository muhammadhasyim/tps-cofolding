"""``EnhancedSamplingBias`` implementation backed by a live PLUMED kernel.

:class:`PlumedBias` is a thin torch-aware adapter over
:class:`~tps_cofolding.physics.bias.plumed_md.PlumedMDSession`: it turns a
``method`` name (``opes_metad``, ``opes_explore``, ``metad``, ``restraint``)
plus a ``params`` dict into one PLUMED input line, then implements the same
two-method protocol as :class:`~tps_cofolding.physics.bias.opes_gpu.TorchOPESBias`
so the TPS loop (:mod:`tps_cofolding.evaluation.tps.loop`) can use either
engine interchangeably. Swapping OPES for umbrella sampling, standard
metadynamics, etc. is therefore a config change (``method=...`` +
``params=...``), not new bias code.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Union

import torch

from tps_cofolding.physics.bias.plumed_md import PlumedMDSession, default_opes_module_path
from tps_cofolding.physics.bias.walls import WallSpec

__all__ = [
    "PlumedBias",
    "build_plumed_ecv_multithermal_line",
    "build_plumed_input_line",
    "build_plumed_multithermal_lines",
    "build_plumed_wall_line",
]

_LOG_OVERFLOW_GUARD = 700.0
_logger = logging.getLogger(__name__)

# Maps a config-facing method name to the PLUMED action it expands to.
_METHOD_ACTIONS: dict[str, str] = {
    "opes_metad": "OPES_METAD",
    "opes_explore": "OPES_METAD_EXPLORE",
    "opes_multithermal": "OPES_EXPANDED",
    "metad": "METAD",
    "restraint": "RESTRAINT",
}

# Methods whose action is deposition-paced (take PACE=..., support kernel
# counts); RESTRAINT is a static, stateless bias and takes neither.
_PACED_METHODS = {"opes_metad", "opes_explore", "opes_multithermal", "metad"}

# Methods that live in the (default-off, dynamically loaded) `opes` PLUMED
# module -- see scripts/build_plumed_opes.sh and default_opes_module_path().
_OPES_MODULE_METHODS = {"opes_metad", "opes_explore", "opes_multithermal"}

# Sensible OPES I/O defaults (PLUMED ``FILE`` / ``STATE_WFILE`` keywords).
_OPES_IO_DEFAULTS: dict[str, Any] = {
    "file": "KERNELS",
    "state_wfile": "STATE",
    "state_wstride": 1,
}

_OPES_EXPANDED_IO_DEFAULTS: dict[str, Any] = {
    "file": "DeltaFs.data",
    "state_wfile": "STATE",
    "state_wstride": 1,
}

# PLUMED METAD requires FILE= (HILLS trajectory).
_METAD_IO_DEFAULTS: dict[str, Any] = {
    "file": "HILLS",
}


def _fmt_plumed_value(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(_fmt_plumed_value(v) for v in value)
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _default_opes_sigma(cv_names: Sequence[str]) -> float | list[float]:
    """Conservative fixed SIGMA defaults when campaign YAML omits them."""
    names = tuple(cv_names)
    if names == ("ligand_rmsd", "ligand_contacts"):
        return [0.05, 2.0]
    if names in {("ligand_pocket_dist", "ligand_rmsd"), ("ligand_rmsd", "ligand_pocket_dist")}:
        return [0.15, 0.05]
    if set(names) == {"rg", "rmsd"}:
        return [0.05, 0.05]
    if len(names) == 1:
        return 0.1
    return [0.1 for _ in names]


def _merge_plumed_io_params(
    method: str,
    params: dict[str, Any] | None,
    work_dir: Path,
) -> dict[str, Any]:
    """Inject method-specific PLUMED FILE / STATE defaults unless overridden."""
    merged = dict(params or {})
    if method in _OPES_MODULE_METHODS:
        existing = {k.lower() for k in merged}
        io_defaults = (
            _OPES_EXPANDED_IO_DEFAULTS if method == "opes_multithermal" else _OPES_IO_DEFAULTS
        )
        for key, default in io_defaults.items():
            if key.lower() in existing:
                continue
            value: Any = default
            if key in {"file", "state_wfile"}:
                value = str(work_dir / str(default))
            merged[key] = value
    elif method == "metad":
        existing = {k.lower() for k in merged}
        for key, default in _METAD_IO_DEFAULTS.items():
            if key.lower() in existing:
                continue
            value = str(work_dir / str(default)) if key == "file" else default
            merged[key] = value
    return merged


def build_plumed_ecv_multithermal_line(
    label: str,
    energy_cv: str,
    *,
    temp_max: float,
) -> str:
    """Build one ``ECV_MULTITHERMAL`` input line for ``OPES_EXPANDED`` targets."""
    return (
        f"{label}: ECV_MULTITHERMAL "
        f"ARG={energy_cv} TEMP_MAX={_fmt_plumed_value(temp_max)}"
    )


def build_plumed_multithermal_lines(
    expanded_label: str,
    *,
    ecv_label: str = "ecv",
    energy_cv: str = "ene",
    temp_max: float,
    pace: int = 1,
    params: dict[str, Any] | None = None,
    work_dir: Path | str | None = None,
) -> list[str]:
    """Build ``ECV_MULTITHERMAL`` + ``OPES_EXPANDED`` lines for OneOPES replicas."""
    ecv_line = build_plumed_ecv_multithermal_line(
        ecv_label,
        energy_cv,
        temp_max=temp_max,
    )
    expanded_params = dict(params or {})
    expanded_params.pop("temp_max", None)
    expanded_params.pop("energy_cv", None)
    expanded_params.pop("ecv_label", None)
    expanded_line = build_plumed_input_line(
        expanded_label,
        [f"{ecv_label}.*"],
        method="opes_multithermal",
        pace=pace,
        params=expanded_params,
        work_dir=work_dir,
    )
    return [ecv_line, expanded_line]


def build_plumed_input_line(
    label: str,
    cv_names: Sequence[str],
    *,
    method: str,
    pace: int = 1,
    params: dict[str, Any] | None = None,
    work_dir: Path | str | None = None,
) -> str:
    """Build one PLUMED input line for ``method`` acting on ``cv_names``.

    ``params`` keys are upper-cased and passed through as
    ``KEY=value`` PLUMED keywords (lists become comma-joined values);
    ``bool`` values become PLUMED flags (present only if ``True``). This
    covers e.g. ``{"barrier": 50.0, "sigma": [0.1, 0.2]}`` for
    ``opes_metad``/``metad``, or ``{"at": 0.0, "kappa": 500.0}`` for
    ``restraint``.
    """
    if method not in _METHOD_ACTIONS:
        raise ValueError(
            f"Unknown PLUMED bias method {method!r}; choose from {sorted(_METHOD_ACTIONS)}",
        )
    action = _METHOD_ACTIONS[method]
    tokens = [f"{label}: {action}", f"ARG={','.join(cv_names)}"]
    if method in _PACED_METHODS:
        tokens.append(f"PACE={int(pace)}")

    resolved_params = dict(params or {})
    if method == "opes_multithermal":
        for reserved in ("temp_max", "energy_cv", "ecv_label"):
            resolved_params.pop(reserved, None)

    resolved_params = _merge_plumed_io_params(
        method,
        resolved_params,
        Path(work_dir) if work_dir is not None else Path("."),
    )
    walkers_mpi = bool(resolved_params.pop("walkers_mpi", False))
    flags: list[str] = []
    for key, value in resolved_params.items():
        keyword = key.upper()
        if isinstance(value, bool):
            if value:
                flags.append(keyword)
            continue
        tokens.append(f"{keyword}={_fmt_plumed_value(value)}")
    if walkers_mpi:
        flags.append("WALKERS_MPI")
    tokens.extend(flags)
    return " ".join(tokens)


def build_plumed_wall_line(label: str, wall: WallSpec) -> str:
    """Build one PLUMED ``UPPER_WALLS`` / ``LOWER_WALLS`` input line."""
    action = "UPPER_WALLS" if wall.kind == "upper" else "LOWER_WALLS"
    # PLUMED walls use k*(x-at)^2; our convention is 0.5*kappa*(x-at)^2.
    kappa = 0.5 * float(wall.kappa)
    return (
        f"{label}: {action} "
        f"ARG={wall.cv} AT={_fmt_plumed_value(wall.at)} KAPPA={_fmt_plumed_value(kappa)}"
    )


def _to_cv_list(cv: Union[float, torch.Tensor, Sequence[float]]) -> list[float]:
    """Flatten any supported CV representation to a plain float list.

    This is the one GPU->CPU sync point in the PLUMED bias path (a no-op if
    ``cv`` is already off-device); PLUMED itself is CPU-only from here on.
    """
    if isinstance(cv, torch.Tensor):
        return [float(v) for v in cv.detach().reshape(-1).tolist()]
    if isinstance(cv, (list, tuple)):
        return [float(v) for v in cv]
    return [float(cv)]


def _all_finite(values: Sequence[float]) -> bool:
    return all(v == v and v not in (float("inf"), float("-inf")) for v in values)  # noqa: PLR0124 (nan check)


class PlumedBias:
    """Enhanced-sampling bias driven by a live in-process PLUMED kernel.

    Implements the same two methods as
    :class:`~tps_cofolding.physics.bias.opes_gpu.TorchOPESBias` /
    :class:`~tps_cofolding.physics.bias.umbrella.HarmonicUmbrellaBias`
    (see :class:`~tps_cofolding.physics.bias.EnhancedSamplingBias`), so it
    is a drop-in engine choice for :func:`tps_cofolding.evaluation.tps.loop.run_tps`.

    A single :class:`PlumedMDSession` is used for both evaluation and
    deposition (see the module docstring of
    :mod:`tps_cofolding.physics.bias.plumed_md` for why one instance
    suffices): :meth:`compute_acceptance_factor` calls
    ``session.evaluate`` (side-effect-free) on the candidate CVs, and
    :meth:`update` calls ``session.commit`` on the tick's committed CV,
    which is exactly one kMC/proposal-move tick (see
    ``tps_cofolding.evaluation.tps.loop``).
    """

    def __init__(
        self,
        cv_names: Sequence[str],
        *,
        kbt: float,
        method: str = "opes_metad",
        params: dict[str, Any] | None = None,
        pace: int = 1,
        walls: Sequence[WallSpec] | None = None,
        timestep: float = 1.0,
        label: str = "bias",
        opes_module_path: str | Path | None = None,
        kernel: str | Path | None = None,
        log_file: str | Path | None = None,
        work_dir: str | Path | None = None,
        session: PlumedMDSession | None = None,
        restart: bool = False,
        state_rfile: str | Path | None = None,
        mpi_comm: Any | None = None,
        mpi_multisim_comm: Any | None = None,
    ) -> None:
        if method not in _METHOD_ACTIONS:
            raise ValueError(
                f"Unknown PLUMED bias method {method!r}; choose from {sorted(_METHOD_ACTIONS)}",
            )
        self.cv_names: tuple[str, ...] = tuple(cv_names)
        self.kbt = float(kbt)
        self.method = method
        self.work_dir = Path(work_dir) if work_dir is not None else Path(".")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        raw_params = dict(params or {})
        if restart and state_rfile is not None:
            raw_params["state_rfile"] = str(state_rfile)
        if method in _OPES_MODULE_METHODS:
            keys_lower = {k.lower() for k in raw_params}
            if "sigma" not in keys_lower and "fixed_sigma" not in keys_lower:
                raw_params["sigma"] = _default_opes_sigma(self.cv_names)
        self.params: dict[str, Any] = _merge_plumed_io_params(
            method,
            raw_params,
            self.work_dir,
        )
        self.pace = int(pace)
        self.label = label
        self.walls: tuple[WallSpec, ...] = tuple(walls or ())
        self._kernels_file = Path(
            self.params.get("file", str(self.work_dir / "KERNELS")),
        )
        self._state_wfile = Path(
            self.params.get("state_wfile", str(self.work_dir / "STATE")),
        )

        self._session = session or PlumedMDSession(
            self.cv_names,
            kbt=self.kbt,
            timestep=timestep,
            kernel=kernel,
            log_file=log_file,
            restart=restart,
            mpi_comm=mpi_comm,
            mpi_multisim_comm=mpi_multisim_comm,
        )

        if method in _OPES_MODULE_METHODS:
            module_path = Path(opes_module_path) if opes_module_path is not None else default_opes_module_path()
            if not module_path.exists():
                raise FileNotFoundError(
                    f"OPES PLUMED plugin not found at {module_path}. Build it once with "
                    "scripts/build_plumed_opes.sh (see PlumedMDSession/default_opes_module_path).",
                )
            self._session.load_module(module_path)

        if method == "opes_multithermal":
            temp_max = self.params.get("temp_max")
            if temp_max is None:
                raise ValueError(
                    "opes_multithermal requires params['temp_max'] (ECV_MULTITHERMAL TEMP_MAX)",
                )
            ecv_label = str(self.params.get("ecv_label", "ecv"))
            energy_cv = str(self.params.get("energy_cv", "ene"))
            for line in build_plumed_multithermal_lines(
                self.label,
                ecv_label=ecv_label,
                energy_cv=energy_cv,
                temp_max=float(temp_max),
                pace=self.pace,
                params=self.params,
                work_dir=self.work_dir,
            ):
                self._session.add_action(line)
        else:
            line = build_plumed_input_line(
                self.label,
                self.cv_names,
                method=method,
                pace=self.pace,
                params=self.params,
                work_dir=self.work_dir,
            )
            self._session.add_action(line)

        for idx, wall in enumerate(self.walls):
            wall_line = build_plumed_wall_line(f"{self.label}_wall_{idx}", wall)
            self._session.add_action(wall_line)

        self._n_kernels_getter = None
        if method in _OPES_MODULE_METHODS:
            try:
                self._n_kernels_getter = self._session.add_getter(f"{self.label}.nker")
            except (RuntimeError, OSError, ValueError) as exc:
                _logger.warning(
                    "Could not register PLUMED getter %s.nker (%s); "
                    "n_kernels will use pace-based fallback",
                    self.label,
                    exc,
                )
                self._n_kernels_getter = None

        self._mc_step = 0

    # ------------------------------------------------------------------
    # EnhancedSamplingBias protocol
    # ------------------------------------------------------------------

    def evaluate(
        self,
        cv: Union[float, torch.Tensor, Sequence[float]],
        *,
        step: int | None = None,
    ) -> float:
        """Side-effect-free bias potential ``V(cv)`` in energy units (kJ/mol).

        Uses ``PlumedMDSession.evaluate`` (``performCalcNoUpdate``); does not
        deposit kernels or advance adaptive-sigma statistics.
        """
        vals = _to_cv_list(cv)
        if not _all_finite(vals):
            return 0.0
        mc_step = int(step) if step is not None else self._mc_step + 1
        return float(self._session.evaluate(vals, mc_step))

    def compute_acceptance_factor(
        self,
        cv_old: Union[float, torch.Tensor],
        cv_new: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        """Return ``exp(-(V_new - V_old) / kbt)`` on the frozen bias surface.

        Side-effect-free: uses ``PlumedMDSession.evaluate`` (PLUMED's
        ``performCalcNoUpdate``), so calling this does not deposit kernels
        or advance adaptive-sigma statistics -- only :meth:`update` does.
        """
        old_vals = _to_cv_list(cv_old)
        new_vals = _to_cv_list(cv_new)
        if not (_all_finite(old_vals) and _all_finite(new_vals)):
            return torch.ones(())
        step = self._mc_step + 1
        v_old = self.evaluate(cv_old, step=step)
        v_new = self.evaluate(cv_new, step=step)
        exponent = -(v_new - v_old) / self.kbt
        exponent = max(-_LOG_OVERFLOW_GUARD, min(_LOG_OVERFLOW_GUARD, exponent))
        return torch.exp(torch.tensor(exponent, dtype=torch.float64))

    def update(self, cv_committed: Union[float, torch.Tensor], mc_step: int) -> None:
        """Advance PLUMED by one kMC tick and deposit (subject to PACE).

        Called once per proposal move (accepted or rejected) with the
        chain's committed CV -- see
        :class:`~tps_cofolding.physics.bias.EnhancedSamplingBias`.
        """
        self._mc_step = int(mc_step)
        self._session.commit(_to_cv_list(cv_committed), self._mc_step)

    # ------------------------------------------------------------------
    # Introspection (parity with TorchOPESBias logging in loop.py)
    # ------------------------------------------------------------------

    @property
    def n_kernels(self) -> int:
        """Best-effort kernel count for logging/parity with ``TorchOPESBias``.

        For OPES methods this reads PLUMED's own ``<label>.nker`` component
        (authoritative); for other paced methods (``metad``) it falls back
        to the number of PACE-gated ticks so far; stateless methods
        (``restraint``) report 0.
        """
        if self._n_kernels_getter is not None:
            return int(self._n_kernels_getter[0])
        if self.method in _PACED_METHODS:
            return self._mc_step // self.pace
        return 0

    @property
    def session(self) -> PlumedMDSession:
        return self._session

    @property
    def hills_file(self) -> Path:
        """Path configured for PLUMED ``FILE=HILLS`` (``metad`` only)."""
        if self.method != "metad":
            raise ValueError(f"hills_file requires method='metad'; got {self.method!r}")
        return self._kernels_file

    @property
    def kernels_file(self) -> Path:
        """Path configured for PLUMED ``FILE=KERNELS`` (OPES methods only)."""
        return self._kernels_file

    @property
    def state_wfile(self) -> Path:
        """Path configured for PLUMED ``STATE_WFILE`` (OPES methods only)."""
        return self._state_wfile

    def request_state_dump(self, step: int) -> None:
        """Arm a PLUMED STATE flush on the next :meth:`update` at ``step``."""
        self._session.request_state_dump(step)

    @property
    def last_committed_values(self) -> list[float] | None:
        return self._session.last_committed_values

    @property
    def last_committed_step(self) -> int | None:
        return self._session.last_committed_step

    def save_state(self, path: str | Path) -> Path:
        """Copy the live PLUMED OPES STATE checkpoint to ``path``."""
        if self.method not in _OPES_MODULE_METHODS:
            raise ValueError(
                f"save_state requires an OPES method; {self.method!r} has no kernel STATE",
            )
        from tps_cofolding.physics.bias.plumed_state import write_plumed_checkpoint

        dest = Path(path)
        return write_plumed_checkpoint(
            self._session,
            self._state_wfile,
            dest=dest,
        )

    def export_kernels(self, path: str | Path) -> Path:
        """Copy the live PLUMED OPES KERNELS log to ``path``."""
        if self.method not in _OPES_MODULE_METHODS:
            raise ValueError(
                f"export_kernels requires an OPES method; {self.method!r} has no KERNELS file",
            )
        src = self._kernels_file
        if not src.is_file() or src.stat().st_size == 0:
            self._session.trigger_checkpoint()
        if not src.is_file() or src.stat().st_size == 0:
            raise FileNotFoundError(
                f"No KERNELS file at {src}; deposit at least one kernel before export",
            )
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return dest

    def finalize(self) -> None:
        self._session.finalize()

    def __enter__(self) -> "PlumedBias":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.finalize()
