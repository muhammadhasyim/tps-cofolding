"""EnhancedSamplingBias built from a raw multiline PLUMED script (OpenMM-style)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Union

import torch

from tps_cofolding.physics.bias.plumed_bias import _LOG_OVERFLOW_GUARD, _all_finite, _to_cv_list
from tps_cofolding.physics.bias.plumed_md import PlumedMDSession, default_opes_module_path

__all__ = ["PlumedScriptBias"]


class PlumedScriptBias:
    """Enhanced-sampling bias driven by a user-supplied PLUMED input script."""

    def __init__(
        self,
        cv_names: Sequence[str],
        *,
        script: str,
        kbt: float,
        timestep: float = 1.0,
        work_dir: str | Path | None = None,
        opes_module_path: str | Path | None = None,
        kernel: str | Path | None = None,
        log_file: str | Path | None = None,
        mpi_comm: Any | None = None,
    ) -> None:
        self.cv_names = tuple(cv_names)
        self.kbt = float(kbt)
        self.work_dir = Path(work_dir) if work_dir is not None else Path(".")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._session = PlumedMDSession(
            self.cv_names,
            kbt=self.kbt,
            timestep=timestep,
            kernel=kernel,
            log_file=log_file,
            mpi_comm=mpi_comm,
        )
        lines = [
            ln.strip()
            for ln in script.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if any("OPES" in ln.upper() for ln in lines):
            module = (
                Path(opes_module_path)
                if opes_module_path is not None
                else default_opes_module_path()
            )
            if not module.exists():
                raise FileNotFoundError(
                    f"OPES PLUMED plugin not found at {module}; "
                    "build with scripts/build_plumed_opes.sh",
                )
            self._session.load_module(module)
        for line in lines:
            self._session.add_action(line)
        self._mc_step = 0

    def evaluate(
        self,
        cv: Union[float, torch.Tensor, Sequence[float]],
        *,
        step: int | None = None,
    ) -> float:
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
        self._mc_step = int(mc_step)
        self._session.commit(_to_cv_list(cv_committed), self._mc_step)

    @property
    def n_kernels(self) -> int:
        return 0

    def finalize(self) -> None:
        self._session.finalize()

    def __enter__(self) -> PlumedScriptBias:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.finalize()
