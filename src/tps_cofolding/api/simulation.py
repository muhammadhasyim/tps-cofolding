"""Simulation driver (OpenMM Simulation analogue)."""

from __future__ import annotations

import random
from typing import Any

import torch

from tps_cofolding.api.integrator import TPSIntegrator
from tps_cofolding.api.system import System
from tps_cofolding.api.units import kbt_from_temperature
from tps_cofolding.evaluation.tps.loop import run_tps

__all__ = ["Context", "Simulation", "State"]


class State:
    def __init__(
        self,
        positions: torch.Tensor | None = None,
        step: int = 0,
        cv: Any | None = None,
    ) -> None:
        self._positions = positions
        self._step = step
        self._cv = cv

    def getPositions(self) -> torch.Tensor | None:
        return self._positions

    def getStepCount(self) -> int:
        return self._step

    def getCollectiveVariables(self) -> Any | None:
        return self._cv


class Context:
    def __init__(self, system: System, integrator: TPSIntegrator) -> None:
        self.system = system
        self.integrator = integrator
        self._positions: torch.Tensor | None = None
        self._step = 0
        self._path: Any | None = None

    def setPositions(self, coords: Any) -> None:
        self._positions = torch.as_tensor(coords)

    def getState(
        self,
        getPositions: bool = False,
        getCollectiveVariables: bool = False,
    ) -> State:
        cv = None
        if getCollectiveVariables and self._positions is not None and self.system.cv_fn is not None:
            pos = self._positions
            if pos.ndim == 2:
                pos = pos.unsqueeze(0)
            cv = self.system.cv_fn(pos)
        return State(
            self._positions if getPositions else None,
            self._step,
            cv,
        )


class Simulation:
    def __init__(
        self,
        topology: Any,
        system: System,
        integrator: TPSIntegrator,
        *,
        reactivity_fn: Any | None = None,
        basin_fn: Any | None = None,
    ) -> None:
        self.topology = topology
        self.system = system
        self.integrator = integrator
        self.context = Context(system, integrator)
        self.reporters: list[Any] = []
        self._reactivity_fn = reactivity_fn
        self._basin_fn = basin_fn
        self._kbt = kbt_from_temperature(integrator.temperature)
        self._bias, self._cv_fn, self._energy_fn = system._compose(kbt=self._kbt)
        self._rng = random.Random(integrator.seed)

    def step(self, n: int) -> None:
        def _cb(mc_step: int, entry: dict[str, Any]) -> None:
            self.context._step = mc_step
            for reporter in self.reporters:
                reporter.report(self, entry)

        path, self._bias, _ = run_tps(
            self.system.kernel,
            init_path=self.context._path,
            n_rounds=int(n),
            opes_bias=self._bias,
            cv_fn=self._cv_fn,
            energy_fn=self._energy_fn,
            kbt=self._kbt if self._energy_fn is not None else None,
            reshuffle_prob=self.integrator.reshuffle_prob,
            shoot_min_frac=self.integrator.shoot_min_frac,
            reactivity_fn=self._reactivity_fn,
            basin_fn=self._basin_fn,
            mc_step_start=self.context._step,
            rng=self._rng,
            step_callback=_cb,
        )
        self.context._path = path
        self.context._positions = path.terminal

    def free_energy(
        self,
        *,
        cv_x: str,
        cv_y: str | None = None,
        **kwargs: Any,
    ) -> Any:
        from tps_cofolding.evaluation.tps.fes_runner import estimate_kernel_fes_from_bias

        if self._bias is None:
            raise RuntimeError("free_energy requires a sampling bias potential on the system")

        if cv_y is None:
            if len(self.system.cv_names) >= 2:
                cv_y = self.system.cv_names[1]
            else:
                raise ValueError("free_energy requires cv_y for 1-D CV systems")

        target = getattr(self.topology, "name", None) or "system"
        return estimate_kernel_fes_from_bias(
            self._bias,
            target,
            cv_x,
            cv_y,
            **kwargs,
        )
