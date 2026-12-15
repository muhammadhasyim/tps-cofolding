"""Simulation driver (OpenMM Simulation analogue)."""

from __future__ import annotations

import random
from typing import Any

import torch

from tps_cofolding.api.integrator import TPSIntegrator
from tps_cofolding.api.system import System
from tps_cofolding.api.units import kbt_from_temperature
from tps_cofolding.tps.shoot_index import ShootIndexConfig
from tps_cofolding.tps.shooting import PCNConfig
from tps_cofolding.tps.single_walker import run_tps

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
    ) -> None:
        self.topology = topology
        self.system = system
        self.integrator = integrator
        self.context = Context(system, integrator)
        self.reporters: list[Any] = []
        self._kbt = kbt_from_temperature(integrator.temperature)
        self._bias, self._cv_fn = system._compose(kbt=self._kbt)
        self._rng = random.Random(integrator.seed)

    def step(self, n: int) -> None:
        def _cb(mc_step: int, entry: dict[str, Any]) -> None:
            self.context._step = mc_step
            for reporter in self.reporters:
                reporter.report(self, entry)

        sigma_data = self.integrator.shoot_edm_sigma_data
        if sigma_data is None:
            sigma_data = (
                1.0
                if getattr(self.system.capability, "name", "") == "toy_double_well"
                else 16.0
            )
        pcn_cfg = PCNConfig(
            rho=float(self.integrator.pcn_rho),
            augmentation=str(self.integrator.pcn_augmentation),
            refresh_initial_at_zero=self.integrator.refresh_initial_at_zero,
        )
        shoot_cfg = ShootIndexConfig(
            mode=str(self.integrator.shoot_index_mode),
            sigma_data=float(sigma_data),
            p_zero=(
                float(self.integrator.shoot_p_zero)
                if str(self.integrator.shoot_index_mode).strip().lower() == "edm"
                else 0.0
            ),
            independent_shoot_index=bool(self.integrator.independent_shoot_index),
        )
        path, self._bias, _ = run_tps(
            self.system.kernel,
            init_path=self.context._path,
            n_rounds=int(n),
            opes_bias=self._bias,
            cv_fn=self._cv_fn,
            reshuffle_prob=self.integrator.reshuffle_prob,
            pcn_prob=self.integrator.resolved_pcn_prob,
            pcn_config=pcn_cfg,
            shoot_min_frac=self.integrator.shoot_min_frac,
            shoot_index_config=shoot_cfg,
            mc_step_start=self.context._step,
            rng=self._rng,
            step_callback=_cb,
        )
        self.context._path = path
        self.context._positions = path.terminal

