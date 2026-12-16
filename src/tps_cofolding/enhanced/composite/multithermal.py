"""OPES-Expanded multithermal bias over a virtual temperature ladder on path weight.

Paper: Eq. (19) [eq:main-bias-total].

Implements the log-sum-exp expanded-ensemble bias on a geometric temperature
grid between the base temperature and ``temp_max``::

    V_mt(U) = -k_B T * log( (1/M) sum_m exp(-lambda_m * U + Delta F_m / k_B T) )

with ``lambda_m = (T_0 / T_m - 1) / k_B T`` and online ``Delta F_m`` / ``c(t)`` updates
matching PLUMED ``OPESexpanded.cpp`` and ``ECVmultiThermal.cpp``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence, Union

import numpy as np
import torch

__all__ = ["TorchOPESExpanded", "estimate_num_steps"]

_LOG_OVERFLOW_GUARD = 700.0
_KB_KJ_MOLK = 0.00831446261815324  # kJ/mol/K


def _temp0_from_kbt(kbt: float) -> float:
    return float(kbt) / _KB_KJ_MOLK


def _der_ecv_from_temps(kbt: float, temp0: float, temps: Sequence[float]) -> np.ndarray:
    temps_arr = np.asarray(temps, dtype=np.float64)
    return (temp0 / temps_arr - 1.0) / float(kbt)


def _temps_from_der_ecv(kbt: float, temp0: float, der: Sequence[float]) -> np.ndarray:
    der_arr = np.asarray(der, dtype=np.float64)
    return temp0 / (der_arr * float(kbt) + 1.0)


def _get_der_ecv_steps(
    der_min: float,
    der_max: float,
    n_steps: int,
    *,
    geom_spacing: bool,
    shift: float,
) -> np.ndarray:
    """Spacing in ``derECV`` (beta) matching :func:`ExpansionCVs::getSteps`."""
    if n_steps == 1:
        return np.array([(der_min + der_max) / 2.0], dtype=np.float64)
    if geom_spacing:
        lam_min = der_min + shift
        lam_max = der_max + shift
        if lam_min <= 0.0 or lam_max <= 0.0:
            raise ValueError(
                "geom_spacing requires shifted derECV endpoints > 0 "
                f"(got der_min={der_min}, der_max={der_max}, shift={shift})",
            )
        log_min = math.log(lam_min)
        log_max = math.log(lam_max)
        return np.array(
            [
                math.exp(log_min + k * (log_max - log_min) / (n_steps - 1)) - shift
                for k in range(n_steps)
            ],
            dtype=np.float64,
        )
    return np.linspace(der_min, der_max, n_steps, dtype=np.float64)


def estimate_num_steps(
    left_side: float,
    right_side: float,
    obs: Sequence[float],
) -> int:
    """Estimate grid steps from observation energies (Neff/HWHM), PLUMED parity."""

    def _neff_hwhm(side: float, energies: Sequence[float]) -> float:
        def _func(delta: float) -> float:
            if delta < 0.0:
                safe_shift = max(energies)
            else:
                safe_shift = min(energies)
            sum_w = 0.0
            sum_w2 = 0.0
            n = len(energies)
            for u in energies:
                w = math.exp(-delta * (u - safe_shift))
                sum_w += w
                sum_w2 += w * w
            return sum_w * sum_w / sum_w2 / n - 0.5

        tolerance = 1e-4
        a = 0.0
        func_a = 0.5
        b = side
        func_b = _func(side)
        if func_b >= 0.0:
            return 0.0
        if b < 0.0:
            a, b = b, a
            func_a, func_b = func_b, func_a
        c = a
        func_c = func_a
        while abs(func_c) > tolerance:
            if func_a * func_c > 0.0:
                a = c
                func_a = func_c
            else:
                b = c
                func_b = func_c
            c = (a * func_b - b * func_a) / (func_b - func_a)
            func_c = _func(c)
        return abs(c)

    if left_side == 0.0 and right_side == 0.0:
        return 1

    left_hwhm = _neff_hwhm(left_side, obs) if left_side != 0.0 else 0.0
    right_hwhm = _neff_hwhm(right_side, obs) if right_side != 0.0 else 0.0

    if left_hwhm == 0.0:
        right_hwhm *= 2.0
    if right_hwhm == 0.0:
        left_hwhm *= 2.0

    grid_spacing = left_hwhm + right_hwhm
    steps = int(math.ceil(abs(right_side - left_side) / grid_spacing)) if grid_spacing > 0.0 else 2
    if steps < 2 or grid_spacing == 0.0:
        steps = 2
    return steps


def _resolve_temp_ladder(
    kbt: float,
    *,
    temp_max: float,
    temp_min: float | None,
    temp_set_all: Sequence[float] | None,
    temp_steps: int,
    geom_spacing: bool,
) -> tuple[np.ndarray, np.ndarray, bool, float, float]:
    """Return ``(temps, der_ecv, pending_auto, der_min, der_max)``."""
    temp0 = _temp0_from_kbt(kbt)

    if temp_set_all is not None:
        temps_list = [float(t) for t in temp_set_all]
        if len(temps_list) < 2:
            raise ValueError("temp_set_all requires at least 2 temperatures")
        for k in range(len(temps_list) - 1):
            if temps_list[k] > temps_list[k + 1]:
                raise ValueError("temp_set_all must be properly ordered")
        der = _der_ecv_from_temps(kbt, temp0, temps_list)
        return np.asarray(temps_list, dtype=np.float64), der, False, float(der[0]), float(der[-1])

    t_min = float(temp0 if temp_min is None else temp_min)
    t_max = float(temp_max)
    if t_max < temp0:
        raise ValueError(
            f"temp_max={t_max} must be >= simulation temperature T0={temp0} (kbt={kbt})",
        )
    if t_max < t_min:
        raise ValueError(f"temp_max={t_max} must be >= temp_min={t_min}")

    der_min = (temp0 / t_min - 1.0) / kbt
    der_max = (temp0 / t_max - 1.0) / kbt
    steps = int(temp_steps)
    if t_min == t_max and steps <= 0:
        steps = 1

    if steps > 0:
        der = _get_der_ecv_steps(
            der_min,
            der_max,
            steps,
            geom_spacing=geom_spacing,
            shift=1.0 / kbt,
        )
        temps = _temps_from_der_ecv(kbt, temp0, der)
        return temps, der, False, der_min, der_max

    return np.array([t_min, t_max], dtype=np.float64), np.array([der_min, der_max], dtype=np.float64), True, der_min, der_max


@dataclass
class TorchOPESExpanded:
    """PyTorch OPES-Expanded multithermal bias ``V_{mt,i}`` on scalar surrogate energy.

    Paper: Eq. (19) [eq:main-bias-total].
    """

    kbt: float
    temp_max: float
    pace: int = 100
    temp_steps: int = 0
    temp_min: float | None = None
    temp_set_all: Sequence[float] | None = None
    geom_spacing: bool = True
    observation_steps: int = 100
    device: torch.device | str = "cpu"
    dtype: torch.dtype = torch.float64
    mpi_comm: Any | None = None

    temps: torch.Tensor = field(init=False, repr=False)
    der_ecv: torch.Tensor = field(init=False, repr=False)
    delta_f: torch.Tensor = field(init=False, repr=False)
    delta_f_size: int = field(default=0, init=False)
    rct: float = field(default=0.0, init=False)
    counter: int = field(default=0, init=False)
    _mc_step: int = field(default=0, init=False)
    _obs_energies: list[float] = field(default_factory=list, init=False, repr=False)
    _obs_counter: int = field(default=0, init=False)
    _is_first_step: bool = field(default=True, init=False)
    _pending_auto: bool = field(default=False, init=False)
    _der_min: float = field(default=0.0, init=False)
    _der_max: float = field(default=0.0, init=False)
    temp_min_resolved: float = field(default=0.0, init=False)
    temp_max_resolved: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self.device = torch.device(self.device)
        self.kbt = float(self.kbt)
        self.pace = max(1, int(self.pace))
        self.observation_steps = max(1, int(self.observation_steps))
        if self.temp_set_all is not None:
            if int(self.temp_steps) > 0:
                raise ValueError("cannot set both temp_steps and temp_set_all")
            if self.temp_min is not None:
                raise ValueError("cannot set both temp_set_all and temp_min")

        temps, der, pending_auto, der_min, der_max = _resolve_temp_ladder(
            self.kbt,
            temp_max=float(self.temp_max),
            temp_min=self.temp_min,
            temp_set_all=self.temp_set_all,
            temp_steps=int(self.temp_steps),
            geom_spacing=bool(self.geom_spacing),
        )
        self.temp_min_resolved = float(temps[0])
        self.temp_max_resolved = float(temps[-1])
        self._pending_auto = pending_auto
        self._der_min = der_min
        self._der_max = der_max

        self.temps = torch.as_tensor(temps, device=self.device, dtype=self.dtype)
        self.der_ecv = torch.as_tensor(der, device=self.device, dtype=self.dtype)
        self.delta_f = torch.zeros(0, device=self.device, dtype=self.dtype)
        self.delta_f_size = 0
        self.counter = 0
        self.rct = 0.0

    @property
    def initialized(self) -> bool:
        return self.delta_f_size > 0

    @property
    def n_lambdas(self) -> int:
        return int(self.der_ecv.numel())

    @property
    def n_kernels(self) -> int:
        if not self.initialized:
            return 0
        return max(0, self.counter // self.pace)

    def _set_der_ecv_ladder(self, der: np.ndarray) -> None:
        temp0 = _temp0_from_kbt(self.kbt)
        temps = _temps_from_der_ecv(self.kbt, temp0, der)
        self.der_ecv = torch.as_tensor(der, device=self.device, dtype=self.dtype)
        self.temps = torch.as_tensor(temps, device=self.device, dtype=self.dtype)
        self.temp_min_resolved = float(temps[0])
        self.temp_max_resolved = float(temps[-1])

    def _energy_scalar(self, energy: Union[float, torch.Tensor]) -> torch.Tensor:
        if isinstance(energy, torch.Tensor):
            return energy.reshape(()).to(device=self.device, dtype=self.dtype)
        return torch.tensor(float(energy), device=self.device, dtype=self.dtype)

    def _expansion_values(self, energy: torch.Tensor) -> torch.Tensor:
        """ECV_k = der_ecv_k * U for each lambda (shape ``(N,)``)."""
        u = self._energy_scalar(energy)
        return self.der_ecv * u

    def _bias_from_energy(self, energy: torch.Tensor) -> torch.Tensor:
        ecv = self._expansion_values(energy)
        diff = -ecv + self.delta_f / self.kbt
        diff_max = diff.max()
        log_sum = diff_max + torch.logsumexp(diff - diff_max, dim=0)
        n = float(self.delta_f_size)
        return -self.kbt * (log_sum - math.log(n))

    def evaluate(self, energy: Union[float, torch.Tensor]) -> float:
        if not self.initialized:
            return 0.0
        return float(self._bias_from_energy(self._energy_scalar(energy)).item())

    def evaluate_batch(self, energies: torch.Tensor, *, chunk: int = 1 << 15) -> torch.Tensor:
        """:meth:`evaluate` at ``(P,)`` energies, shape ``(P,)`` on this device.

        Same ``-kbt (logsumexp_k(-ECV_k + delta_f_k / kbt) - log N)`` as the
        scalar path, taken ``chunk`` energies at a time so the ``(P, N)``
        intermediate stays bounded. Before the expansion is initialised the
        bias is zero, as in :meth:`evaluate`.
        """
        u = torch.as_tensor(energies).reshape(-1).to(device=self.device, dtype=self.dtype)
        if not self.initialized:
            return torch.zeros_like(u)
        out = torch.empty_like(u)
        offset = self.delta_f / self.kbt
        log_n = math.log(float(self.delta_f_size))
        for start in range(0, int(u.numel()), max(1, int(chunk))):
            block = u[start : start + chunk]
            diff = -block[:, None] * self.der_ecv[None, :] + offset[None, :]
            out[start : start + chunk] = -self.kbt * (torch.logsumexp(diff, dim=1) - log_n)
        return out

    def compute_acceptance_factor(
        self,
        energy_old: Union[float, torch.Tensor],
        energy_new: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        if not self.initialized:
            return torch.tensor(1.0, device=self.device, dtype=self.dtype)
        u_old = self._energy_scalar(energy_old)
        u_new = self._energy_scalar(energy_new)
        v_old = self._bias_from_energy(u_old)
        v_new = self._bias_from_energy(u_new)
        exponent = -(v_new - v_old) / self.kbt
        exponent = torch.clamp(exponent, -_LOG_OVERFLOW_GUARD, _LOG_OVERFLOW_GUARD)
        return torch.exp(exponent)

    def compute_acceptance_factor_batch(
        self,
        energies_old: torch.Tensor,
        energies_new: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized :meth:`compute_acceptance_factor` over ``(P,)`` energies."""
        u_old = torch.as_tensor(energies_old).reshape(-1).to(device=self.device, dtype=self.dtype)
        if not self.initialized:
            return torch.ones_like(u_old)
        u_new = torch.as_tensor(energies_new).reshape(-1).to(device=self.device, dtype=self.dtype)
        offset = self.delta_f / self.kbt
        log_n = math.log(float(self.delta_f_size))

        def _v(u: torch.Tensor) -> torch.Tensor:
            diff = -(self.der_ecv[None, :] * u[:, None]) + offset[None, :]
            diff_max = diff.max(dim=1, keepdim=True).values
            log_sum = diff_max.squeeze(1) + torch.logsumexp(diff - diff_max, dim=1)
            return -self.kbt * (log_sum - log_n)

        v_old = _v(u_old)
        v_new = _v(u_new)
        exponent = -(v_new - v_old) / self.kbt
        exponent = torch.clamp(exponent, -_LOG_OVERFLOW_GUARD, _LOG_OVERFLOW_GUARD)
        return torch.exp(exponent)

    def _aggregate_observations(self, obs: list[float]) -> tuple[list[float], int]:
        num_walkers = 1
        if self.mpi_comm is None:
            return obs, num_walkers
        try:
            size = int(self.mpi_comm.Get_size())
        except (AttributeError, TypeError):
            return obs, num_walkers
        if size <= 1:
            return obs, num_walkers
        try:
            all_obs = self.mpi_comm.allgather(obs)
        except (AttributeError, TypeError):
            return obs, num_walkers
        merged = [float(e) for walker_obs in all_obs for e in walker_obs]
        return merged, size

    def _init_from_obs(self) -> None:
        obs, num_walkers = self._aggregate_observations(self._obs_energies)
        if len(obs) < 1:
            raise RuntimeError("OPES_EXPANDED init_fromObs requires at least one observation")

        if self._pending_auto:
            n_steps = estimate_num_steps(self._der_min, self._der_max, obs)
            der = _get_der_ecv_steps(
                self._der_min,
                self._der_max,
                n_steps,
                geom_spacing=self.geom_spacing,
                shift=1.0 / self.kbt,
            )
            self._set_der_ecv_ladder(der)
            self._pending_auto = False

        self.delta_f_size = self.n_lambdas
        self.delta_f = torch.zeros(self.delta_f_size, device=self.device, dtype=self.dtype)

        u0 = float(obs[0])
        if self.device.type == "cpu":
            kbt = self.kbt
            der_list = self.der_ecv.tolist()
            df_list = [kbt * d * u0 for d in der_list]
            for t in range(1, len(obs)):
                u_t = float(obs[t])
                log_t = math.log(float(t))
                tail = math.log1p(-1.0 / (1.0 + t))
                for k, d_ecv in enumerate(der_list):
                    diff_k = -(d_ecv * u_t) + df_list[k] / kbt - log_t
                    if diff_k > 0.0:
                        sp_k = diff_k + math.log1p(math.exp(-diff_k))
                    else:
                        sp_k = math.log1p(math.exp(diff_k))
                    df_list[k] -= kbt * (sp_k + tail)
            self.delta_f = torch.tensor(df_list, device=self.device, dtype=self.dtype)
        else:
            self.delta_f += self.kbt * self.der_ecv * u0
            for t in range(1, len(obs)):
                u_t = float(obs[t])
                ecv = self.der_ecv * u_t
                diff = -ecv + self.delta_f / self.kbt - math.log(float(t))
                softplus = torch.where(
                    diff > 0.0,
                    diff + torch.log1p(torch.exp(-diff.clamp(min=0.0))),
                    torch.log1p(torch.exp(diff.clamp(max=0.0))),
                )
                self.delta_f = self.delta_f - self.kbt * (
                    softplus + math.log1p(-1.0 / (1.0 + t))
                )

        self._obs_energies.clear()
        self._obs_counter = 0
        self.counter = num_walkers

    def _update_delta_f(self, bias: float, ecv: torch.Tensor) -> None:
        self.counter += 1
        t = float(self.counter)
        log_t_minus_1 = math.log(max(t - 1.0, 1.0))
        arg = (bias - self.rct) / self.kbt - log_t_minus_1
        if arg > 0.0:
            increment = self.kbt * (arg + math.log1p(math.exp(-arg)))
        else:
            increment = self.kbt * math.log1p(math.exp(arg))

        if self.device.type == "cpu":
            kbt = self.kbt
            shift = bias - self.rct
            df_list = self.delta_f.tolist()
            ecv_list = ecv.tolist()
            for k, (ecv_k, df_k) in enumerate(zip(ecv_list, df_list)):
                diff_k = -ecv_k + (shift + df_k) / kbt - log_t_minus_1
                if diff_k > 0.0:
                    sp_k = diff_k + math.log1p(math.exp(-diff_k))
                else:
                    sp_k = math.log1p(math.exp(diff_k))
                df_list[k] += increment - kbt * sp_k
            self.delta_f = torch.tensor(df_list, device=self.device, dtype=self.dtype)
        else:
            diff = (
                -ecv
                + (bias - self.rct + self.delta_f) / self.kbt
                - log_t_minus_1
            )
            softplus = torch.where(
                diff > 0.0,
                diff + torch.log1p(torch.exp(-diff.clamp(min=0.0))),
                torch.log1p(torch.exp(diff.clamp(max=0.0))),
            )
            self.delta_f = self.delta_f + (increment - self.kbt * softplus)

        self.rct += increment + self.kbt * math.log1p(-1.0 / t)

    def update(
        self,
        energy_committed: Union[float, torch.Tensor],
        mc_step: int,
    ) -> None:
        """Advance OPES_EXPANDED on PACE; ``energy_committed`` is internal energy U."""
        self._mc_step = int(mc_step)
        if self._mc_step % self.pace != 0:
            return

        if self._is_first_step:
            self._is_first_step = False
            if self.observation_steps != 1:
                return

        if not self.initialized:
            u = self._energy_scalar(energy_committed)
            self._obs_energies.append(float(u.item()))
            self._obs_counter += 1
            if self._obs_counter >= self.observation_steps:
                self._init_from_obs()
            return

        u = self._energy_scalar(energy_committed)
        ecv = self._expansion_values(u)
        bias = float(self._bias_from_energy(u).item())
        self._update_delta_f(bias, ecv)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kbt": self.kbt,
            "temp_max": self.temp_max,
            "temp_min": self.temp_min,
            "temp_set_all": list(self.temp_set_all) if self.temp_set_all is not None else None,
            "pace": self.pace,
            "temp_steps": self.temp_steps,
            "geom_spacing": self.geom_spacing,
            "observation_steps": self.observation_steps,
            "temps": self.temps.detach().cpu().tolist(),
            "der_ecv": self.der_ecv.detach().cpu().tolist(),
            "delta_f": self.delta_f.detach().cpu().tolist(),
            "delta_f_size": self.delta_f_size,
            "rct": self.rct,
            "counter": self.counter,
            "initialized": self.initialized,
            "obs_counter": self._obs_counter,
            "mc_step": self._mc_step,
            "is_first_step": self._is_first_step,
            "obs_energies": list(self._obs_energies),
            "pending_auto": self._pending_auto,
            "der_min": self._der_min,
            "der_max": self._der_max,
            "temp_min_resolved": self.temp_min_resolved,
            "temp_max_resolved": self.temp_max_resolved,
            "checkpoint_schema_version": 1,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore OPES_EXPANDED state from :meth:`state_dict`."""
        restored = self.from_state_dict(state, device=self.device, dtype=self.dtype)
        self.temps = restored.temps
        self.der_ecv = restored.der_ecv
        self.delta_f = restored.delta_f
        self.delta_f_size = restored.delta_f_size
        self.rct = restored.rct
        self.counter = restored.counter
        self._mc_step = restored._mc_step
        self._obs_energies = list(restored._obs_energies)
        self._obs_counter = restored._obs_counter
        self._is_first_step = restored._is_first_step
        self._pending_auto = restored._pending_auto
        self._der_min = restored._der_min
        self._der_max = restored._der_max
        self.temp_min_resolved = restored.temp_min_resolved
        self.temp_max_resolved = restored.temp_max_resolved

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> "TorchOPESExpanded":
        obj = cls(
            kbt=float(state["kbt"]),
            temp_max=float(state["temp_max"]),
            pace=int(state.get("pace", 100)),
            temp_steps=int(state.get("temp_steps", 0)),
            temp_min=state.get("temp_min"),
            temp_set_all=state.get("temp_set_all"),
            geom_spacing=bool(state.get("geom_spacing", True)),
            observation_steps=int(state.get("observation_steps", 100)),
            device=device,
            dtype=dtype,
        )
        if state.get("initialized"):
            obj.temps = torch.as_tensor(state["temps"], device=obj.device, dtype=obj.dtype)
            obj.der_ecv = torch.as_tensor(state["der_ecv"], device=obj.device, dtype=obj.dtype)
            obj.delta_f = torch.as_tensor(state["delta_f"], device=obj.device, dtype=obj.dtype)
            obj.delta_f_size = int(state["delta_f_size"])
            obj.rct = float(state["rct"])
            obj.counter = int(state["counter"])
        obj._mc_step = int(state.get("mc_step", 0))
        obj._obs_counter = int(state.get("obs_counter", 0))
        obj._is_first_step = bool(state.get("is_first_step", False))
        obj._pending_auto = bool(state.get("pending_auto", False))
        obj._der_min = float(state.get("der_min", obj._der_min))
        obj._der_max = float(state.get("der_max", obj._der_max))
        obj.temp_min_resolved = float(state.get("temp_min_resolved", obj.temp_min_resolved))
        obj.temp_max_resolved = float(state.get("temp_max_resolved", obj.temp_max_resolved))
        obj._obs_energies = [float(v) for v in state.get("obs_energies", [])]
        return obj
