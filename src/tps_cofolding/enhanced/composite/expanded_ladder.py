"""OPES Expanded on the score-tempering ladder.

Ports the OPES-Expanded construction (Invernizzi, Piaggi & Parrinello,
*J. Chem. Theory Comput.* 2020, `arXiv:2007.03055`) to a *path*-space
expansion whose ``lambda`` index is the existing score/noise-tempering replica
``r`` (``(gamma_r, c_r)``), rather than a physical temperature or umbrella
window.

The expansion CV for replica ``r`` is the negated path Radon--Nikodym log-weight
computed against the reference replica ``r=0`` (``gamma=1, c=1``)::

    Delta_u_r(X) = -log W_r(X)

using the rescorable ``(E, L, Q, D)`` path-sum statistics from
:mod:`tps_cofolding.enhanced.tempering.path_weight` (see
:func:`~tps_cofolding.enhanced.tempering.path_weight.joint_tempering_log_weight_from_sums`).
Because ``W_r`` is an exact, honestly-normalized Girsanov density ratio
between two Gaussian *proposal* kernels, ``E_{P0}[e^{-Delta_u_r}] = 1``
identically for that choice -- there is no normalising constant to learn. Flipping
the sign (this module's convention) makes ``E_{P0}[e^{-Delta_u_r}] =
E_{P0}[W_r(X)] = E_{Pr}[W_r(X)^2]``, the (generally >1, generally unknown)
second moment of the likelihood ratio -- a genuine, learnable
``DeltaF_r`` exactly analogous to the log-normaliser difference that OPES-Expanded
estimates for multicanonical/multiumbrella targets. See
``docs/score_tempering_reweighting.md`` for the full derivation.

The resulting shared bias is a **single analytic function of a path's
statistics**::

    v(S) = -kBT * log( (1/R) * sum_r exp( -Delta_u_r(S) + DeltaF_r/kBT ) )
         = -kBT * log( (1/R) * sum_r exp( log W_r(S) + DeltaF_r/kBT ) )

deposited into and evaluated from by *every* replica and every walker in a
``bias_sharing: global`` ladder, replacing the CV-kernel Explore bank with an
expanded-ensemble bias built directly from the already-validated score-ladder
path weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from tps_cofolding.enhanced.tempering.path_weight import PathStatSums, joint_tempering_log_weight_from_sum_tensors

__all__ = ["TorchOPESExpandedScorePT"]

_LOG_OVERFLOW_GUARD = 700.0
_REFERENCE_TOL = 1e-12


def _sums_to_tensor(sums: PathStatSums, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Pack ``(E, L, Q, D)`` into a ``(4,)`` tensor for batched ops."""
    return torch.tensor(
        [sums.eps_quadratic, sums.linear, sums.quadratic, sums.noise_dof],
        device=device,
        dtype=dtype,
    )


@dataclass
class TorchOPESExpandedScorePT:
    """Torch OPES_EXPANDED bias on the score/noise-tempering ladder.

    Parameters
    ----------
    kbt :
        Thermal energy of the reference (r=0) replica.
    score_scales, noise_scales :
        Per-replica ``(gamma_r, c_r)`` ladder, same order as
        ``replicas.configs`` in campaign YAML. Replica 0 must be the reference
        ``(gamma=1, c=1)`` -- see :func:`__post_init__`.
    pace :
        Deposit/update every ``pace`` proposal-move ticks (kMC semantics,
        matching :class:`~tps_cofolding.enhanced.opes.bias.TorchOPESBias`).
    observation_steps :
        Number of path observations collected before ``DeltaF`` is
        initialized from the observation window (mirrors
        :class:`~tps_cofolding.enhanced.composite.multithermal.TorchOPESExpanded`).
    """

    kbt: float
    score_scales: Sequence[float]
    noise_scales: Sequence[float]
    pace: int = 1
    observation_steps: int = 100
    device: torch.device | str = "cpu"
    dtype: torch.dtype = torch.float64

    score_scale_t: torch.Tensor = field(init=False, repr=False)
    noise_scale_t: torch.Tensor = field(init=False, repr=False)
    delta_f: torch.Tensor = field(init=False, repr=False)
    delta_f_size: int = field(default=0, init=False)
    rct: float = field(default=0.0, init=False)
    counter: int = field(default=0, init=False)
    _mc_step: int = field(default=0, init=False)
    _obs_sums: list[PathStatSums] = field(default_factory=list, init=False, repr=False)
    _obs_counter: int = field(default=0, init=False)
    _is_first_step: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        self.device = torch.device(self.device)
        self.kbt = float(self.kbt)
        self.pace = max(1, int(self.pace))
        self.observation_steps = max(1, int(self.observation_steps))

        scales = [float(g) for g in self.score_scales]
        cs = [float(c) for c in self.noise_scales]
        if len(scales) != len(cs):
            raise ValueError(
                "score_scales and noise_scales must have the same length; "
                f"got {len(scales)} and {len(cs)}",
            )
        if len(scales) < 2:
            raise ValueError(f"expanded ladder needs at least 2 replicas; got {len(scales)}")
        if abs(scales[0] - 1.0) > _REFERENCE_TOL or abs(cs[0] - 1.0) > _REFERENCE_TOL:
            raise ValueError(
                "replica 0 must be the reference replica (score_scale=1, noise_scale=1); "
                f"got (gamma={scales[0]}, c={cs[0]})",
            )
        self.score_scale_t = torch.as_tensor(scales, device=self.device, dtype=self.dtype)
        self.noise_scale_t = torch.as_tensor(cs, device=self.device, dtype=self.dtype)
        self.delta_f = torch.zeros(0, device=self.device, dtype=self.dtype)
        self.delta_f_size = 0
        self.counter = 0
        self.rct = 0.0

    @property
    def initialized(self) -> bool:
        return self.delta_f_size > 0

    @property
    def n_lambdas(self) -> int:
        return int(self.score_scale_t.numel())

    @property
    def n_kernels(self) -> int:
        if not self.initialized:
            return 0
        return max(0, self.counter // self.pace)

    def _ecv_batch(self, sums_batch: Sequence[PathStatSums]) -> torch.Tensor:
        """``Delta_u_r(S_k) = -log W_r(S_k)`` for every ``(k, r)`` pair, shape ``(N, R)``."""
        packed = torch.stack(
            [_sums_to_tensor(s, device=self.device, dtype=self.dtype) for s in sums_batch],
            dim=0,
        )  # (N, 4)
        eps_quadratic = packed[:, 0:1]
        linear = packed[:, 1:2]
        quadratic = packed[:, 2:3]
        noise_dof = packed[:, 3:4]
        log_w = joint_tempering_log_weight_from_sum_tensors(
            eps_quadratic,
            linear,
            quadratic,
            noise_dof,
            score_scale=self.score_scale_t.unsqueeze(0),
            noise_scale=self.noise_scale_t.unsqueeze(0),
        )  # (N, R), broadcast over replicas
        return -log_w

    def _ecv_row(self, sums: PathStatSums) -> torch.Tensor:
        """``Delta_u_r(S)`` for a single observation, shape ``(R,)``."""
        return self._ecv_batch([sums])[0]

    def _bias_from_ecv_batch(self, ecv_batch: torch.Tensor) -> torch.Tensor:
        """``v(S_k)`` from ``Delta_u_r(S_k)`` for a batch, shape ``(N, R) -> (N,)``."""
        diff = -ecv_batch + self.delta_f.unsqueeze(0) / self.kbt
        diff_max = diff.max(dim=-1, keepdim=True).values
        log_sum = diff_max.squeeze(-1) + torch.logsumexp(diff - diff_max, dim=-1)
        n = float(self.delta_f_size)
        return -self.kbt * (log_sum - math.log(n))

    def _bias_from_ecv_row(self, ecv: torch.Tensor) -> torch.Tensor:
        return self._bias_from_ecv_batch(ecv.unsqueeze(0))[0]

    def evaluate_from_sums(self, sums: PathStatSums) -> float:
        if not self.initialized:
            return 0.0
        return float(self._bias_from_ecv_row(self._ecv_row(sums)).item())

    def evaluate_from_sums_batch(self, sums_batch: Sequence[PathStatSums]) -> torch.Tensor:
        """``v(S_k)`` for a batch of observations, shape ``(N,)``.

        Vectorized analogue of :meth:`evaluate_from_sums`, used by the
        cross-replica batched shoot path
        (:func:`~tps_cofolding.tps.local_moves._shoot_replicas_cross_batched`)
        so every replica's bias evaluation happens in one call instead of a
        per-replica Python loop.
        """
        n = len(sums_batch)
        if not self.initialized:
            return torch.zeros(n, device=self.device, dtype=self.dtype)
        return self._bias_from_ecv_batch(self._ecv_batch(sums_batch))

    def compute_acceptance_factor_from_path_sums(
        self,
        sums_old: PathStatSums,
        sums_new: PathStatSums,
    ) -> torch.Tensor:
        return self.compute_acceptance_factor_from_path_sums_batch(
            [sums_old],
            [sums_new],
        )[0]

    def compute_acceptance_factor_from_path_sums_batch(
        self,
        sums_old_batch: Sequence[PathStatSums],
        sums_new_batch: Sequence[PathStatSums],
    ) -> torch.Tensor:
        """Per-observation Metropolis factors ``(N,)`` from a batch of path stats.

        Vectorized analogue of :meth:`compute_acceptance_factor_from_path_sums`
        for the cross-replica batched shoot path, where every replica and walker
        shares this one bias and one ``generate_suffix`` call produces ``N``
        simultaneous candidates.
        """
        n = len(sums_old_batch)
        if len(sums_new_batch) != n:
            raise ValueError(
                f"sums_old_batch length {n} != sums_new_batch length {len(sums_new_batch)}",
            )
        if not self.initialized:
            return torch.ones(n, device=self.device, dtype=self.dtype)
        v_old = self.evaluate_from_sums_batch(sums_old_batch)
        v_new = self.evaluate_from_sums_batch(sums_new_batch)
        exponent = -(v_new - v_old) / self.kbt
        exponent = torch.clamp(exponent, -_LOG_OVERFLOW_GUARD, _LOG_OVERFLOW_GUARD)
        return torch.exp(exponent)

    def _init_from_obs(self, *, num_walkers: int = 1) -> None:
        obs = self._obs_sums
        if len(obs) < 1:
            raise RuntimeError("OPES_EXPANDED init_fromObs requires at least one observation")

        self.delta_f_size = self.n_lambdas
        ecv_all = self._ecv_batch(obs)  # (N, R)
        self.delta_f = self.kbt * ecv_all[0].clone()

        for t in range(1, len(obs)):
            ecv_t = ecv_all[t]
            diff = -ecv_t + self.delta_f / self.kbt - math.log(float(t))
            self.delta_f = self.delta_f - self.kbt * (
                torch.nn.functional.softplus(diff) + math.log1p(-1.0 / (1.0 + t))
            )

        self._obs_sums.clear()
        self._obs_counter = 0
        self.counter = max(1, int(num_walkers))

    def _update_delta_f(self, bias: float, ecv: torch.Tensor) -> None:
        self.counter += 1
        t = float(self.counter)
        log_t_minus_1 = math.log(max(t - 1.0, 1.0))
        arg = (bias - self.rct) / self.kbt - log_t_minus_1
        increment = self.kbt * float(
            torch.nn.functional.softplus(torch.tensor(arg, dtype=self.dtype)).item()
        )

        diff = -ecv + (bias - self.rct + self.delta_f) / self.kbt - log_t_minus_1
        self.delta_f = self.delta_f + increment - self.kbt * torch.nn.functional.softplus(diff)

        self.rct += increment + self.kbt * math.log1p(-1.0 / t)

    def update_from_path_sums(self, sums: PathStatSums, mc_step: int) -> None:
        """Single-observation update; thin wrapper over :meth:`update_batch_from_path_sums`."""
        self.update_batch_from_path_sums([sums], mc_step)

    def update_batch_from_path_sums(
        self,
        sums_batch: Sequence[PathStatSums],
        mc_step: int,
    ) -> None:
        """Advance OPES_EXPANDED on PACE with ``len(sums_batch)`` simultaneous observations.

        Mirrors :meth:`~tps_cofolding.enhanced.composite.multithermal.TorchOPESExpanded.update`,
        generalized to a batch of committed paths depositing at the same MC
        tick (one shared-bias bucket across all replicas and walkers).
        """
        self._mc_step = int(mc_step)
        if self._mc_step % self.pace != 0:
            return
        if not sums_batch:
            return

        if self._is_first_step:
            self._is_first_step = False
            if self.observation_steps != 1:
                return

        if not self.initialized:
            self._obs_sums.extend(sums_batch)
            self._obs_counter += len(sums_batch)
            if self._obs_counter >= self.observation_steps:
                self._init_from_obs(num_walkers=len(sums_batch))
            return

        for sums in sums_batch:
            ecv = self._ecv_row(sums)
            bias = float(self._bias_from_ecv_row(ecv).item())
            self._update_delta_f(bias, ecv)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kbt": self.kbt,
            "score_scales": [float(g) for g in self.score_scales],
            "noise_scales": [float(c) for c in self.noise_scales],
            "pace": self.pace,
            "observation_steps": self.observation_steps,
            "delta_f": self.delta_f.detach().cpu().tolist(),
            "delta_f_size": self.delta_f_size,
            "rct": self.rct,
            "counter": self.counter,
            "initialized": self.initialized,
            "obs_counter": self._obs_counter,
            "mc_step": self._mc_step,
            "is_first_step": self._is_first_step,
            "obs_sums": [
                [s.eps_quadratic, s.linear, s.quadratic, s.noise_dof] for s in self._obs_sums
            ],
            "checkpoint_schema_version": 1,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore OPES_EXPANDED score-PT state from :meth:`state_dict`."""
        restored = self.from_state_dict(state, device=self.device, dtype=self.dtype)
        self.delta_f = restored.delta_f
        self.delta_f_size = restored.delta_f_size
        self.rct = restored.rct
        self.counter = restored.counter
        self._mc_step = restored._mc_step
        self._obs_sums = list(restored._obs_sums)
        self._obs_counter = restored._obs_counter
        self._is_first_step = restored._is_first_step

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> "TorchOPESExpandedScorePT":
        obj = cls(
            kbt=float(state["kbt"]),
            score_scales=list(state["score_scales"]),
            noise_scales=list(state["noise_scales"]),
            pace=int(state.get("pace", 1)),
            observation_steps=int(state.get("observation_steps", 100)),
            device=device,
            dtype=dtype,
        )
        if state.get("initialized"):
            obj.delta_f = torch.as_tensor(state["delta_f"], device=obj.device, dtype=obj.dtype)
            obj.delta_f_size = int(state["delta_f_size"])
            obj.rct = float(state["rct"])
            obj.counter = int(state["counter"])
        obj._mc_step = int(state.get("mc_step", 0))
        obj._obs_counter = int(state.get("obs_counter", 0))
        obj._is_first_step = bool(state.get("is_first_step", False))
        obj._obs_sums = [
            PathStatSums(eps_quadratic=e, linear=l, quadratic=q, noise_dof=d)
            for e, l, q, d in state.get("obs_sums", [])
        ]
        return obj
