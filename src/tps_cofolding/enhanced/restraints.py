"""Walls and harmonic restraints; a bias with walls.

Wall potentials on a scalar collective variable:

    upper: V(x) = 0.5 * kappa * max(0, x - at)^2
    lower: V(x) = 0.5 * kappa * max(0, at - x)^2

Metropolis acceptance uses the same exp(-Delta V / kBT) form as
:class:`~tps_cofolding.enhanced.restraints.HarmonicUmbrellaBias`.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias
import json
from dataclasses import field
from pathlib import Path
from typing import Union
import numpy as np

__all__ = [
    "CompositeBias",
    "OneSidedWallBias",
    "WallSpec",
    "lower_wall_energy",
    "upper_wall_energy",
    "wall_specs_from_dicts",
]

_LOG_OVERFLOW_GUARD = 700.0


def upper_wall_energy(cv: float, *, at: float, kappa: float) -> float:
    """Return 0.5 * kappa * max(0, cv - at)^2."""
    delta = max(0.0, float(cv) - float(at))
    return 0.5 * float(kappa) * delta * delta


def lower_wall_energy(cv: float, *, at: float, kappa: float) -> float:
    """Return 0.5 * kappa * max(0, at - cv)^2."""
    delta = max(0.0, float(at) - float(cv))
    return 0.5 * float(kappa) * delta * delta


@dataclass(frozen=True)
class WallSpec:
    """One wall on a named scalar CV."""

    cv: str
    at: float
    kappa: float
    kind: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WallSpec":
        kind = str(data["kind"]).strip().lower()
        if kind not in {"upper", "lower"}:
            raise ValueError(f"wall kind must be 'upper' or 'lower', got {kind!r}")
        return cls(
            cv=str(data["cv"]),
            at=float(data["at"]),
            kappa=float(data["kappa"]),
            kind=kind,
        )


def wall_specs_from_dicts(items: Sequence[dict[str, Any]] | None) -> tuple[WallSpec, ...]:
    if not items:
        return ()
    return tuple(WallSpec.from_dict(item) for item in items)


def _scalar_cv_at(cv: CVValue, index: int) -> float:
    if isinstance(cv, torch.Tensor):
        flat = cv.detach().reshape(-1)
        if flat.numel() <= index:
            raise ValueError(f"CV tensor has {flat.numel()} values, need index {index}")
        return float(flat[index].item())
    if isinstance(cv, (list, tuple)):
        return float(cv[index])
    if index != 0:
        raise ValueError(f"scalar CV value cannot satisfy wall index {index}")
    return float(cv)


@dataclass
class OneSidedWallBias:
    """Fixed one-sided wall on one scalar CV dimension."""

    cv_index: int
    at: float
    kappa: float
    kind: str
    kbt: float

    def wall_energy(self, cv: float) -> float:
        if self.kind == "upper":
            return upper_wall_energy(cv, at=self.at, kappa=self.kappa)
        if self.kind == "lower":
            return lower_wall_energy(cv, at=self.at, kappa=self.kappa)
        raise ValueError(f"unknown wall kind {self.kind!r}")

    def compute_acceptance_factor(
        self,
        cv_old: CVValue,
        cv_new: CVValue,
    ) -> torch.Tensor:
        old = _scalar_cv_at(cv_old, self.cv_index)
        new = _scalar_cv_at(cv_new, self.cv_index)
        v_old = self.wall_energy(old)
        v_new = self.wall_energy(new)
        exponent = -(v_new - v_old) / float(self.kbt)
        exponent = max(-_LOG_OVERFLOW_GUARD, min(_LOG_OVERFLOW_GUARD, exponent))
        return torch.exp(torch.tensor(exponent, dtype=torch.float64))

    def wall_energy_batch(self, cv: torch.Tensor) -> torch.Tensor:
        """Vectorized :meth:`wall_energy` over a ``(R,)`` column of CV values."""
        if self.kind == "upper":
            delta = torch.clamp(cv - float(self.at), min=0.0)
        elif self.kind == "lower":
            delta = torch.clamp(float(self.at) - cv, min=0.0)
        else:
            raise ValueError(f"unknown wall kind {self.kind!r}")
        return 0.5 * float(self.kappa) * delta * delta

    def compute_acceptance_factor_batch(
        self,
        cv_old: torch.Tensor,
        cv_new: torch.Tensor,
    ) -> torch.Tensor:
        """Batched sibling of :meth:`compute_acceptance_factor`: one launch
        over ``(R, D)`` CVs, no per-row ``.item()``."""
        v_old = self.wall_energy_batch(cv_old[..., self.cv_index])
        v_new = self.wall_energy_batch(cv_new[..., self.cv_index])
        exponent = -(v_new - v_old) / float(self.kbt)
        exponent = torch.clamp(exponent, min=-_LOG_OVERFLOW_GUARD, max=_LOG_OVERFLOW_GUARD)
        return torch.exp(exponent)

    def evaluate_batch(self, cv: torch.Tensor) -> torch.Tensor:
        """Batched wall energy at ``(R, D)`` CVs, shape ``(R,)``, no ``.item()``."""
        return self.wall_energy_batch(cv[..., self.cv_index])

    def update(self, cv_committed: CVValue, mc_step: int) -> None:
        """Walls are static; nothing to advance per kMC tick."""


def _coerce_factor(value: float | torch.Tensor) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    return torch.tensor(float(value), dtype=torch.float64)


def _cv_component_count(cv: CVValue) -> int:
    if isinstance(cv, torch.Tensor):
        return int(cv.reshape(-1).numel())
    if isinstance(cv, (list, tuple)):
        return len(cv)
    return 1


def _slice_cv_for_main(cv: CVValue, main_ndim: int) -> CVValue:
    """Return the leading ``main_ndim`` components for the primary OPES bias."""
    if isinstance(cv, torch.Tensor):
        flat = cv.reshape(-1)
        if flat.numel() < main_ndim:
            raise ValueError(
                f"CV tensor has {flat.numel()} values, need {main_ndim} for main bias",
            )
        return flat[:main_ndim]
    if isinstance(cv, (list, tuple)):
        return cv[:main_ndim]
    if main_ndim != 1:
        raise ValueError(f"scalar CV value cannot satisfy main_ndim={main_ndim}")
    return cv


@dataclass
class CompositeBias:
    """Combine a primary enhanced-sampling bias with static one-sided walls."""

    main: EnhancedSamplingBias
    walls: list[OneSidedWallBias]
    cv_names: tuple[str, ...]
    main_ndim: int

    def compute_acceptance_factor(
        self,
        cv_old: CVValue,
        cv_new: CVValue,
    ) -> torch.Tensor:
        cv_old_main = _slice_cv_for_main(cv_old, self.main_ndim)
        cv_new_main = _slice_cv_for_main(cv_new, self.main_ndim)
        factor = _coerce_factor(
            self.main.compute_acceptance_factor(cv_old_main, cv_new_main),
        )
        for wall in self.walls:
            factor = factor * wall.compute_acceptance_factor(cv_old, cv_new)
        return factor

    def update(self, cv_committed: CVValue, mc_step: int, **kwargs: Any) -> None:
        main_cv = _slice_cv_for_main(cv_committed, self.main_ndim)
        accepted = {
            name: value
            for name, value in kwargs.items()
            if name in inspect.signature(self.main.update).parameters
        }
        self.main.update(main_cv, mc_step, **accepted)
        for wall in self.walls:
            wall.update(cv_committed, mc_step)

    def update_batch(
        self,
        cv_committed: torch.Tensor,
        mc_step: int,
        **kwargs: Any,
    ) -> None:
        """Deposit into the primary bias once for a multi-walker CV batch.

        Extra keywords (``height_scale`` / ``height_scales`` for weighted
        deposits) are forwarded to the primary bias when it accepts them, and
        dropped for the static walls, which have no heights to scale.
        """
        batch_fn = getattr(self.main, "update_batch", None)
        if not callable(batch_fn):
            per_row = kwargs.pop("height_scales", None)
            for i in range(int(cv_committed.shape[0])):
                row_kwargs = dict(kwargs)
                if per_row is not None:
                    row_kwargs["height_scale"] = float(per_row[i].reshape(()).item())
                self.update(cv_committed[i], mc_step, **row_kwargs)
            return
        accepted = {
            name: value
            for name, value in kwargs.items()
            if name in inspect.signature(batch_fn).parameters
        }
        main = cv_committed
        if main.ndim >= 2 and int(main.shape[-1]) > int(self.main_ndim):
            main = main[..., : int(self.main_ndim)]
        batch_fn(main, mc_step, **accepted)
        for wall in self.walls:
            for i in range(int(cv_committed.shape[0])):
                wall.update(cv_committed[i], mc_step)

    @property
    def n_kernels(self) -> int:
        """Delegate to the primary bias (OPES/metad); walls are static."""
        return int(getattr(self.main, "n_kernels", 0))

    @property
    def kbt(self) -> float:
        return float(getattr(self.main, "kbt", 1.0))

    def wall_energy_sum(self, cv: CVValue) -> float:
        """Total static wall energy at ``cv`` across walls whose CV index is present."""
        if not self.walls:
            return 0.0
        n_comp = _cv_component_count(cv)
        total = 0.0
        for wall in self.walls:
            if wall.cv_index < n_comp:
                total += float(wall.wall_energy(_scalar_cv_at(cv, wall.cv_index)))
        return total

    def evaluate(self, cv: CVValue) -> torch.Tensor:
        """Total bias potential at ``cv`` (primary bias plus static walls)."""
        main_cv = _slice_cv_for_main(cv, self.main_ndim)
        if hasattr(self.main, "evaluate"):
            v_main = self.main.evaluate(main_cv)  # type: ignore[attr-defined]
            if not isinstance(v_main, torch.Tensor):
                v_main = torch.tensor(float(v_main), dtype=torch.float64)
        elif isinstance(self.main, HarmonicUmbrellaBias):
            phi = self.main._scalar_cv(main_cv)  # noqa: SLF001
            v_main = torch.tensor(float(self.main.bias_potential(phi)), dtype=torch.float64)
        else:
            raise AttributeError(
                f"{type(self.main).__name__} has no evaluate(); required for bias evaluation",
            )
        w_sum = self.wall_energy_sum(cv)
        if w_sum == 0.0:
            return v_main
        return v_main + w_sum


def build_wall_biases(
    walls: Sequence[WallSpec],
    cv_names: Sequence[str],
    *,
    kbt: float,
) -> list[OneSidedWallBias]:
    name_to_index = {name: idx for idx, name in enumerate(cv_names)}
    built: list[OneSidedWallBias] = []
    for spec in walls:
        if spec.cv not in name_to_index:
            raise ValueError(
                f"wall CV {spec.cv!r} not in bias CV list {list(cv_names)!r}",
            )
        built.append(
            OneSidedWallBias(
                cv_index=name_to_index[spec.cv],
                at=spec.at,
                kappa=spec.kappa,
                kind=spec.kind,
                kbt=float(kbt),
            ),
        )
    return built


@dataclass
class HarmonicUmbrellaBias:
    """Fixed harmonic umbrella bias for TPS / path sampling.

    Parameters
    ----------
    center
        Restraint center φ₀ (same units as the CV).
    kappa
        Spring constant *k* (energy / CV²), e.g. kJ/mol/Å² for RMSD in Å.
    kbt
        Thermal energy *k*\\ :sub:`B` *T* in the same energy units as *kappa*.
    """

    center: float = 0.0
    kappa: float = 1.0
    kbt: float = 2.494  # ~300 K in kJ/mol
    _samples: list[dict] = field(default_factory=list, repr=False)

    def bias_potential(self, cv: float) -> float:
        """Return V(φ) = 0.5 * kappa * (φ - center)²."""
        d = float(cv) - float(self.center)
        return 0.5 * float(self.kappa) * d * d

    def evaluate(self, cv: float | np.ndarray | torch.Tensor) -> float:
        """Side-effect-free bias energy V(φ) for replica-exchange bookkeeping."""
        return self.bias_potential(self._scalar_cv(cv))

    def compute_acceptance_factor(
        self, cv_old: float | np.ndarray | torch.Tensor, cv_new: float | np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        """Return exp(-(V_new - V_old) / kBT) as a 0-dim tensor. Supports scalar CV only."""
        o = self._scalar_cv(cv_old)
        n = self._scalar_cv(cv_new)
        v_old = self.bias_potential(o)
        v_new = self.bias_potential(n)
        exponent = -(v_new - v_old) / float(self.kbt)
        exponent = max(-700.0, min(700.0, exponent))
        return torch.exp(torch.tensor(exponent, dtype=torch.float64))

    def update(self, cv_committed: float | np.ndarray, mc_step: int, **_deposit_kwargs: object) -> None:
        """Record the committed CV (every kMC tick) for MBAR-compatible post-processing.

        Deposit arguments of the adaptive biases (``height_scale``) are accepted and ignored: the restraint is static.
        """
        phi = self._scalar_cv(cv_committed)
        self._samples.append(
            {
                "mc_step": mc_step,
                "cv": phi,
                "center": float(self.center),
                "kappa": float(self.kappa),
                "kbt": float(self.kbt),
            },
        )

    def set_center(self, new_center: float) -> None:
        """Move umbrella center (annealing schedules)."""
        self.center = float(new_center)

    def set_kappa(self, new_kappa: float) -> None:
        """Change spring constant mid-run if needed."""
        self.kappa = float(new_kappa)

    def set_kbt(self, new_kbt: float) -> None:
        self.kbt = float(new_kbt)

    @property
    def samples(self) -> list[dict]:
        """All recorded tuples for MBAR (each row has center/kappa/kbt at deposition)."""
        return self._samples

    @property
    def n_kernels(self) -> int:
        """Number of deposited bias kernels (always 0 for harmonic umbrella)."""
        return 0

    def clear_samples(self) -> None:
        self._samples.clear()

    def _scalar_cv(self, v: Union[float, np.ndarray, torch.Tensor]) -> float:
        if isinstance(v, torch.Tensor):
            flat = v.detach().reshape(-1)
            if flat.numel() != 1:
                raise ValueError(
                    "HarmonicUmbrellaBias currently supports scalar CV values only.",
                )
            return float(flat.item())
        arr = np.asarray(v, dtype=np.float64).ravel()
        if arr.size != 1:
            raise ValueError(
                "HarmonicUmbrellaBias currently supports scalar CV values only.",
            )
        return float(arr[0])

    def reduced_potential(self, cv: float) -> float:
        """Dimensionless u = V(φ) / (kBT) for pymbar."""
        return self.bias_potential(cv) / float(self.kbt)

    def save_state(self, path: Path | str) -> None:
        """Persist centers/kappa/kbt lists for reproducibility."""
        state = {
            "center": self.center,
            "kappa": self.kappa,
            "kbt": self.kbt,
            "samples": self._samples,
        }
        Path(path).write_text(json.dumps(state, indent=2), encoding="utf-8")

    @classmethod
    def load_state(cls, path: Path | str) -> HarmonicUmbrellaBias:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        bias = cls(
            center=float(data["center"]),
            kappa=float(data["kappa"]),
            kbt=float(data["kbt"]),
        )
        bias._samples = list(data.get("samples", []))
        return bias
