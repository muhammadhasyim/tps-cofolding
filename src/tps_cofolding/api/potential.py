"""Potentials contributing to the Metropolis acceptance (bias or wall)."""

from __future__ import annotations

from typing import Any, ClassVar

from tps_cofolding.enhanced.from_campaign import build_bias
from tps_cofolding.enhanced.restraints import WallSpec

__all__ = [
    "Potential",
    "TorchOPESPotential",
    "WallPotential",
]


class Potential:
    role: ClassVar[str] = "bias"  # "bias" | "wall"


class TorchOPESPotential(Potential):
    role = "bias"

    def __init__(
        self,
        *,
        cvs: tuple[str, ...] | None = None,
        barrier: float = 5.0,
        biasfactor: float | None = None,
        pace: int = 1,
        sigma: Any = None,
        explore: bool = False,
        kbt: float | None = None,
        **params: Any,
    ) -> None:
        self.cvs = tuple(cvs) if cvs else None
        self.pace = int(pace)
        self.explore = bool(explore)
        self.kbt = kbt
        self._params: dict[str, Any] = {"barrier": barrier, **params}
        if biasfactor is not None:
            self._params["biasfactor"] = biasfactor
        # Torch OPES factory requires sigma; default to adaptive bandwidth.
        self._params["sigma"] = sigma if sigma is not None else "ADAPTIVE"

    def _build_bias(self, system: Any, *, kbt: float) -> Any:
        cvs = self.cvs or system.cv_names
        if not cvs:
            raise ValueError(
                "TorchOPESPotential requires CVs; call system.setCollectiveVariables(...)",
            )
        return build_bias(
            cvs,
            engine="torch",
            method="opes_explore" if self.explore else "opes_metad",
            kbt=self.kbt if self.kbt is not None else kbt,
            pace=self.pace,
            params=self._params,
            device=system.device,
        )


class WallPotential(Potential):
    role = "wall"

    def __init__(
        self,
        *,
        cv: str,
        at: float,
        kappa: float,
        kind: str = "upper",
    ) -> None:
        self.spec = WallSpec(cv=cv, at=float(at), kappa=float(kappa), kind=kind)
