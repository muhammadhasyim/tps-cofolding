"""Everything a study needs to run on the analytic double well, from one call.

    from tps_cofolding.backends.toy import build_double_well
    from tps_cofolding.campaign.driver import run_study

    toy = build_double_well(campaign)                 # or build_double_well(n_steps=200)
    run_study(campaign, kernel=toy.kernel, cv_fn=toy.cv_fn, n_rounds=400, output_dir=out,
                      device="cpu", integrator="af3", n_sde_steps=toy.n_steps, yaml_path=campaign_file)

The kernel is :class:`~tps_cofolding.backends.kernel.AF3Kernel`, the forward kernel of Algorithm 18 for
any core that can denoise; the study driver, the shooting moves, the OPES biases and the replica exchange treat it
like the Boltz-2 kernel.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np
import torch

from tps_cofolding.diffusion.params import AF3Params
from tps_cofolding.backends.toy.double_well import DoubleWell
from tps_cofolding.backends.toy.reference import SamplerReference, sampler_reference
from tps_cofolding.backends.toy.sampler_core import DoubleWellCore, sampler_params

__all__ = ["CV_NAMES", "ToyDoubleWell", "build_double_well", "double_well_cv_fn"]

#: collective variables of the toy, in the order ``cv_fn`` returns them
CV_NAMES = ("well", "spectator")


def double_well_cv_fn(model: DoubleWell) -> Callable[[torch.Tensor], torch.Tensor]:
    """``x -> (well coordinate, first spectator)`` in double precision.

    ``x`` holds ``B`` structures, ``(B, n_atoms, 3)`` or flattened; one structure gives one vector of two values,
    several give ``(B, 2)``, as the study's own collective variables do.
    """

    def cv_fn(x: torch.Tensor) -> torch.Tensor:
        atoms = x.reshape(x.shape[0], -1, 3).double()
        u = model.internal(atoms)
        cv = torch.stack([u[:, 0, 0], u[:, 0, 1]], dim=-1)
        return cv[0] if cv.shape[0] == 1 else cv

    return cv_fn


@dataclass
class ToyDoubleWell:
    """The double well as a model of the package: the pieces the study driver takes and the exact answers.

    ``core`` and ``kernel`` are the sampler, ``cv_fn`` maps structures to the collective variables ``cv_names``
    (``well``: the coordinate with the two wells; ``spectator``: an independent Gaussian coordinate), and ``model``
    holds the closed forms of the data distribution: ``model.landscape``, ``model.plane_landscape``,
    ``model.basin_populations``. :meth:`sampler_reference` is the distribution the sampler itself reaches, which
    is what a run on this model must reproduce.
    """

    model: DoubleWell
    core: DoubleWellCore
    kernel: Any
    cv_fn: Callable[[torch.Tensor], torch.Tensor]
    cv_names: tuple[str, ...] = CV_NAMES
    _reference: Any = field(default=None, repr=False)

    @property
    def n_steps(self) -> int:
        return int(self.core.num_sampling_steps)

    def sampler_reference(self, *, n_grid: int = 4001) -> SamplerReference:
        """Terminal distribution of independent generation with this core's steps, by quadrature (no sampling).

        Its landscape, basin populations and binned probabilities are the reference for every run on this model.
        """
        key = (tuple(self.core.schedule), int(n_grid))
        if self._reference is None or self._reference[0] != key:
            self._reference = (key, sampler_reference(self.model, self.core.af3_params, self.core.schedule,
                                                      n_grid=n_grid))
        return self._reference[1]

    def exact_landscape(self, well: Any, spectator: Any | None = None) -> np.ndarray:
        """Exact landscape of the data distribution, ``F = -ln p`` with its minimum at zero.

        One argument gives the profile along the well coordinate; two give the surface on the plane of the two
        collective variables. Algorithm 18 does not sample this distribution exactly (see
        :mod:`tps_cofolding.backends.toy.sampler_core`); :meth:`sampler_reference` gives what it samples.
        """
        if spectator is None:
            return self.model.landscape(well)
        return self.model.plane_landscape(well, spectator)

    def exact_basin_populations(self, dividing_surface: float = 0.0) -> tuple[float, float]:
        """Exact populations of the left and right wells of the data distribution.

        With the dividing surface at 0 they are one half each, for the data distribution and, by the symmetry of
        every step, for the sampler as well.
        """
        return self.model.basin_populations(dividing_surface)

    def exact_binned_landscape(self, edges: Any, *, axis: str = "well") -> np.ndarray:
        """``-ln`` of the probability of each bin of ``edges`` under the data distribution, minimum at zero.

        This is what a histogram of samples of the data distribution converges to, bin for bin.
        """
        edges = np.asarray(edges, dtype=float)
        if axis == "well":
            cdf = self.model.cdf(edges)
        elif axis == "spectator":
            from math import erf, sqrt

            cdf = np.array([0.5 * (1 + erf(e / sqrt(2 * self.model.spectator_variance))) for e in edges])
        else:
            raise ValueError("axis must be 'well' or 'spectator'")
        mass = np.diff(cdf)
        with np.errstate(divide="ignore"):
            f = -np.log(mass)
        return f - np.nanmin(f[np.isfinite(f)])


def build_double_well(
    campaign: Mapping[str, Any] | None = None,
    *,
    a: float | None = None,
    variance: float | None = None,
    spectator_variance: float | None = None,
    n_atoms: int | None = None,
    n_steps: int | None = None,
    sampler: str | AF3Params | None = None,
    dtype: torch.dtype = torch.float32,
) -> ToyDoubleWell:
    """The double well, its sampler core and kernel, its collective variables and its exact landscape.

    Parameters are read from the campaign and can be overridden by keyword:

    * ``system.toy``: ``a``, ``variance``, ``spectator_variance``, ``n_atoms`` and ``sampler`` (``paper``, or a
      mapping with any of ``eta``, ``lambda``, ``gamma_0``, ``gamma_min``, ``rho``, ``sigma_min``, ``sigma_max``,
      ``sigma_data`` to change single values of it);
    * ``rollout.n_sde_steps`` (else ``system.diffusion_steps``): the number of steps;
    * ``adjoint_sde.tempering_direction``: the direction a score-tempered replica shifts its noise along
      (``prefix_velocity`` by default), and the replica ladder decides whether directions are recorded.

    With no campaign the defaults are the paper's: ``a = 2``, ``v = 1/2``, 200 steps, the ``paper`` sampler.
    """
    from tps_cofolding.backends.kernel import AF3Kernel

    c = dict(campaign or {})
    system = dict(c.get("system") or {})
    toy = dict(system.get("toy") or {})

    def pick(value: Any, key: str, default: Any) -> Any:
        return value if value is not None else toy.get(key, default)

    model = DoubleWell(
        a=float(pick(a, "a", 2.0)),
        variance=float(pick(variance, "variance", 0.5)),
        spectator_variance=float(pick(spectator_variance, "spectator_variance", 0.5)),
        n_atoms=int(pick(n_atoms, "n_atoms", 2)),
    )
    spec = sampler if sampler is not None else toy.get("sampler", "paper")
    if isinstance(spec, Mapping):
        fields = {("lambda_" if k == "lambda" else k): float(v) for k, v in spec.items() if k != "preset"}
        params = sampler_params(spec.get("preset", "paper"), **fields)
    elif isinstance(spec, AF3Params):
        params = sampler_params(spec)
    else:
        params = sampler_params(spec)
    steps = n_steps
    if steps is None:
        steps = (c.get("rollout") or {}).get("n_sde_steps", system.get("diffusion_steps", 200))
    core = DoubleWellCore(model=model, params=params, num_sampling_steps=int(steps), dtype=dtype)
    core.build_schedule(int(steps))
    core.tempering_direction = str((c.get("adjoint_sde") or {}).get("tempering_direction") or "prefix_velocity")
    if campaign is not None:
        from tps_cofolding.enhanced.tempering.options import enable_tilt_recording

        enable_tilt_recording(c, core)
    power = float((c.get("adjoint_sde") or {}).get("schedule_power", 0.0))
    kernel = AF3Kernel(core, n_steps=int(steps), schedule_power=power)
    return ToyDoubleWell(model=model, core=core, kernel=kernel, cv_fn=double_well_cv_fn(model))
