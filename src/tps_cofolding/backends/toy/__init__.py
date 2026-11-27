"""The analytic double well: a model with a closed-form denoiser that the package's sampler runs on.

It needs no weights, no ``boltz`` and no GPU. :func:`build_double_well` returns the sampler core, the Algorithm 18
kernel, the collective variables and the exact landscapes; see :mod:`tps_cofolding.backends.toy.double_well` for the
formulas, :mod:`tps_cofolding.backends.toy.sampler_core` for what the sampler inputs are and
:mod:`tps_cofolding.backends.toy.reference` for the distribution the sampler reaches with a finite number of steps.
"""
from tps_cofolding.backends.toy.double_well import DoubleWell, helmert
from tps_cofolding.backends.toy.model import CV_NAMES, ToyDoubleWell, build_double_well, double_well_cv_fn
from tps_cofolding.backends.toy.reference import SamplerReference, sampler_reference
from tps_cofolding.backends.toy.sampler_core import (
    PAPER_SAMPLER,
    DoubleWellCore,
    sampler_params,
    sigma_ladder,
)

__all__ = [
    "CV_NAMES",
    "DoubleWell",
    "DoubleWellCore",
    "PAPER_SAMPLER",
    "SamplerReference",
    "ToyDoubleWell",
    "build_double_well",
    "double_well_cv_fn",
    "helmert",
    "sampler_params",
    "sampler_reference",
    "sigma_ladder",
]
