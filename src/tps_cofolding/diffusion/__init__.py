"""The sampler the paths live on: Algorithm 18 of AlphaFold 3, the native Boltz-2 sampler, as one shared step.

Every backend that samples with Algorithm 18 goes through
:func:`tps_cofolding.diffusion.step.af3_step`; the backend supplies its
denoiser, atom mask and the native details (sigma ladder, alignment) through
:class:`tps_cofolding.diffusion.params.AF3Params`. This package must stay
importable without ``boltz``.
"""

from tps_cofolding.diffusion.params import AF3Params, StepSchedule, af3_schedule, native_sigma_ladder

__all__ = ["AF3Params", "StepSchedule", "af3_schedule", "native_sigma_ladder"]
