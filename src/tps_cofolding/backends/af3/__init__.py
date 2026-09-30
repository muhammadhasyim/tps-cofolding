"""AF3 Algorithm 18, the native Boltz-2 / OpenFold3 sampler, as one shared step.

Every backend that samples with Algorithm 18 goes through
:func:`tps_cofolding.backends.af3.step.af3_step`; the backend supplies its
denoiser, atom mask and the native details (sigma ladder, alignment) through
:class:`tps_cofolding.backends.af3.params.AF3Params`. This package must stay
importable without ``boltz`` (the OF3p environment has none).
"""

from tps_cofolding.backends.af3.params import AF3Params, StepSchedule, af3_schedule, native_sigma_ladder

__all__ = ["AF3Params", "StepSchedule", "af3_schedule", "native_sigma_ladder"]
