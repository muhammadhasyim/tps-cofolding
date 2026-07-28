"""OF3p reverse-SDE kernel — thin re-export of the generic score-tempering kernel."""

from __future__ import annotations

from tps_cofolding.evaluation.tps.reverse_sde_kernel import ScoreTemperingReverseSDEKernel

__all__ = ["OF3pReverseSDEKernel", "ScoreTemperingReverseSDEKernel"]

# Historical name kept for tests / factory imports.
OF3pReverseSDEKernel = ScoreTemperingReverseSDEKernel
