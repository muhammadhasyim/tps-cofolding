"""Collective-variable factory functions backed by the Boltz-2 AffinityModule."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.backends.boltz2.affinity import (
    BOLTZ_AFFINITY_CV_NAMES,
    CachedAffinityRunner,
)
from tps_cofolding.cvs.batch import collecting

logger = logging.getLogger(__name__)

__all__ = [
    "BOLTZ_AFFINITY_CV_NAMES",
    "SharedAffinityBatchEvaluator",
    "make_boltz_affinity_cv_functions",
]


class SharedAffinityBatchEvaluator:
    """Per-batch cached evaluator shared across ``boltz_affinity`` and ``boltz_binder_prob``."""

    def __init__(
        self,
        runner: CachedAffinityRunner,
        *,
        batch_size: int = 16,
    ) -> None:
        self.runner = runner
        self.batch_size = max(1, int(batch_size))
        self._cache: tuple[tuple[Any, ...], dict[str, torch.Tensor], torch.Tensor] | None = None

    def evaluate(self, coords: torch.Tensor) -> dict[str, torch.Tensor]:
        x_in = coords.unsqueeze(0) if coords.dim() == 2 else coords
        n_batch = int(x_in.shape[0])
        finite = torch.isfinite(x_in.reshape(n_batch, -1)).all(dim=1)
        if not bool(finite.any()):
            nan = torch.full((n_batch,), float("nan"), dtype=torch.float64, device=coords.device)
            return {"boltz_affinity": nan, "boltz_binder_prob": nan.clone()}

        x_safe = x_in
        if not bool(finite.all()):
            good = int(torch.nonzero(finite, as_tuple=False)[0].item())
            x_safe = x_in.clone()
            x_safe[~finite] = x_in[good]

        raw = self.runner.forward_tensors(x_safe, batch_size=self.batch_size)
        aff = raw["affinity_pred_value"].to(device=coords.device, dtype=torch.float64)
        prob = raw["affinity_probability_binary"].to(device=coords.device, dtype=torch.float64)
        if not bool(finite.all()):
            fin_dev = finite.to(coords.device)
            aff = torch.where(fin_dev, aff, torch.full_like(aff, float("nan")))
            prob = torch.where(fin_dev, prob, torch.full_like(prob, float("nan")))
        return {
            "boltz_affinity": aff,
            "boltz_binder_prob": prob,
        }

    def cached(self, coords: torch.Tensor) -> dict[str, torch.Tensor]:
        from tps_cofolding.backends.boltz2.confidence import _same_coordinates_nan_safe  # noqa: PLC0415

        ver = None if coords.is_inference() else coords._version
        key = (coords.data_ptr(), ver, tuple(coords.shape), coords.dtype, str(coords.device))
        if not _same_coordinates_nan_safe(self._cache, key, coords):
            self._cache = (key, self.evaluate(coords), coords.detach().clone())
        return self._cache[1]


def make_boltz_affinity_cv_functions(
    session: Any,
    names: Sequence[str],
    *,
    campaign_cfg: Mapping[str, Any] | None = None,
    reference_coords: np.ndarray | None = None,
    evaluator: SharedAffinityBatchEvaluator | None = None,
    collect_only: bool = False,
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """Build ``boltz_affinity`` (``log10(IC50 / uM)``) and ``boltz_binder_prob`` CVs."""
    wanted = tuple(n for n in BOLTZ_AFFINITY_CV_NAMES if n in set(names))
    unknown = sorted(set(names) - set(BOLTZ_AFFINITY_CV_NAMES))
    if unknown:
        raise ValueError(
            f"unknown Boltz-2 affinity CV names {unknown}; expected {BOLTZ_AFFINITY_CV_NAMES}",
        )

    if evaluator is None:
        if session is None:
            raise ValueError(f"Boltz-2 affinity CVs {list(wanted)} require a live Boltz2Session")
        study = (campaign_cfg or {}).get("study") or {}
        aff_cfg = dict(study.get("affinity") or {})
        ckpt_raw = aff_cfg.get("checkpoint")
        ckpt_path: Path | None = None
        if ckpt_raw:
            from tps_cofolding.campaign import files as campaign_files  # noqa: PLC0415

            ckpt_path = campaign_files.existing_path(str(ckpt_raw), key="study.affinity.checkpoint")
        runner = CachedAffinityRunner.from_boltz_session(
            session,
            affinity_checkpoint=ckpt_path,
            binder_chain=aff_cfg.get("binder_chain"),
            affinity_mw_correction=bool(aff_cfg.get("mw_correction", False)),
            crop_reference_coords=reference_coords,
            recycling_steps=int(aff_cfg.get("recycling_steps", 5)),
        )
        evaluator = SharedAffinityBatchEvaluator(
            runner,
            batch_size=int(aff_cfg.get("batch_size", 16)),
        )

    def _make(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        def _cv(coords: torch.Tensor) -> torch.Tensor:
            single = coords.dim() == 2 or (coords.dim() == 3 and int(coords.shape[0]) == 1)
            if collect_only and not collecting():
                shape = () if single else (int(coords.shape[0]),)
                return torch.full(shape, float("nan"), device=coords.device, dtype=torch.float64)
            vals = evaluator.cached(coords)[name].to(coords.device)
            return vals.reshape(()) if single else vals

        _cv.__name__ = name
        _cv.affinity_evaluator = evaluator  # type: ignore[attr-defined]
        return _cv

    return {name: _make(name) for name in wanted}
