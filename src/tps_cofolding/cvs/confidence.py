"""Collective-variable factory functions backed by the Boltz-2 ConfidenceModule."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.backends.boltz2.confidence import (
    BOLTZ_CONFIDENCE_CV_NAMES,
    SharedConfidenceBatchEvaluator,
    build_confidence_network_kwargs,
    heavy_feats_for_bundle,
    project_live_coords_to_heavy,
)
from tps_cofolding.cvs.batch import collecting

logger = logging.getLogger(__name__)

__all__ = [
    "BOLTZ_CONFIDENCE_CV_NAMES",
    "make_boltz_confidence_cv_functions",
]


def _resolve_pocket_and_ligand_heavy_indices(
    bundle: Any,
    heavy_feats: Mapping[str, Any],
    *,
    campaign_cfg: Mapping[str, Any] | None = None,
    reference_coords: np.ndarray | None = None,
    pocket_radius: float = 6.0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Resolve optional heavy-atom ``(pocket_idx, ligand_idx)`` for ``pocket_plddt`` / ``ligand_plddt``."""
    study = (campaign_cfg or {}).get("study") or {}
    topo_raw = study.get("topo_npz")
    topo_npz: Path | None = None
    if topo_raw:
        from tps_cofolding.campaign import files as campaign_files  # noqa: PLC0415

        topo_npz = campaign_files.existing_path(str(topo_raw), key="study.topo_npz")
    elif getattr(bundle, "topo_npz", None) is not None:
        cand = Path(bundle.topo_npz)
        if cand.is_file():
            topo_npz = cand

    ref = reference_coords
    if ref is None and getattr(bundle, "reference_coords_angstrom", None) is not None:
        ref = np.asarray(bundle.reference_coords_angstrom, dtype=np.float64)

    if topo_npz is not None and ref is not None:
        try:
            from tps_cofolding.cvs.pose import build_pose_cv_indexer  # noqa: PLC0415
            from tps_cofolding.io.boltz_npz_export import load_topo  # noqa: PLC0415

            structure, _ = load_topo(topo_npz)
            ref_t = torch.as_tensor(np.asarray(ref, dtype=np.float32))
            if ref_t.ndim == 3:
                ref_t = ref_t[0]
            ref_heavy = project_live_coords_to_heavy(
                ref_t, bundle=bundle, heavy_feats=heavy_feats,
            )[0].cpu().numpy()
            indexer = build_pose_cv_indexer(
                ref_heavy,
                structure=structure,
                pocket_radius=float(pocket_radius),
            )
            pocket_idx = np.asarray(indexer.pocket_heavy_idx, dtype=np.int64)
            lig_idx = np.asarray(indexer.ligand_idx, dtype=np.int64)
            return pocket_idx, lig_idx
        except Exception as exc:  # noqa: BLE001 - protein-only targets have no nonpolymer ligand
            logger.debug("PoseCVIndexer unavailable for confidence pocket/ligand indices: %s", exc)

    return None, None


def make_boltz_confidence_cv_functions(
    session: Any,
    names: Sequence[str],
    *,
    campaign_cfg: Mapping[str, Any] | None = None,
    reference_coords: np.ndarray | None = None,
    evaluator: SharedConfidenceBatchEvaluator | None = None,
    collect_only: bool = False,
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """Build one callable per requested Boltz-2 confidence CV, sharing a single cached evaluator.

    Each callable maps ``(N, 3)`` or ``(B, N, 3)`` live coordinates (heavy-atom or
    ``boltz_all_atom``) to a scalar (for ``(N, 3)`` or ``(1, N, 3)``) or ``(B,)``
    ``float64`` tensor on the input coordinate device.
    """
    wanted = tuple(n for n in BOLTZ_CONFIDENCE_CV_NAMES if n in set(names))
    unknown = sorted(set(names) - set(BOLTZ_CONFIDENCE_CV_NAMES))
    if unknown:
        raise ValueError(
            f"unknown Boltz-2 confidence CV names {unknown}; expected {BOLTZ_CONFIDENCE_CV_NAMES}",
        )

    if evaluator is None:
        if session is None:
            raise ValueError(f"Boltz-2 confidence CVs {list(wanted)} require a live Boltz2Session")
        bundle = getattr(session, "bundle", session)
        model = getattr(bundle, "model", None)
        if model is None or not hasattr(model, "confidence_module"):
            raise ValueError(
                f"Boltz-2 confidence CVs {list(wanted)} require a model loaded with confidence_prediction=True",
            )
        study = (campaign_cfg or {}).get("study") or {}
        conf_cfg = dict(study.get("confidence") or {})
        heavy_feats = heavy_feats_for_bundle(bundle, getattr(bundle, "network_kwargs", None))
        recycling_steps = int(getattr(session, "recycling_steps", 1))
        conf_net_kw = build_confidence_network_kwargs(
            model,
            heavy_feats,
            recycling_steps=recycling_steps,
            existing_network_kwargs=getattr(bundle, "network_kwargs", None),
        )
        pocket_idx, ligand_idx = _resolve_pocket_and_ligand_heavy_indices(
            bundle,
            heavy_feats,
            campaign_cfg=campaign_cfg,
            reference_coords=reference_coords,
            pocket_radius=float(conf_cfg.get("pocket_radius", 6.0)),
        )
        chunk_raw = conf_cfg.get("chunk_size")
        evaluator = SharedConfidenceBatchEvaluator(
            model.confidence_module,
            network_kwargs=conf_net_kw,
            bundle=bundle,
            pocket_heavy_idx=pocket_idx,
            ligand_heavy_idx=ligand_idx,
            chunk_size=int(chunk_raw) if chunk_raw is not None else None,
            autocast_dtype=conf_cfg.get("autocast_dtype"),
        )

    def _make(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        def _cv(coords: torch.Tensor) -> torch.Tensor:
            single = coords.dim() == 2 or (coords.dim() == 3 and int(coords.shape[0]) == 1)
            if collect_only and not collecting():
                shape = () if single else (int(coords.shape[0]),)
                return torch.full(shape, float("nan"), device=coords.device, dtype=torch.float64)
            vals = evaluator.cached(coords, wanted)[name].to(coords.device)
            return vals.reshape(()) if single else vals

        _cv.__name__ = name
        _cv.confidence_evaluator = evaluator  # type: ignore[attr-defined]
        return _cv

    return {name: _make(name) for name in wanted}
