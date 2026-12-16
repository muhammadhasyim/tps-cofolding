"""Boltz-2 trunk properties (distogram, embeddings, B-factor, method conditioning) and analytical physical potentials."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.backends.boltz2.confidence import (
    heavy_feats_for_bundle,
    project_live_coords_to_heavy,
)
from tps_cofolding.cvs.batch import collecting

logger = logging.getLogger(__name__)

__all__ = [
    "BOLTZ_POTENTIAL_CV_NAMES",
    "BoltzPotentialEvaluator",
    "TrunkDistogramSummary",
    "compute_predicted_bfactor",
    "compute_trunk_distogram_summary",
    "evaluate_boltz2_potentials",
    "make_boltz_potential_cv_functions",
    "normalize_boltz_method",
    "save_trunk_embeddings_npz",
]

BOLTZ_POTENTIAL_CV_NAMES: tuple[str, ...] = (
    "boltz_vdw_overlap",
    "boltz_geom_violation",
)


def normalize_boltz_method(method: str | None) -> str | None:
    """Validate and normalize ``system.boltz_method`` against ``boltz.data.const.method_types_ids``."""
    if method is None:
        return None
    cleaned = str(method).strip()
    if not cleaned:
        return None
    from boltz.data import const  # noqa: PLC0415

    low = cleaned.lower()
    if low not in const.method_types_ids:
        supported = sorted(const.method_types_ids.keys())
        raise ValueError(
            f"Unsupported Boltz-2 experimental method {method!r}; supported methods: {supported}",
        )
    return low


@dataclass(frozen=True)
class TrunkDistogramSummary:
    """Decoded token-token distance probabilities and contact map from ``DistogramModule``."""

    bin_centers_angstrom: np.ndarray
    probabilities: np.ndarray
    expected_distance_angstrom: np.ndarray
    contact_probability: np.ndarray
    entropy_nats: np.ndarray
    token_pad_mask: np.ndarray
    contact_cutoff_angstrom: float


def compute_trunk_distogram_summary(
    pdistogram_or_model: Any,
    feats: Mapping[str, Any] | None = None,
    *,
    z: torch.Tensor | None = None,
    min_dist: float = 2.0,
    max_dist: float = 22.0,
    contact_cutoff_angstrom: float = 8.0,
) -> TrunkDistogramSummary:
    """Decode Boltz-2 ``pdistogram`` logits into distance expectations, contact probabilities, and entropies."""
    if isinstance(pdistogram_or_model, torch.Tensor):
        logits = pdistogram_or_model
    elif hasattr(pdistogram_or_model, "distogram_module"):
        if z is None:
            raise ValueError("z must be provided when passing a Boltz-2 model to compute_trunk_distogram_summary")
        with torch.inference_mode():
            logits = pdistogram_or_model.distogram_module(z)
    else:
        raise TypeError("expected pdistogram Tensor or model with distogram_module")

    with torch.inference_mode():
        t = logits.detach().float()
        # Boltz-2 pdistogram has shape (B, N_tok, N_tok, num_distograms, num_bins) or (B, N_tok, N_tok, num_bins).
        if t.dim() == 5:
            probs_t = torch.softmax(t, dim=-1).mean(dim=-2)[0]
        elif t.dim() == 4:
            probs_t = torch.softmax(t, dim=-1)[0]
        elif t.dim() == 3:
            probs_t = torch.softmax(t, dim=-1)
        else:
            raise ValueError(f"unexpected pdistogram shape {tuple(t.shape)}")

        num_bins = int(probs_t.shape[-1])
        boundaries = torch.linspace(float(min_dist), float(max_dist), num_bins - 1, device=probs_t.device)
        step = float((max_dist - min_dist) / max(1, num_bins - 2))
        lower_edges = torch.cat([boundaries[:1] - step, boundaries])
        upper_edges = torch.cat([boundaries, boundaries[-1:] + step])
        centers = 0.5 * (lower_edges + upper_edges)

        expected_dist = torch.sum(probs_t * centers.view(1, 1, -1), dim=-1)
        contact_bins = upper_edges <= float(contact_cutoff_angstrom)
        if not bool(contact_bins.any()):
            contact_bins = centers <= float(contact_cutoff_angstrom)
        contact_prob = probs_t[..., contact_bins].sum(dim=-1)
        entropy = -torch.sum(probs_t * torch.log(probs_t.clamp(min=1e-12)), dim=-1)

        n_tok = int(probs_t.shape[0])
        if feats is not None and "token_pad_mask" in feats:
            tok_mask = feats["token_pad_mask"][0].detach().cpu().numpy().astype(bool)[:n_tok]
        else:
            tok_mask = np.ones(n_tok, dtype=bool)

    return TrunkDistogramSummary(
        bin_centers_angstrom=centers.detach().cpu().numpy().astype(np.float32),
        probabilities=probs_t.detach().cpu().numpy().astype(np.float32),
        expected_distance_angstrom=expected_dist.detach().cpu().numpy().astype(np.float32),
        contact_probability=contact_prob.detach().cpu().numpy().astype(np.float32),
        entropy_nats=entropy.detach().cpu().numpy().astype(np.float32),
        token_pad_mask=tok_mask,
        contact_cutoff_angstrom=float(contact_cutoff_angstrom),
    )


def compute_predicted_bfactor(
    model: Any,
    s_trunk: torch.Tensor,
) -> np.ndarray | None:
    """Evaluate Boltz-2 ``BFactorModule`` on ``s_trunk`` when active on the checkpoint."""
    if not getattr(model, "predict_bfactor", False) or not hasattr(model, "bfactor_module"):
        return None
    with torch.inference_mode():
        raw = model.bfactor_module(s_trunk.detach())
        if raw.dim() >= 3 and int(raw.shape[-1]) > 1:
            probs = torch.softmax(raw.float(), dim=-1)
            bins = torch.linspace(0.0, 100.0, int(probs.shape[-1]), device=probs.device)
            bfac = torch.sum(probs * bins, dim=-1)
        else:
            bfac = raw.float().squeeze(-1)
        return bfac[0].detach().cpu().numpy().astype(np.float32)


def save_trunk_embeddings_npz(
    output_npz: Path,
    *,
    network_kwargs: Mapping[str, Any],
    model: Any | None = None,
    feats: Mapping[str, Any] | None = None,
    include_distogram: bool = True,
    contact_cutoff_angstrom: float = 8.0,
) -> Path:
    """Export trunk ``(s, z)`` embeddings (matching upstream ``--write_embeddings``) and optional distogram/B-factors."""
    s = network_kwargs.get("s", network_kwargs.get("s_trunk"))
    z = network_kwargs.get("z", network_kwargs.get("z_trunk"))
    if s is None or z is None:
        raise KeyError("network_kwargs missing trunk 's'/'s_trunk' or 'z'/'z_trunk' tensors")

    payload: dict[str, Any] = {
        "s": s.detach().cpu().float().numpy(),
        "z": z.detach().cpu().float().numpy(),
    }
    if "s_inputs" in network_kwargs and isinstance(network_kwargs["s_inputs"], torch.Tensor):
        payload["s_inputs"] = network_kwargs["s_inputs"].detach().cpu().float().numpy()

    if include_distogram:
        pdist = network_kwargs.get("pdistogram")
        if pdist is None and model is not None and hasattr(model, "distogram_module"):
            with torch.inference_mode():
                pdist = model.distogram_module(z)
        if isinstance(pdist, torch.Tensor):
            summary = compute_trunk_distogram_summary(
                pdist,
                feats if feats is not None else network_kwargs.get("feats"),
                contact_cutoff_angstrom=contact_cutoff_angstrom,
            )
            payload["distogram_bin_centers"] = summary.bin_centers_angstrom
            payload["expected_token_distance"] = summary.expected_distance_angstrom
            payload["token_contact_probability"] = summary.contact_probability
            payload["distogram_entropy"] = summary.entropy_nats
            payload["token_pad_mask"] = summary.token_pad_mask

    if model is not None:
        pbf = compute_predicted_bfactor(model, s)
        if pbf is not None:
            payload["predicted_bfactor"] = pbf

    out = Path(output_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    return out


class BoltzPotentialEvaluator:
    """Cached evaluator for Boltz-2 analytical physical and stereochemical potentials at endpoint ``t = 0``."""

    def __init__(
        self,
        feats: Mapping[str, Any],
        *,
        bundle: Any | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        from boltz.model.potentials.potentials import get_potentials  # noqa: PLC0415

        self.bundle = bundle
        self.raw_feats = feats
        if device is None:
            if "atom_pad_mask" in feats and isinstance(feats["atom_pad_mask"], torch.Tensor):
                self.device = feats["atom_pad_mask"].device
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.feats: dict[str, Any] = {
            k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
            for k, v in feats.items()
        }

        potentials = get_potentials(
            {
                "fk_steering": True,
                "physical_guidance_update": True,
                "contact_guidance_update": False,
            },
            boltz2=True,
        )
        self._compiled_potentials: list[tuple[str, Any, dict[str, Any], tuple[Any, ...]]] = []
        with torch.inference_mode():
            for pot in potentials:
                key = _potential_short_key(type(pot).__name__)
                params = pot.compute_parameters(0.0) or {}
                try:
                    precomp = pot.compute_args(self.feats, params)
                except KeyError:
                    # Synthetic/minimal test feature dicts without all constraint keys skip unavailable terms.
                    continue
                self._compiled_potentials.append((key, pot, params, precomp))

        self._cache: tuple[tuple[Any, ...], dict[str, torch.Tensor], torch.Tensor] | None = None

    def evaluate(self, coords: torch.Tensor) -> dict[str, torch.Tensor]:
        """Evaluate all available Boltz-2 physical potentials across ``(N, 3)`` or ``(B, N, 3)``."""
        x_in = coords.unsqueeze(0) if coords.dim() == 2 else coords
        n_batch = int(x_in.shape[0])
        finite = torch.isfinite(x_in.reshape(n_batch, -1)).all(dim=1)
        x_heavy = project_live_coords_to_heavy(
            x_in, bundle=self.bundle, heavy_feats=self.feats,
        ).to(device=self.device, dtype=torch.float32)

        if not bool(finite.all()):
            if not bool(finite.any()):
                keys = [k for k, *_ in self._compiled_potentials] + list(BOLTZ_POTENTIAL_CV_NAMES)
                return {
                    k: torch.full((n_batch,), float("nan"), dtype=torch.float64, device=coords.device)
                    for k in keys
                }
            good = int(torch.nonzero(finite, as_tuple=False)[0].item())
            x_safe = x_heavy.clone()
            x_safe[~finite] = x_heavy[good]
            x_heavy = x_safe

        out: dict[str, torch.Tensor] = {}
        with torch.inference_mode():
            for key, pot, params, precomp in self._compiled_potentials:
                val = _eval_single_precomputed_potential(pot, x_heavy, params, precomp)
                out[key] = val.to(device=coords.device, dtype=torch.float64)

        vdw = out.get("vdw_overlap", torch.zeros(n_batch, dtype=torch.float64, device=coords.device))
        geom = torch.zeros(n_batch, dtype=torch.float64, device=coords.device)
        for gkey in ("connections", "posebusters", "chiral_atom", "stereo_bond", "planar_bond"):
            if gkey in out:
                geom = geom + out[gkey]

        out["boltz_vdw_overlap"] = vdw
        out["boltz_geom_violation"] = geom

        if not bool(finite.all()):
            fin_dev = finite.to(coords.device)
            for k, vec in list(out.items()):
                out[k] = torch.where(fin_dev, vec, torch.full_like(vec, float("nan")))
        return out

    def cached(self, coords: torch.Tensor) -> dict[str, torch.Tensor]:
        from tps_cofolding.backends.boltz2.confidence import _same_coordinates_nan_safe  # noqa: PLC0415

        ver = None if coords.is_inference() else coords._version
        key = (coords.data_ptr(), ver, tuple(coords.shape), coords.dtype, str(coords.device))
        if not _same_coordinates_nan_safe(self._cache, key, coords):
            self._cache = (key, self.evaluate(coords), coords.detach().clone())
        return self._cache[1]


def _potential_short_key(cls_name: str) -> str:
    mapping = {
        "SymmetricChainCOMPotential": "symmetric_chain_com",
        "VDWOverlapPotential": "vdw_overlap",
        "ConnectionsPotential": "connections",
        "PoseBustersPotential": "posebusters",
        "ChiralAtomPotential": "chiral_atom",
        "StereoBondPotential": "stereo_bond",
        "PlanarBondPotential": "planar_bond",
    }
    return mapping.get(cls_name, cls_name.lower())


def _eval_single_precomputed_potential(
    pot: Any,
    coords: torch.Tensor,
    parameters: Mapping[str, Any],
    precomp: tuple[Any, ...],
) -> torch.Tensor:
    """Execute ``Potential.compute`` reusing cached ``compute_args`` outputs."""
    index, args, com_args, ref_args, operator_args = precomp
    if int(index.shape[1]) == 0:
        return torch.zeros(coords.shape[:-2], device=coords.device, dtype=torch.float32)

    c_work = coords
    if com_args is not None:
        com_index, atom_pad_mask = com_args
        unpad_com_index = com_index[atom_pad_mask]
        unpad_coords = c_work[..., atom_pad_mask, :]
        c_work = torch.zeros(
            (*unpad_coords.shape[:-2], int(unpad_com_index.max().item()) + 1, 3),
            device=c_work.device,
            dtype=c_work.dtype,
        ).scatter_reduce(
            -2,
            unpad_com_index.unsqueeze(-1).expand_as(unpad_coords),
            unpad_coords,
            "mean",
        )

    if ref_args is not None:
        ref_coords, ref_mask, ref_atom_index, _ref_token_index = ref_args
        c_work = c_work[..., ref_atom_index, :]
    else:
        ref_coords, ref_mask = None, None

    negation_mask, union_index = operator_args if operator_args is not None else (None, None)
    value = pot.compute_variable(
        c_work,
        index,
        ref_coords=ref_coords,
        ref_mask=ref_mask,
        compute_gradient=False,
    )
    energy = pot.compute_function(
        value,
        *args,
        negation_mask=negation_mask,
        compute_derivative=False,
    )
    if union_index is not None:
        lam = float(parameters["union_lambda"])
        neg_exp = torch.exp(-lam * energy)
        z_part = torch.zeros(
            (*energy.shape[:-1], int(union_index.max().item()) + 1),
            device=union_index.device,
            dtype=energy.dtype,
        ).scatter_reduce(
            -1,
            union_index.expand_as(neg_exp),
            neg_exp,
            "sum",
        )
        denom = z_part[..., union_index]
        softmax_e = torch.where(denom == 0, torch.zeros_like(neg_exp), neg_exp / denom.clamp(min=1e-30))
        return (energy * softmax_e).sum(dim=-1)
    return energy.sum(dim=tuple(range(1, energy.dim())))


def evaluate_boltz2_potentials(
    coords: torch.Tensor | np.ndarray,
    feats: Mapping[str, Any],
    *,
    bundle: Any | None = None,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Evaluate Boltz-2 physical/stereochemical potentials across an ``(S, N, 3)`` pose archive."""
    x_t = torch.as_tensor(coords, dtype=torch.float32)
    if x_t.dim() == 2:
        x_t = x_t.unsqueeze(0)
    evaluator = BoltzPotentialEvaluator(feats, bundle=bundle)
    step = max(1, int(batch_size))
    chunks: list[dict[str, torch.Tensor]] = []
    for start in range(0, int(x_t.shape[0]), step):
        chunks.append(evaluator.evaluate(x_t[start : start + step]))
    if not chunks:
        return {name: np.zeros(0, dtype=np.float32) for name in BOLTZ_POTENTIAL_CV_NAMES}
    return {
        k: torch.cat([c[k] for c in chunks], dim=0).detach().cpu().numpy().astype(np.float32)
        for k in chunks[0]
    }


def make_boltz_potential_cv_functions(
    session: Any,
    names: Sequence[str],
    *,
    evaluator: BoltzPotentialEvaluator | None = None,
    collect_only: bool = False,
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """Build ``boltz_vdw_overlap`` and ``boltz_geom_violation`` CVs for ``tps_cofolding.cvs.model_chemistry``."""
    wanted = tuple(n for n in BOLTZ_POTENTIAL_CV_NAMES if n in set(names))
    unknown = sorted(set(names) - set(BOLTZ_POTENTIAL_CV_NAMES))
    if unknown:
        raise ValueError(
            f"unknown Boltz-2 potential CV names {unknown}; expected {BOLTZ_POTENTIAL_CV_NAMES}",
        )
    if evaluator is None:
        if session is None:
            raise ValueError(f"Boltz-2 potential CVs {list(wanted)} require a live Boltz2Session")
        bundle = getattr(session, "bundle", session)
        heavy_feats = heavy_feats_for_bundle(bundle, getattr(bundle, "network_kwargs", None))
        evaluator = BoltzPotentialEvaluator(heavy_feats, bundle=bundle)

    def _make(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        def _cv(coords: torch.Tensor) -> torch.Tensor:
            single = coords.dim() == 2 or (coords.dim() == 3 and int(coords.shape[0]) == 1)
            if collect_only and not collecting():
                shape = () if single else (int(coords.shape[0]),)
                return torch.full(shape, float("nan"), device=coords.device, dtype=torch.float64)
            vals = evaluator.cached(coords)[name].to(coords.device)
            return vals.reshape(()) if single else vals

        _cv.__name__ = name
        _cv.potential_evaluator = evaluator  # type: ignore[attr-defined]
        return _cv

    return {name: _make(name) for name in wanted}
