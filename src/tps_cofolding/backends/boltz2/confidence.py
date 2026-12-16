"""Boltz-2 confidence head evaluation: live CVs, sparse online scoring, and post-hoc ensemble rescoring."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from tps_cofolding.backends.boltz2.confidence_accel import (
    CachedConfidenceRunner,
    is_boltz_confidence_module,
)

logger = logging.getLogger(__name__)

__all__ = [
    "BOLTZ_CONFIDENCE_CV_NAMES",
    "BOLTZ_PLDDT_ONLY_CV_NAMES",
    "ConfidenceFrameScores",
    "SharedConfidenceBatchEvaluator",
    "SparseConfidenceCollector",
    "atom_plddt_from_confidence_output",
    "build_confidence_network_kwargs",
    "build_sparse_confidence_collector",
    "heavy_feats_for_bundle",
    "project_live_coords_to_heavy",
    "rescore_terminal_ensemble",
    "residue_plddt_from_confidence_output",
    "score_confidence_batch",
    "score_terminal_scalars",
]

BOLTZ_PLDDT_ONLY_CV_NAMES: tuple[str, ...] = (
    "pocket_plddt",
    "ligand_plddt",
    "plddt",
    "mean_plddt",
    "complex_plddt",
    "complex_iplddt",
)

BOLTZ_CONFIDENCE_CV_NAMES: tuple[str, ...] = (
    *BOLTZ_PLDDT_ONLY_CV_NAMES,
    "resolved_fraction",
    "ptm",
    "iptm",
    "ligand_iptm",
    "protein_iptm",
    "confidence_score",
    "complex_pde",
    "complex_ipde",
)

_DEFAULT_CONFIDENCE_CHUNK = 8


@dataclass(frozen=True)
class ConfidenceFrameScores:
    """Per-frame Boltz-2 confidence outputs."""

    atom_plddt: np.ndarray
    residue_plddt: np.ndarray
    mean_plddt: float
    complex_plddt: float
    complex_iplddt: float
    ptm: float
    iptm: float
    ligand_iptm: float
    protein_iptm: float
    confidence_score: float
    complex_pde: float
    complex_ipde: float
    resolved_fraction: float
    clash_count: float
    resolved_prob: np.ndarray | None = None
    pae: np.ndarray | None = None
    pde: np.ndarray | None = None
    chains_ptm: dict[int, float] | None = None
    pair_chains_iptm: dict[int, dict[int, float]] | None = None


def resolve_confidence_chunk_size(explicit: int | None = None) -> int:
    """Resolve max batch size per ``ConfidenceModule`` forward."""
    if explicit is not None:
        val = int(explicit)
        if val < 1:
            raise ValueError(f"confidence_chunk_size must be >= 1; got {val}")
        return val
    raw = os.environ.get("TPS_POCKET_PLDDT_CONFIDENCE_CHUNK", "").strip()
    if raw:
        val = int(raw)
        if val < 1:
            raise ValueError(f"TPS_POCKET_PLDDT_CONFIDENCE_CHUNK must be >= 1; got {val}")
        return val
    return _DEFAULT_CONFIDENCE_CHUNK


def heavy_feats_for_bundle(bundle: Any, network_kwargs: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
    """Return unexpanded heavy-atom ``feats`` for Boltz-2 token-level heads (Confidence/Affinity/Potentials)."""
    heavy_batch = getattr(bundle, "heavy_batch", None) if bundle is not None else None
    if isinstance(heavy_batch, Mapping):
        return heavy_batch
    if network_kwargs is not None and isinstance(network_kwargs.get("feats"), Mapping):
        return network_kwargs["feats"]
    batch = getattr(bundle, "batch", None) if bundle is not None else None
    if isinstance(batch, Mapping):
        return batch
    raise KeyError("could not resolve Boltz-2 heavy-atom feats from bundle or network_kwargs")


def project_live_coords_to_heavy(
    coords: torch.Tensor,
    *,
    bundle: Any | None = None,
    heavy_feats: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """Map live coordinates ``(N_live, 3)`` or ``(B, N_live, 3)`` onto heavy-atom ``(B, N_heavy_pad, 3)``.

    When ``bundle.all_atom_topology`` is active (``boltz_all_atom: true``), extracts heavy atoms via
    ``all_atom_topology.heavy_to_all_index`` in exact Boltz heavy-atom slot order and zero-pads to
    ``heavy_feats['atom_pad_mask'].shape[1]``. When already in heavy-atom mode, slices or pads to
    ``N_heavy_pad``.
    """
    squeeze = coords.dim() == 2
    x = coords.unsqueeze(0) if squeeze else coords
    if x.dim() != 3 or int(x.shape[-1]) != 3:
        raise ValueError(f"expected coords (N, 3) or (B, N, 3); got {tuple(coords.shape)}")

    aa_topo = getattr(bundle, "all_atom_topology", None) if bundle is not None else None
    feats = heavy_feats
    if feats is None and bundle is not None:
        heavy_b = getattr(bundle, "heavy_batch", None)
        if isinstance(heavy_b, Mapping):
            feats = heavy_b
        elif isinstance(getattr(bundle, "batch", None), Mapping):
            feats = bundle.batch

    n_target = (
        int(feats["atom_pad_mask"].shape[1])
        if isinstance(feats, Mapping) and "atom_pad_mask" in feats
        else int(x.shape[1])
    )

    if aa_topo is not None and getattr(aa_topo, "heavy_to_all_index", None) is not None:
        h2a = torch.as_tensor(aa_topo.heavy_to_all_index, dtype=torch.long, device=x.device)
        if int(x.shape[1]) > int(h2a.max().item()) and int(x.shape[1]) != n_target:
            x_heavy = x.index_select(1, h2a)
            if int(x_heavy.shape[1]) < n_target:
                x_heavy = F.pad(x_heavy, (0, 0, 0, n_target - int(x_heavy.shape[1])))
            elif int(x_heavy.shape[1]) > n_target:
                x_heavy = x_heavy[:, :n_target, :]
            return x_heavy

    if int(x.shape[1]) == n_target:
        return x
    if int(x.shape[1]) > n_target:
        return x[:, :n_target, :]
    return F.pad(x, (0, 0, 0, n_target - int(x.shape[1])))


def build_confidence_network_kwargs(
    model: Any,
    feats: Mapping[str, Any],
    *,
    recycling_steps: int = 1,
    feats_perturbation: Any | None = None,
    z_affine_fn: Any | None = None,
    existing_network_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return ``network_kwargs`` with ``s``, ``z``, ``feats`` (heavy-atom), and ``pred_distogram_logits``.

    Reuses ``existing_network_kwargs`` from the session trunk whenever available so no
    duplicate Pairformer recycling pass is executed.
    """
    from tps_cofolding.backends.boltz2.trunk import boltz2_trunk_to_network_kwargs, transfer_inference_batch_to_device

    device = next(model.parameters()).device
    feats_dev = transfer_inference_batch_to_device(dict(feats), device)

    if existing_network_kwargs is not None:
        s_repr = existing_network_kwargs.get("s", existing_network_kwargs.get("s_trunk"))
        z_repr = existing_network_kwargs.get("z", existing_network_kwargs.get("z_trunk"))
        s_inputs = existing_network_kwargs.get("s_inputs")
        pdist = existing_network_kwargs.get("pdistogram")
        pred_logits = existing_network_kwargs.get("pred_distogram_logits")
        if s_repr is not None and z_repr is not None and s_inputs is not None:
            out = dict(existing_network_kwargs)
            out["feats"] = feats_dev
            out["s"] = s_repr
            out["z"] = z_repr
            if pred_logits is None and hasattr(model, "distogram_module"):
                with torch.inference_mode():
                    pdist = model.distogram_module(z_repr)
                    pred_logits = pdist[:, :, :, 0]
            if pdist is not None:
                out["pdistogram"] = pdist
            if pred_logits is not None:
                out["pred_distogram_logits"] = pred_logits
            return out

    _, network_kwargs = boltz2_trunk_to_network_kwargs(
        model,
        feats_dev,
        recycling_steps=int(recycling_steps),
        feats_perturbation=feats_perturbation,
        z_affine_fn=z_affine_fn,
    )
    z = network_kwargs.get("z", network_kwargs.get("z_trunk"))
    if z is None:
        raise KeyError("trunk forward did not produce z/z_trunk for confidence scoring")
    if "pred_distogram_logits" not in network_kwargs and hasattr(model, "distogram_module"):
        with torch.inference_mode():
            pdistogram = model.distogram_module(z)
            network_kwargs["pdistogram"] = pdistogram
            network_kwargs["pred_distogram_logits"] = pdistogram[:, :, :, 0]
    network_kwargs["s"] = network_kwargs.get("s", network_kwargs.get("s_trunk"))
    network_kwargs["z"] = z
    network_kwargs["feats"] = feats_dev
    return network_kwargs


def atom_plddt_from_confidence_output(
    out: Mapping[str, Any],
    feats: Mapping[str, Any],
    *,
    token_level_confidence: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(atom_plddt, token_plddt)`` tensors of shapes ``(B, N_heavy_pad)`` and ``(B, N_tok)``."""
    plddt = out.get("plddt")
    if plddt is None:
        from boltz.model.layers.confidence_utils import compute_aggregated_metric  # noqa: PLC0415

        if "plddt_logits" not in out:
            raise KeyError("confidence output missing plddt and plddt_logits")
        plddt = compute_aggregated_metric(out["plddt_logits"])
    if plddt.dim() == 1:
        plddt = plddt.unsqueeze(0)

    atom_pad = feats["atom_pad_mask"][0].to(device=plddt.device).bool()
    atom_to_tok = feats["atom_to_token"][0].to(device=plddt.device)
    token_idx = atom_to_tok.argmax(dim=-1)

    if token_level_confidence:
        token_plddt = plddt
        atom_plddt = token_plddt[:, token_idx].clone()
        atom_plddt[:, ~atom_pad] = float("nan")
        return atom_plddt, token_plddt

    atom_plddt = plddt.clone()
    atom_plddt[:, ~atom_pad] = float("nan")
    n_tok = int(atom_to_tok.shape[1])
    tok_weights = atom_to_tok.float() * atom_pad.float().unsqueeze(-1)  # (N_atom, N_tok)
    counts = tok_weights.sum(dim=0).clamp(min=1.0)
    safe_atom = torch.nan_to_num(atom_plddt, nan=0.0)
    token_plddt = torch.matmul(safe_atom, tok_weights) / counts.unsqueeze(0)
    empty_tok = tok_weights.sum(dim=0) <= 0
    if bool(empty_tok.any()):
        token_plddt[:, empty_tok] = float("nan")
    return atom_plddt[:, : int(atom_pad.numel())], token_plddt[:, :n_tok]


def residue_plddt_from_confidence_output(
    out: Mapping[str, Any],
    feats: Mapping[str, Any],
    *,
    token_level_confidence: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Map single-frame confidence output to ``(atom_plddt, residue_plddt)`` float32 NumPy vectors."""
    atom_t, tok_t = atom_plddt_from_confidence_output(
        out, feats, token_level_confidence=token_level_confidence,
    )
    return (
        atom_t[0].detach().cpu().numpy().astype(np.float32),
        tok_t[0].detach().cpu().numpy().astype(np.float32),
    )


def _resolved_prob_from_logits(
    resolved_logits: torch.Tensor | None,
    pad_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(resolved_prob, resolved_fraction)`` from 2-class ``resolved_logits``."""
    if resolved_logits is None:
        nan_row = torch.full((1,), float("nan"), dtype=torch.float32, device=pad_mask.device)
        return nan_row.unsqueeze(1), nan_row
    # Boltz 2-bin resolved head: bin 1 is resolved, bin 0 is unresolved -> softmax[..., 1].
    if int(resolved_logits.shape[-1]) == 2:
        probs = torch.softmax(resolved_logits.float(), dim=-1)[..., 1]
    else:
        probs = torch.sigmoid(resolved_logits.float().squeeze(-1))
    mask_f = pad_mask.to(device=probs.device, dtype=probs.dtype)
    if mask_f.dim() == 1:
        mask_f = mask_f.unsqueeze(0)
    frac = (probs * mask_f).sum(dim=-1) / mask_f.sum(dim=-1).clamp(min=1.0)
    return probs, frac


class SharedConfidenceBatchEvaluator:
    """Per-coordinate-batch cached evaluator shared across all active Boltz-2 confidence CVs."""

    def __init__(
        self,
        confidence_module: Any,
        *,
        network_kwargs: Mapping[str, Any],
        bundle: Any | None = None,
        pocket_heavy_idx: np.ndarray | None = None,
        ligand_heavy_idx: np.ndarray | None = None,
        chunk_size: int | None = None,
        autocast_dtype: torch.dtype | str | None = None,
    ) -> None:
        self.cm = confidence_module
        self.bundle = bundle
        self.feats = heavy_feats_for_bundle(bundle, network_kwargs)
        s_inputs = network_kwargs["s_inputs"]
        s_repr = network_kwargs.get("s", network_kwargs.get("s_trunk"))
        z_repr = network_kwargs.get("z", network_kwargs.get("z_trunk"))
        pred_distogram_logits = network_kwargs.get("pred_distogram_logits")
        if s_repr is None or z_repr is None or pred_distogram_logits is None:
            raise KeyError(
                "SharedConfidenceBatchEvaluator requires s_inputs, s/s_trunk, z/z_trunk, and pred_distogram_logits",
            )
        self.s_inputs = s_inputs
        self.s_repr = s_repr
        self.z_repr = z_repr
        self.pred_distogram_logits = pred_distogram_logits
        self.token_level = bool(getattr(confidence_module, "token_level_confidence", True))
        self.chunk_limit = resolve_confidence_chunk_size(chunk_size)
        self.runner = (
            CachedConfidenceRunner(
                confidence_module,
                s_inputs=s_inputs,
                s=s_repr,
                z=z_repr,
                feats=self.feats,
                pred_distogram_logits=pred_distogram_logits,
                autocast_dtype=autocast_dtype,
            )
            if is_boltz_confidence_module(confidence_module)
            else None
        )
        self.pocket_heavy_idx = (
            None
            if pocket_heavy_idx is None or len(pocket_heavy_idx) == 0
            else np.asarray(pocket_heavy_idx, dtype=np.int64)
        )
        if ligand_heavy_idx is not None and len(ligand_heavy_idx) > 0:
            self.ligand_heavy_idx: np.ndarray | None = np.asarray(ligand_heavy_idx, dtype=np.int64)
        else:
            self.ligand_heavy_idx = _infer_ligand_heavy_indices(self.feats)
        self._cache: tuple[tuple[Any, ...], dict[str, torch.Tensor], torch.Tensor] | None = None

    @staticmethod
    def _heads_mode_for_names(names: Sequence[str]) -> str:
        name_set = set(names)
        if name_set <= set(BOLTZ_PLDDT_ONLY_CV_NAMES):
            return "plddt"
        if name_set <= (set(BOLTZ_PLDDT_ONLY_CV_NAMES) | {"resolved_fraction"}):
            return "plddt_resolved"
        return "all"

    def _forward_chunk(self, x_heavy: torch.Tensor, *, heads: str) -> dict[str, torch.Tensor]:
        b_chunk = int(x_heavy.shape[0])
        if self.runner is not None:
            raw = self.runner(x_heavy, heads=heads)
        else:
            dev = next(self.cm.parameters()).device if any(True for _ in self.cm.parameters()) else x_heavy.device
            with torch.inference_mode():
                raw = self.cm(
                    s_inputs=self.s_inputs.detach().to(dev),
                    s=self.s_repr.detach().to(dev),
                    z=self.z_repr.detach().to(dev),
                    x_pred=x_heavy.detach().to(dev, dtype=torch.float32),
                    feats=self.feats,
                    pred_distogram_logits=self.pred_distogram_logits.detach().to(dev),
                    multiplicity=b_chunk,
                )
        atom_plddt, _tok_plddt = atom_plddt_from_confidence_output(
            raw, self.feats, token_level_confidence=self.token_level,
        )
        dev = atom_plddt.device
        atom_pad = self.feats["atom_pad_mask"][0].to(device=dev).bool()
        valid_atoms = atom_plddt[:, atom_pad]
        mean_plddt = valid_atoms.mean(dim=-1) if valid_atoms.shape[1] > 0 else torch.zeros(b_chunk, device=dev)

        cplddt = raw.get("complex_plddt")
        if cplddt is None:
            cplddt = mean_plddt
        ciplddt = raw.get("complex_iplddt")
        if ciplddt is None:
            ciplddt = cplddt

        scalars: dict[str, torch.Tensor] = {
            "plddt": mean_plddt.to(torch.float64),
            "mean_plddt": mean_plddt.to(torch.float64),
            "complex_plddt": cplddt.reshape(b_chunk).to(torch.float64),
            "complex_iplddt": ciplddt.reshape(b_chunk).to(torch.float64),
        }
        if self.pocket_heavy_idx is not None and self.pocket_heavy_idx.size > 0:
            p_idx = torch.as_tensor(self.pocket_heavy_idx, dtype=torch.long, device=dev)
            scalars["pocket_plddt"] = torch.nanmean(atom_plddt[:, p_idx], dim=-1).to(torch.float64)
        else:
            scalars["pocket_plddt"] = mean_plddt.to(torch.float64)

        if self.ligand_heavy_idx is not None and self.ligand_heavy_idx.size > 0:
            l_idx = torch.as_tensor(self.ligand_heavy_idx, dtype=torch.long, device=dev)
            scalars["ligand_plddt"] = torch.nanmean(atom_plddt[:, l_idx], dim=-1).to(torch.float64)
        else:
            scalars["ligand_plddt"] = mean_plddt.to(torch.float64)

        if "resolved_logits" in raw:
            pad_m = self.feats["token_pad_mask"] if self.token_level else self.feats["atom_pad_mask"]
            _, res_frac = _resolved_prob_from_logits(raw["resolved_logits"], pad_m)
            scalars["resolved_fraction"] = res_frac.reshape(b_chunk).to(torch.float64)

        if heads == "all":
            ptm = raw.get("ptm", torch.zeros(b_chunk, device=dev)).reshape(b_chunk).to(torch.float64)
            iptm = raw.get("iptm", torch.zeros(b_chunk, device=dev)).reshape(b_chunk).to(torch.float64)
            lig_iptm = raw.get("ligand_iptm", torch.zeros(b_chunk, device=dev)).reshape(b_chunk).to(torch.float64)
            prot_iptm = raw.get("protein_iptm", torch.zeros(b_chunk, device=dev)).reshape(b_chunk).to(torch.float64)
            cpde = raw.get("complex_pde", torch.zeros(b_chunk, device=dev)).reshape(b_chunk).to(torch.float64)
            cipde = raw.get("complex_ipde", torch.zeros(b_chunk, device=dev)).reshape(b_chunk).to(torch.float64)
            cscore = raw.get("confidence_score")
            if cscore is None:
                eff_tm = torch.where(torch.isclose(iptm, torch.zeros_like(iptm)), ptm, iptm)
                cscore = 0.8 * scalars["complex_plddt"] + 0.2 * eff_tm
            scalars.update(
                {
                    "ptm": ptm,
                    "iptm": iptm,
                    "ligand_iptm": lig_iptm,
                    "protein_iptm": prot_iptm,
                    "complex_pde": cpde,
                    "complex_ipde": cipde,
                    "confidence_score": cscore.reshape(b_chunk).to(torch.float64),
                }
            )
        return scalars

    def evaluate(self, coords: torch.Tensor, *, need: Sequence[str]) -> dict[str, torch.Tensor]:
        """Evaluate requested scalar confidence metrics for ``(N, 3)`` or ``(B, N, 3)``."""
        x_in = coords.unsqueeze(0) if coords.dim() == 2 else coords
        n_batch = int(x_in.shape[0])
        finite = torch.isfinite(x_in.reshape(n_batch, -1)).all(dim=1)
        x_heavy = project_live_coords_to_heavy(x_in, bundle=self.bundle, heavy_feats=self.feats)
        if not bool(finite.all()):
            if not bool(finite.any()):
                return {
                    name: torch.full((n_batch,), float("nan"), dtype=torch.float64, device=coords.device)
                    for name in need
                }
            good = int(torch.nonzero(finite, as_tuple=False)[0].item())
            x_safe = x_heavy.clone()
            x_safe[~finite] = x_heavy[good]
            x_heavy = x_safe

        heads = self._heads_mode_for_names(need)
        parts: list[dict[str, torch.Tensor]] = []
        start = 0
        current = min(self.chunk_limit, n_batch)
        logged_halve = False
        while start < n_batch:
            size = min(current, n_batch - start)
            try:
                parts.append(self._forward_chunk(x_heavy[start : start + size], heads=heads))
                start += size
            except RuntimeError:
                if size <= 1:
                    raise
                current = max(1, size // 2)
                if not logged_halve:
                    logger.warning(
                        "Boltz-2 confidence chunk of %d OOM; retrying with chunk_size=%d",
                        size,
                        current,
                    )
                    logged_halve = True
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        out: dict[str, torch.Tensor] = {}
        for name in need:
            vec = torch.cat([p[name] for p in parts], dim=0).to(device=coords.device, dtype=torch.float64)
            if not bool(finite.all()):
                vec = torch.where(finite.to(vec.device), vec, torch.full_like(vec, float("nan")))
            out[name] = vec
        return out

    def cached(self, coords: torch.Tensor, names: Sequence[str]) -> dict[str, torch.Tensor]:
        """Run at most one confidence forward per distinct coordinate tensor batch (NaN-safe)."""
        ver = None if coords.is_inference() else coords._version
        key = (coords.data_ptr(), ver, tuple(coords.shape), coords.dtype, str(coords.device), tuple(names))
        if not _same_coordinates_nan_safe(self._cache, key, coords):
            self._cache = (key, self.evaluate(coords, need=names), coords.detach().clone())
        return self._cache[1]


def _same_coordinates_nan_safe(
    cache: tuple[tuple[Any, ...], Any, torch.Tensor] | None,
    key: tuple[Any, ...],
    coords: torch.Tensor,
) -> bool:
    """Compare cached coordinates with ``equal_nan=True`` so exploded NaN walkers still hit cache."""
    if cache is None or cache[0] != key:
        return False
    saved = cache[2]
    if torch.equal(coords, saved):
        return True
    fin_c = torch.isfinite(coords)
    fin_s = torch.isfinite(saved)
    return bool(torch.equal(fin_c, fin_s) and torch.equal(coords[fin_c], saved[fin_s]))


def _infer_ligand_heavy_indices(feats: Mapping[str, Any]) -> np.ndarray | None:
    """Infer heavy-atom indices belonging to nonpolymer ligand tokens from Boltz ``feats``."""
    from boltz.data import const  # noqa: PLC0415

    if not all(k in feats for k in ("mol_type", "atom_to_token", "atom_pad_mask")):
        return None
    mol_type = feats["mol_type"][0].detach().cpu()
    a2t = feats["atom_to_token"][0].detach().cpu().float()
    atom_pad = feats["atom_pad_mask"][0].detach().cpu().bool()
    is_lig_tok = (mol_type == const.chain_type_ids["NONPOLYMER"]).float()
    is_lig_atom = (a2t @ is_lig_tok) > 0.5
    idx = torch.nonzero(is_lig_atom & atom_pad, as_tuple=False).reshape(-1).numpy().astype(np.int64)
    return idx if idx.size > 0 else None


def score_confidence_batch(
    model: Any,
    network_kwargs: Mapping[str, Any],
    coords: torch.Tensor,
    *,
    bundle: Any | None = None,
    batch_size: int = 8,
    include_pae: bool = False,
    include_pde: bool = False,
    autocast_dtype: torch.dtype | str | None = None,
) -> list[ConfidenceFrameScores]:
    """Score a batch of coordinates ``(S, N, 3)`` with the Boltz-2 confidence head."""
    if not hasattr(model, "confidence_module"):
        raise AttributeError("Boltz-2 model has no confidence_module; load with confidence_prediction=True")
    cm = model.confidence_module
    feats = heavy_feats_for_bundle(bundle, network_kwargs)
    s_inputs = network_kwargs.get("s_inputs")
    s_repr = network_kwargs.get("s", network_kwargs.get("s_trunk"))
    z_repr = network_kwargs.get("z", network_kwargs.get("z_trunk"))
    pred_distogram_logits = network_kwargs.get("pred_distogram_logits")
    if any(x is None for x in (s_inputs, s_repr, z_repr, pred_distogram_logits)):
        raise KeyError("network_kwargs missing keys required for confidence scoring")
    token_level = bool(getattr(cm, "token_level_confidence", True))

    if coords.dim() == 2:
        coords = coords.unsqueeze(0)
    if coords.dim() != 3:
        raise ValueError(f"coords must be (S, N, 3); got {tuple(coords.shape)}")

    device = next(model.parameters()).device
    x_heavy_all = project_live_coords_to_heavy(coords, bundle=bundle, heavy_feats=feats)
    n_atoms = int(feats["atom_pad_mask"].shape[1])
    atom_pad_bool = feats["atom_pad_mask"][0].detach().to(device=device).bool()
    n_real = int(atom_pad_bool.sum().item())

    runner = (
        CachedConfidenceRunner(
            cm,
            s_inputs=s_inputs,
            s=s_repr,
            z=z_repr,
            feats=feats,
            pred_distogram_logits=pred_distogram_logits,
            autocast_dtype=autocast_dtype,
        )
        if is_boltz_confidence_module(cm)
        else None
    )

    results: list[ConfidenceFrameScores] = []
    step = max(1, int(batch_size))
    for start in range(0, int(x_heavy_all.shape[0]), step):
        chunk = x_heavy_all[start : start + step].to(device=device, dtype=torch.float32)
        if int(chunk.shape[1]) != n_atoms:
            raise ValueError(f"heavy-projected atom count {chunk.shape[1]} != model atom count {n_atoms}")
        b_chunk = int(chunk.shape[0])
        if runner is not None:
            out = runner(chunk, heads="all")
        else:
            with torch.inference_mode():
                out = cm(
                    s_inputs=s_inputs.detach(),
                    s=s_repr.detach(),
                    z=z_repr.detach(),
                    x_pred=chunk,
                    feats=feats,
                    pred_distogram_logits=pred_distogram_logits.detach(),
                    multiplicity=b_chunk,
                )

        atom_plddt_t, tok_plddt_t = atom_plddt_from_confidence_output(
            out, feats, token_level_confidence=token_level,
        )
        atom_plddt_np = atom_plddt_t.detach().cpu().numpy().astype(np.float32)
        tok_plddt_np = tok_plddt_t.detach().cpu().numpy().astype(np.float32)

        pad_m = feats["token_pad_mask"] if token_level else feats["atom_pad_mask"]
        res_prob_t, res_frac_t = _resolved_prob_from_logits(out.get("resolved_logits"), pad_m)
        res_prob_np = res_prob_t.detach().cpu().numpy().astype(np.float32)
        res_frac_np = res_frac_t.detach().cpu().numpy().astype(np.float64)

        def _vec(key: str) -> np.ndarray:
            t = out.get(key)
            if t is None:
                return np.zeros(b_chunk, dtype=np.float64)
            return t.detach().reshape(b_chunk).cpu().numpy().astype(np.float64)

        ptm_np = _vec("ptm")
        iptm_np = _vec("iptm")
        lig_iptm_np = _vec("ligand_iptm")
        prot_iptm_np = _vec("protein_iptm")
        cplddt_np = _vec("complex_plddt")
        ciplddt_np = _vec("complex_iplddt")
        cpde_np = _vec("complex_pde")
        cipde_np = _vec("complex_ipde")
        if "confidence_score" in out:
            cscore_np = _vec("confidence_score")
        else:
            eff_tm = np.where(np.isclose(iptm_np, 0.0), ptm_np, iptm_np)
            cscore_np = 0.8 * cplddt_np + 0.2 * eff_tm

        pae_np = (
            out["pae"].detach().cpu().numpy().astype(np.float32)
            if include_pae and "pae" in out
            else None
        )
        pde_np = (
            out["pde"].detach().cpu().numpy().astype(np.float32)
            if include_pde and "pde" in out
            else None
        )
        raw_pairs = out.get("pair_chains_iptm")

        if n_real < 2:
            cc_batch = np.zeros(b_chunk, dtype=np.float32)
        else:
            with torch.inference_mode():
                real_chunk = chunk[:, atom_pad_bool, :]
                dists_cc = torch.cdist(real_chunk, real_chunk)
                idx_cc = torch.arange(n_real, device=device)
                sep_ok = (idx_cc.unsqueeze(1) - idx_cc.unsqueeze(0)).abs() >= 3
                cc_batch = (
                    (((dists_cc < 3.0) & sep_ok.unsqueeze(0)).sum(dim=(-2, -1)) // 2)
                    .to(dtype=torch.float32)
                    .cpu()
                    .numpy()
                )

        for i in range(b_chunk):
            valid_a = atom_plddt_np[i][np.isfinite(atom_plddt_np[i])]
            mean_p = float(valid_a.mean()) if valid_a.size else float("nan")
            chains_ptm_i: dict[int, float] | None = None
            pair_iptm_i: dict[int, dict[int, float]] | None = None
            if isinstance(raw_pairs, Mapping):
                chains_ptm_i = {
                    int(c1): float(raw_pairs[c1][c1][i].detach().cpu().item())
                    for c1 in raw_pairs
                    if c1 in raw_pairs[c1]
                }
                pair_iptm_i = {
                    int(c1): {
                        int(c2): float(raw_pairs[c1][c2][i].detach().cpu().item())
                        for c2 in raw_pairs[c1]
                    }
                    for c1 in raw_pairs
                }
            results.append(
                ConfidenceFrameScores(
                    atom_plddt=atom_plddt_np[i],
                    residue_plddt=tok_plddt_np[i],
                    mean_plddt=mean_p,
                    complex_plddt=float(cplddt_np[i]),
                    complex_iplddt=float(ciplddt_np[i]),
                    ptm=float(ptm_np[i]),
                    iptm=float(iptm_np[i]),
                    ligand_iptm=float(lig_iptm_np[i]),
                    protein_iptm=float(prot_iptm_np[i]),
                    confidence_score=float(cscore_np[i]),
                    complex_pde=float(cpde_np[i]),
                    complex_ipde=float(cipde_np[i]),
                    resolved_fraction=float(res_frac_np[i]),
                    clash_count=float(cc_batch[i]),
                    resolved_prob=res_prob_np[i] if res_prob_np.shape[0] > i else None,
                    pae=None if pae_np is None else pae_np[i],
                    pde=None if pde_np is None else pde_np[i],
                    chains_ptm=chains_ptm_i,
                    pair_chains_iptm=pair_iptm_i,
                )
            )
    return results


def score_terminal_scalars(
    model: Any,
    network_kwargs: Mapping[str, Any],
    terminal: torch.Tensor,
    *,
    bundle: Any | None = None,
) -> dict[str, float]:
    """Return scalar confidence and clash diagnostics for one terminal frame."""
    t = terminal.unsqueeze(0) if terminal.dim() == 2 else terminal
    s = score_confidence_batch(model, network_kwargs, t, bundle=bundle, batch_size=1)[0]
    return {
        "mean_plddt": s.mean_plddt,
        "complex_plddt": s.complex_plddt,
        "complex_iplddt": s.complex_iplddt,
        "ptm": s.ptm,
        "iptm": s.iptm,
        "ligand_iptm": s.ligand_iptm,
        "protein_iptm": s.protein_iptm,
        "confidence_score": s.confidence_score,
        "complex_pde": s.complex_pde,
        "complex_ipde": s.complex_ipde,
        "resolved_fraction": s.resolved_fraction,
        "clash_count": s.clash_count,
    }


@dataclass
class SparseConfidenceCollector:
    """Evaluate Boltz-2 confidence every ``interval`` collected replica-0 terminals."""

    model: Any
    network_kwargs: dict[str, Any]
    interval: int
    bundle: Any | None = None
    _counter: int = 0
    _evaluator: SharedConfidenceBatchEvaluator | None = None

    def maybe_score(self, terminal: torch.Tensor) -> dict[str, float] | None:
        if int(self.interval) <= 0:
            return None
        self._counter += 1
        if self._counter % int(self.interval) != 0:
            return None
        if self._evaluator is None:
            self._evaluator = SharedConfidenceBatchEvaluator(
                self.model.confidence_module,
                network_kwargs=self.network_kwargs,
                bundle=self.bundle,
                chunk_size=1,
            )
        t = terminal.unsqueeze(0) if terminal.dim() == 2 else terminal
        vals = self._evaluator.evaluate(
            t,
            need=("mean_plddt", "complex_plddt", "iptm", "ligand_iptm", "confidence_score"),
        )
        return {k: float(v[0].detach().cpu().item()) for k, v in vals.items()}


def build_sparse_confidence_collector(
    session: Any,
    *,
    interval: int,
    recycling_steps: int | None = None,
) -> SparseConfidenceCollector | None:
    """Build a :class:`SparseConfidenceCollector` from a :class:`Boltz2Session` when ``interval > 0``."""
    if int(interval) <= 0 or session is None:
        return None
    bundle = getattr(session, "bundle", None)
    if bundle is None:
        return None
    model = getattr(bundle, "model", None)
    if model is None or not hasattr(model, "confidence_module"):
        logger.warning("sparse confidence skipped: model has no confidence_module")
        return None
    heavy_feats = heavy_feats_for_bundle(bundle, getattr(bundle, "network_kwargs", None))
    steps = int(recycling_steps if recycling_steps is not None else getattr(session, "recycling_steps", 1))
    network_kwargs = build_confidence_network_kwargs(
        model,
        heavy_feats,
        recycling_steps=steps,
        existing_network_kwargs=getattr(bundle, "network_kwargs", None),
    )
    return SparseConfidenceCollector(
        model=model,
        network_kwargs=network_kwargs,
        interval=int(interval),
        bundle=bundle,
    )


def rescore_terminal_ensemble(
    ensemble_npz: Path,
    output_npz: Path,
    *,
    model: Any,
    network_kwargs: Mapping[str, Any],
    bundle: Any | None = None,
    batch_size: int = 8,
    max_frames: int | None = None,
    stride: int = 1,
    include_pae: bool = False,
    include_pde: bool = False,
    autocast_dtype: torch.dtype | str | None = None,
) -> Path:
    """Score ``tps_terminal_ensemble.npz`` (or ``walkers.npz``) and write a compressed confidence archive."""
    data = np.load(ensemble_npz, allow_pickle=False)
    coords = np.asarray(data["coords"], dtype=np.float32)
    weights = np.asarray(data["weights"], dtype=np.float64) if "weights" in data else None
    if max_frames is not None:
        coords = coords[: int(max_frames)]
        if weights is not None:
            weights = weights[: int(max_frames)]
    if int(stride) > 1:
        coords = coords[:: int(stride)]
        if weights is not None:
            weights = weights[:: int(stride)]

    scores = score_confidence_batch(
        model,
        network_kwargs,
        torch.from_numpy(coords),
        bundle=bundle,
        batch_size=int(batch_size),
        include_pae=include_pae,
        include_pde=include_pde,
        autocast_dtype=autocast_dtype,
    )
    output_npz = Path(output_npz)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    if not scores:
        np.savez_compressed(
            output_npz,
            plddt=np.zeros((0, 0), dtype=np.float32),
            residue_plddt=np.zeros((0, 0), dtype=np.float32),
            mean_plddt=np.zeros(0, dtype=np.float32),
            complex_plddt=np.zeros(0, dtype=np.float32),
            complex_iplddt=np.zeros(0, dtype=np.float32),
            ptm=np.zeros(0, dtype=np.float32),
            iptm=np.zeros(0, dtype=np.float32),
            ligand_iptm=np.zeros(0, dtype=np.float32),
            protein_iptm=np.zeros(0, dtype=np.float32),
            confidence_score=np.zeros(0, dtype=np.float32),
            complex_pde=np.zeros(0, dtype=np.float32),
            complex_ipde=np.zeros(0, dtype=np.float32),
            resolved_fraction=np.zeros(0, dtype=np.float32),
            clash_count=np.zeros(0, dtype=np.float32),
        )
        return output_npz

    payload: dict[str, Any] = {
        "plddt": np.stack([s.atom_plddt for s in scores], axis=0),
        "residue_plddt": np.stack([s.residue_plddt for s in scores], axis=0),
        "mean_plddt": np.asarray([s.mean_plddt for s in scores], dtype=np.float32),
        "complex_plddt": np.asarray([s.complex_plddt for s in scores], dtype=np.float32),
        "complex_iplddt": np.asarray([s.complex_iplddt for s in scores], dtype=np.float32),
        "ptm": np.asarray([s.ptm for s in scores], dtype=np.float32),
        "iptm": np.asarray([s.iptm for s in scores], dtype=np.float32),
        "ligand_iptm": np.asarray([s.ligand_iptm for s in scores], dtype=np.float32),
        "protein_iptm": np.asarray([s.protein_iptm for s in scores], dtype=np.float32),
        "confidence_score": np.asarray([s.confidence_score for s in scores], dtype=np.float32),
        "complex_pde": np.asarray([s.complex_pde for s in scores], dtype=np.float32),
        "complex_ipde": np.asarray([s.complex_ipde for s in scores], dtype=np.float32),
        "resolved_fraction": np.asarray([s.resolved_fraction for s in scores], dtype=np.float32),
        "clash_count": np.asarray([s.clash_count for s in scores], dtype=np.float32),
    }
    if all(s.resolved_prob is not None for s in scores):
        payload["resolved_prob"] = np.stack([s.resolved_prob for s in scores], axis=0)  # type: ignore[misc]
    if include_pae and all(s.pae is not None for s in scores):
        payload["pae"] = np.stack([s.pae for s in scores], axis=0)  # type: ignore[misc]
    if include_pde and all(s.pde is not None for s in scores):
        payload["pde"] = np.stack([s.pde for s in scores], axis=0)  # type: ignore[misc]
    if weights is not None and weights.size == len(scores):
        w_sum = float(np.sum(weights))
        if w_sum > 0.0:
            payload["weights"] = (weights / w_sum).astype(np.float64)
    np.savez_compressed(output_npz, **payload)
    return output_npz
