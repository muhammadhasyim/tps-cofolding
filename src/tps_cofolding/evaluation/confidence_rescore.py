"""Post-hoc Boltz confidence rescoring for terminal ensembles."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from tps_cofolding.backends.boltz.cv_geometric import clash_count
from tps_cofolding.backends.boltz.snapshot import BoltzSnapshot

logger = logging.getLogger(__name__)

__all__ = [
    "ConfidenceFrameScores",
    "SparseConfidenceCollector",
    "build_confidence_network_kwargs",
    "build_sparse_confidence_collector",
    "residue_plddt_from_confidence_output",
    "score_confidence_batch",
    "score_terminal_scalars",
    "rescore_terminal_ensemble",
]


@dataclass(frozen=True)
class ConfidenceFrameScores:
    """Per-frame Boltz confidence outputs."""

    atom_plddt: np.ndarray
    residue_plddt: np.ndarray
    mean_plddt: float
    iptm: float
    ligand_iptm: float
    complex_plddt: float
    clash_count: float


def build_confidence_network_kwargs(
    model: Any,
    feats: Mapping[str, Any],
    *,
    recycling_steps: int = 1,
    feats_perturbation: Any | None = None,
    z_affine_fn: Any | None = None,
) -> dict[str, Any]:
    """Run the Boltz trunk (+ distogram) and return kwargs for the confidence module."""
    from tps_cofolding.backends.boltz.boltz2_trunk import boltz2_trunk_to_network_kwargs

    _, network_kwargs = boltz2_trunk_to_network_kwargs(
        model,
        dict(feats),
        recycling_steps=int(recycling_steps),
        feats_perturbation=feats_perturbation,
        z_affine_fn=z_affine_fn,
    )
    z = network_kwargs.get("z", network_kwargs.get("z_trunk"))
    if z is None:
        raise KeyError("trunk forward did not produce z/z_trunk for confidence rescoring")
    if hasattr(model, "distogram_module"):
        pdistogram = model.distogram_module(z)
        network_kwargs["pred_distogram_logits"] = pdistogram[:, :, :, 0]
    network_kwargs["s"] = network_kwargs.get("s", network_kwargs.get("s_trunk"))
    network_kwargs["z"] = z
    return network_kwargs


def residue_plddt_from_confidence_output(
    out: Mapping[str, Any],
    feats: Mapping[str, Any],
    *,
    token_level_confidence: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Map confidence-module outputs to atom- and residue-level pLDDT vectors."""
    from boltz.model.layers.confidence_utils import compute_aggregated_metric

    plddt_logits = out.get("plddt_logits")
    if plddt_logits is None and "plddt" in out:
        atom_plddt_t = out["plddt"]
        if atom_plddt_t.dim() == 1:
            atom_plddt_t = atom_plddt_t.unsqueeze(0)
        atom_plddt = atom_plddt_t[0].detach().cpu().numpy().astype(np.float32)
        return atom_plddt, atom_plddt.copy()

    if plddt_logits is None:
        raise KeyError("confidence output missing plddt / plddt_logits")

    if token_level_confidence:
        token_plddt = compute_aggregated_metric(plddt_logits)[0].detach().cpu().numpy()
        residue_plddt = token_plddt.astype(np.float32)
        atom_pad = feats["atom_pad_mask"][0].detach().cpu().numpy().astype(bool)
        atom_to_token = feats["atom_to_token"][0].detach().cpu().numpy()
        token_idx = atom_to_token.argmax(axis=-1)
        atom_plddt = residue_plddt[token_idx].astype(np.float32)
        atom_plddt[~atom_pad] = np.nan
        return atom_plddt, residue_plddt

    atom_plddt = compute_aggregated_metric(plddt_logits)[0].detach().cpu().numpy().astype(
        np.float32,
    )
    atom_pad = feats["atom_pad_mask"][0].detach().cpu().numpy().astype(bool)
    atom_to_token = feats["atom_to_token"][0].detach().cpu().numpy()
    token_idx = atom_to_token.argmax(axis=-1)
    residue_plddt = np.full(int(token_idx.max()) + 1, np.nan, dtype=np.float32)
    for token_id in np.unique(token_idx[atom_pad]):
        mask = atom_pad & (token_idx == token_id)
        if mask.any():
            residue_plddt[int(token_id)] = float(np.nanmean(atom_plddt[mask]))
    return atom_plddt, residue_plddt


def score_confidence_batch(
    model: Any,
    network_kwargs: Mapping[str, Any],
    coords: torch.Tensor,
    *,
    batch_size: int = 8,
) -> list[ConfidenceFrameScores]:
    """Score a batch of terminal coordinates with the Boltz confidence module."""
    if not hasattr(model, "confidence_module"):
        raise AttributeError(
            "Boltz model has no confidence_module; load with confidence_prediction=True",
        )
    confidence_module = model.confidence_module
    feats = network_kwargs["feats"]
    s_inputs = network_kwargs.get("s_inputs")
    s_repr = network_kwargs.get("s", network_kwargs.get("s_trunk"))
    z_repr = network_kwargs.get("z", network_kwargs.get("z_trunk"))
    pred_distogram_logits = network_kwargs.get("pred_distogram_logits")
    if any(x is None for x in (s_inputs, s_repr, z_repr, pred_distogram_logits)):
        raise KeyError("network kwargs missing keys required for confidence scoring")
    token_level = bool(getattr(confidence_module, "token_level_confidence", True))

    if coords.dim() != 3:
        raise ValueError(f"coords must be (S,N,3); got {coords.shape}")
    device = next(model.parameters()).device
    results: list[ConfidenceFrameScores] = []
    pad_mask = feats["atom_pad_mask"].float()
    n_atoms = int(pad_mask.shape[1])

    from tps_cofolding.backends.boltz.confidence_accel import (
        CachedConfidenceRunner,
        is_boltz_confidence_module,
    )

    cached_runner = (
        CachedConfidenceRunner(
            confidence_module,
            s_inputs=s_inputs,
            s=s_repr,
            z=z_repr,
            feats=feats,
            pred_distogram_logits=pred_distogram_logits,
        )
        if is_boltz_confidence_module(confidence_module)
        else None
    )
    atom_pad_np = feats["atom_pad_mask"][0].detach().cpu().numpy().astype(bool)
    atom_to_token_np = feats["atom_to_token"][0].detach().cpu().numpy()
    token_idx_np = atom_to_token_np.argmax(axis=-1)
    n_res_tokens = int(token_idx_np.max()) + 1 if token_idx_np.size else 0

    for start in range(0, coords.shape[0], int(batch_size)):
        chunk = coords[start : start + batch_size].to(device=device, dtype=torch.float32)
        if chunk.shape[1] != n_atoms:
            raise ValueError(
                f"ensemble atom count {chunk.shape[1]} != model atom count {n_atoms}",
            )
        b_chunk = int(chunk.shape[0])
        if cached_runner is not None:
            out = cached_runner(chunk, heads="all")
        else:
            with torch.inference_mode():
                out = confidence_module(
                    s_inputs=s_inputs.detach(),
                    s=s_repr.detach(),
                    z=z_repr.detach(),
                    x_pred=chunk,
                    feats=feats,
                    pred_distogram_logits=pred_distogram_logits.detach(),
                    multiplicity=b_chunk,
                )

        # Extract per-frame pLDDT arrays in one batched host transfer.
        plddt_t = out.get("plddt")
        if plddt_t is None:
            from boltz.model.layers.confidence_utils import compute_aggregated_metric

            plddt_t = compute_aggregated_metric(out["plddt_logits"])
        if plddt_t.dim() == 1:
            plddt_t = plddt_t.unsqueeze(0)
        plddt_np = plddt_t.detach().cpu().numpy().astype(np.float32)

        iptm_np = out.get("iptm", torch.zeros(b_chunk, device=device)).detach().cpu().numpy()
        lig_iptm_np = out.get("ligand_iptm", torch.zeros(b_chunk, device=device)).detach().cpu().numpy()
        cplddt_np = out.get("complex_plddt", torch.zeros(b_chunk, device=device)).detach().cpu().numpy()
        if n_atoms < 2:
            cc_batch = np.zeros(b_chunk, dtype=np.float32)
        else:
            with torch.inference_mode():
                dists_cc = torch.cdist(chunk, chunk)
                idx_cc = torch.arange(n_atoms, device=device)
                sep_ok = (idx_cc.unsqueeze(1) - idx_cc.unsqueeze(0)).abs() >= 3
                cc_batch = (
                    (((dists_cc < 3.0) & sep_ok.unsqueeze(0)).sum(dim=(-2, -1)) // 2)
                    .to(dtype=torch.float32)
                    .cpu()
                    .numpy()
                )

        for frame_idx in range(b_chunk):
            if token_level and out.get("plddt_logits") is not None:
                residue_plddt = plddt_np[frame_idx]
                atom_plddt = residue_plddt[token_idx_np].astype(np.float32)
                atom_plddt[~atom_pad_np] = np.nan
            elif out.get("plddt_logits") is not None:
                atom_plddt = plddt_np[frame_idx]
                residue_plddt = np.full(n_res_tokens, np.nan, dtype=np.float32)
                for tid in np.unique(token_idx_np[atom_pad_np]):
                    mask_t = atom_pad_np & (token_idx_np == tid)
                    if mask_t.any():
                        residue_plddt[int(tid)] = float(np.nanmean(atom_plddt[mask_t]))
            else:
                atom_plddt = plddt_np[frame_idx]
                residue_plddt = atom_plddt.copy()

            valid = atom_plddt[np.isfinite(atom_plddt)]
            mean_plddt = float(valid.mean()) if valid.size else float("nan")
            results.append(
                ConfidenceFrameScores(
                    atom_plddt=atom_plddt,
                    residue_plddt=residue_plddt,
                    mean_plddt=mean_plddt,
                    iptm=float(iptm_np[frame_idx]),
                    ligand_iptm=float(lig_iptm_np[frame_idx]),
                    complex_plddt=float(cplddt_np[frame_idx]),
                    clash_count=float(cc_batch[frame_idx]),
                ),
            )
    return results


def score_terminal_scalars(
    model: Any,
    network_kwargs: Mapping[str, Any],
    terminal: torch.Tensor,
) -> dict[str, float]:
    """Return sparse scalar confidence/clash diagnostics for one terminal frame."""
    if terminal.dim() == 2:
        terminal = terminal.unsqueeze(0)
    scores = score_confidence_batch(model, network_kwargs, terminal, batch_size=1)[0]
    return {
        "mean_plddt": scores.mean_plddt,
        "ligand_iptm": scores.ligand_iptm,
        "clash_count": scores.clash_count,
    }


@dataclass
class SparseConfidenceCollector:
    """Run Boltz confidence every ``interval`` collected replica-0 terminals."""

    model: Any
    network_kwargs: dict[str, Any]
    interval: int
    _counter: int = 0

    def maybe_score(self, terminal: torch.Tensor) -> dict[str, float] | None:
        if int(self.interval) <= 0:
            return None
        self._counter += 1
        if self._counter % int(self.interval) != 0:
            return None
        return score_terminal_scalars(self.model, self.network_kwargs, terminal)


def build_sparse_confidence_collector(
    session: Any,
    *,
    interval: int,
    recycling_steps: int | None = None,
) -> SparseConfidenceCollector | None:
    """Build a collector from a :class:`BoltzEvalSession` when interval > 0."""
    if int(interval) <= 0:
        return None
    bundle = getattr(session, "bundle", None)
    if bundle is None:
        return None
    model = getattr(bundle, "model", None)
    batch = getattr(bundle, "batch", None)
    if model is None or batch is None:
        return None
    if not hasattr(model, "confidence_module"):
        logger.warning("sparse confidence skipped: model has no confidence_module")
        return None
    steps = int(recycling_steps if recycling_steps is not None else getattr(session, "recycling_steps", 1))
    network_kwargs = build_confidence_network_kwargs(model, batch, recycling_steps=steps)
    return SparseConfidenceCollector(model=model, network_kwargs=network_kwargs, interval=int(interval))


def rescore_terminal_ensemble(
    ensemble_npz: Path,
    output_npz: Path,
    *,
    model: Any,
    network_kwargs: Mapping[str, Any],
    batch_size: int = 8,
    max_frames: int | None = None,
    stride: int = 1,
) -> Path:
    """Write ``confidence_{model}_{target}.npz``-style arrays next to an ensemble."""
    data = np.load(ensemble_npz)
    coords = np.asarray(data["coords"], dtype=np.float32)
    if max_frames is not None:
        coords = coords[: int(max_frames)]
    if int(stride) > 1:
        coords = coords[:: int(stride)]
    if coords.size == 0:
        raise ValueError(f"empty coords in {ensemble_npz}")

    scores = score_confidence_batch(
        model,
        network_kwargs,
        torch.as_tensor(coords),
        batch_size=batch_size,
    )
    n_frames = len(scores)
    n_atoms = scores[0].atom_plddt.shape[0]
    n_res = scores[0].residue_plddt.shape[0]
    payload = {
        "plddt": np.stack([s.atom_plddt for s in scores], axis=0).astype(np.float32),
        "residue_plddt": np.stack([s.residue_plddt for s in scores], axis=0).astype(
            np.float32,
        ),
        "mean_plddt": np.asarray([s.mean_plddt for s in scores], dtype=np.float32),
        "iptm": np.asarray([s.iptm for s in scores], dtype=np.float32),
        "ligand_iptm": np.asarray([s.ligand_iptm for s in scores], dtype=np.float32),
        "complex_plddt": np.asarray([s.complex_plddt for s in scores], dtype=np.float32),
        "clash_count": np.asarray([s.clash_count for s in scores], dtype=np.float32),
        "n_frames": np.int64(n_frames),
        "n_atoms": np.int64(n_atoms),
        "n_residues": np.int64(n_res),
        "source_ensemble": np.array(str(ensemble_npz)),
        "stride": np.int64(stride),
    }
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(output_npz)
    return output_npz
