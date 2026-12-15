"""Where an aminoacyl-tRNA sits on its protein, against a crystal complex (EF-Tu·GTP·Phe-tRNA, PDB 1TTT).

``trna_rmsd_xtal``
    RMSD (Å) of the tRNA phosphorus atoms after a Kabsch fit of the protein Cα onto the crystal: where the whole
    tRNA lies relative to the protein.
``acceptor_rmsd_xtal``
    The same for the acceptor end: the heavy atoms of the 3'-terminal nucleotides and of the esterified amino acid,
    the part that docks between EF-Tu's domains I and II.

The reference (:class:`TrnaReference`) holds the live slots of the three atom sets and their crystal coordinates,
mapped by sequence alignment (``reproduce/prepare/eftu_refs.py``); unresolved atoms are left out. Evaluation is
batched over walkers, as in :mod:`tps_cofolding.cvs.crystal_pose`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

__all__ = [
    "TRNA_CV_NAMES",
    "TrnaPoseEvaluator",
    "TrnaReference",
    "load_trna_reference",
    "make_trna_cv_functions",
    "save_trna_reference",
]

TRNA_CV_NAMES = ("trna_rmsd_xtal", "acceptor_rmsd_xtal")
_FIELDS = ("align_idx", "align_ref", "trna_idx", "trna_ref", "acc_idx", "acc_ref")


@dataclass(frozen=True)
class TrnaReference:
    """Crystal tRNA complex on live slots: ``align`` (protein Cα, the superposition), ``trna`` (P atoms),
    ``acc`` (acceptor-end heavy atoms); ``*_idx`` are live slots and ``*_ref`` their crystal coordinates (Å)."""

    align_idx: np.ndarray
    align_ref: np.ndarray
    trna_idx: np.ndarray
    trna_ref: np.ndarray
    acc_idx: np.ndarray
    acc_ref: np.ndarray
    n_live: int


def save_trna_reference(path: str | Path, ref: TrnaReference, **meta: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.asarray(getattr(ref, k)) for k in _FIELDS}, n_live=np.asarray(ref.n_live),
                        meta=np.asarray(repr(meta)))
    return out


def load_trna_reference(path: str | Path) -> TrnaReference:
    z = np.load(Path(path), allow_pickle=False)
    return TrnaReference(**{k: z[k] for k in _FIELDS}, n_live=int(z["n_live"]))


class TrnaPoseEvaluator:
    """Batched tRNA and acceptor-end RMSD for ``(B, N, 3)`` walkers (or one ``(N, 3)`` structure)."""

    def __init__(self, ref: TrnaReference, *, device: torch.device | str) -> None:
        from tps_cofolding.cvs.sucos.pocket import _weighted_kabsch  # noqa: PLC0415

        self._kabsch = _weighted_kabsch
        dev = torch.device(device)
        f64 = torch.float64
        self.device = dev
        self.idx = {k: torch.as_tensor(getattr(ref, f"{k}_idx"), device=dev) for k in ("align", "trna", "acc")}
        self.ref = {k: torch.as_tensor(getattr(ref, f"{k}_ref"), device=dev, dtype=f64) for k in ("align", "trna", "acc")}
        self._w = torch.ones(ref.align_idx.shape[0], device=dev, dtype=f64)
        self._cache: tuple[tuple[Any, ...], dict[str, torch.Tensor], torch.Tensor] | None = None

    def evaluate(self, coords: torch.Tensor, *, need: Sequence[str] = TRNA_CV_NAMES) -> dict[str, torch.Tensor]:
        x = coords if coords.dim() == 3 else coords.unsqueeze(0)
        x = x.to(device=self.device, dtype=torch.float64)
        finite = torch.isfinite(x).flatten(1).all(-1)
        x = torch.where(finite.view(-1, 1, 1), x, torch.zeros_like(x))
        nan = torch.full(finite.shape, float("nan"), device=self.device, dtype=torch.float64)
        mobile = x[:, self.idx["align"]]
        rot, c_m, c_t = self._kabsch(mobile, self.ref["align"].expand_as(mobile), self._w.expand(mobile.shape[:-1]))
        out: dict[str, torch.Tensor] = {}
        for name, key in (("trna_rmsd_xtal", "trna"), ("acceptor_rmsd_xtal", "acc")):
            if name not in need:
                continue
            placed = (x[:, self.idx[key]] - c_m) @ rot.transpose(-1, -2) + c_t
            rmsd = torch.sqrt((placed - self.ref[key]).square().sum(-1).mean(-1) + 1e-12)
            out[name] = torch.where(finite, rmsd, nan)
        return out

    def cached(self, coords: torch.Tensor, names: Sequence[str]) -> dict[str, torch.Tensor]:
        from tps_cofolding.cvs.crystal_pose import _same_coordinates  # noqa: PLC0415

        ver = None if coords.is_inference() else coords._version
        key = (coords.data_ptr(), ver, tuple(coords.shape), coords.dtype,
               str(coords.device), coords.requires_grad, tuple(names))
        if coords.requires_grad:
            return self.evaluate(coords, need=names)
        if not _same_coordinates(self._cache, key, coords):
            self._cache = (key, self.evaluate(coords, need=names), coords.detach().clone())
        return self._cache[1]


def make_trna_cv_functions(
    evaluator: TrnaPoseEvaluator,
    names: Sequence[str],
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """One callable per requested name, sharing ``evaluator``."""
    unknown = sorted(set(names) - set(TRNA_CV_NAMES))
    if unknown:
        raise ValueError(f"unknown tRNA-pose CV names {unknown}; expected {TRNA_CV_NAMES}")
    wanted = tuple(n for n in TRNA_CV_NAMES if n in set(names))

    def _make(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        def _cv(coords: torch.Tensor) -> torch.Tensor:
            vals = evaluator.cached(coords, wanted)[name].to(device=coords.device)
            if coords.requires_grad:
                vals = vals.to(coords.dtype)
            return vals[0] if coords.dim() == 2 else vals

        _cv.__name__ = name
        return _cv

    return {name: _make(name) for name in wanted}
