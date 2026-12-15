"""The paper's exact Runs N' Poses score as sampler CVs.

Names (:data:`PAPER_SUCOS_CV_NAMES`): ``sucos_shape_pocket_qcov`` (the paper's headline,
``max_k pocket_qcov_k * sucos_shape_k``), ``sucos_protein_pocket_qcov``, ``sucos_shape``,
``sucos_protein``, ``pocket_qcov`` (each ``max_k``) and ``sucos_ref`` (the headline's ``k``).

Two backends give the same numbers: ``torch`` runs the exact ports (no RDKit; the default) and
``rdkit`` runs the paper's RDKit calls in a CPU process pool (:class:`~.exact_cpu.ExactSucosRDKit`).
Values are forward-only; the sampler reads them in the Metropolis acceptance and OPES deposits.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from tps_cofolding.cvs.live_atoms import LiveAtomTable
from tps_cofolding.cvs.sucos.rdkit_exact.exact_cpu import (
    EXACT_PAIR_NAMES,
    EXACT_SUCOS_NAMES,
    POCKET_CUTOFF,
    ExactSucosRDKit,
    kabsch,
    live_residues,
)
from tps_cofolding.cvs.sucos.rdkit_exact.mol_prep import MolStatic

__all__ = ["PAPER_SUCOS_CV_NAMES", "BundleGeometry", "PaperSucosEvaluator", "make_paper_sucos_cv_functions"]

PAPER_SUCOS_CV_NAMES = EXACT_SUCOS_NAMES


@dataclass
class _Ref:
    id: str
    static: MolStatic
    xyz: np.ndarray  # (n, 3) memorised pose, CCD atom order
    covered: np.ndarray  # (n_res,) bool
    frame_res: np.ndarray  # (P,) live residue indices with a CA slot
    frame_ref_ca: np.ndarray  # (P, 3)


class BundleGeometry:
    """How a (version >= 2) bundle maps onto one live layout: ligand slots, residues, coverage, pocket frames."""

    def __init__(self, bundle: dict[str, Any], table: LiveAtomTable) -> None:
        from tps_cofolding.cvs.sucos.reference import require_rdkit_blocks  # noqa: PLC0415

        require_rdkit_blocks(bundle)
        qdef = bundle["query_ligand"]
        lig_mask = table.is_ligand & (table.res_name == qdef["code"])
        slot_by_name = {str(table.atom_name[i]): int(i) for i in np.flatnonzero(lig_mask)}
        missing = [n for n in qdef["atom_names"] if n not in slot_by_name]
        if missing:
            raise ValueError(f"query ligand {qdef['code']} atoms {missing[:8]} are not in the live layout")
        self.lig_idx = np.asarray([slot_by_name[n] for n in qdef["atom_names"]], dtype=np.int64)
        self.query_static = MolStatic.from_json(qdef["static"])
        self.res_keys, res_slots, self.ca_slot = live_residues(table)
        key_to_res = {k: i for i, k in enumerate(self.res_keys)}
        width = max(len(s) for s in res_slots)
        self.res_atom_idx = np.full((len(self.res_keys), width), -1, dtype=np.int64)
        for k, s in enumerate(res_slots):
            self.res_atom_idx[k, : len(s)] = s
        self.refs: list[_Ref] = []
        for r in bundle["references"]:
            covered = np.zeros(len(self.res_keys), dtype=bool)
            for key in r["covered_query_residues"]:
                k = key_to_res.get((str(key[0]), int(key[1])))
                if k is not None:
                    covered[k] = True
            frame_res, frame_ca = [], []
            for key, ca in r["frame_pairs"]:
                k = key_to_res.get((str(key[0]), int(key[1])))
                if k is None or self.ca_slot[k] < 0:
                    continue
                frame_res.append(k)
                frame_ca.append(ca)
            if len(frame_res) < 3:
                raise ValueError(f"reference {r['id']}: fewer than 3 pocket frame pairs map to live residues")
            self.refs.append(_Ref(
                r["id"], MolStatic.from_json(r["rdkit"]["static"]), np.asarray(r["rdkit"]["xyz"], dtype=np.float64),
                covered, np.asarray(frame_res, dtype=np.int64), np.asarray(frame_ca, dtype=np.float64),
            ))
        self.ids = tuple(r.id for r in self.refs)

    def pocket_and_ca(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pocket membership of every live residue (a heavy atom within 6 Å of the ligand) and the CA positions (NaN if none)."""
        lig = x[self.lig_idx]
        res = x[np.where(self.res_atom_idx >= 0, self.res_atom_idx, 0)]
        d = np.linalg.norm(res[:, :, None, :] - lig[None, None, :, :], axis=-1)
        d[self.res_atom_idx < 0] = np.inf
        pocket = d.min(axis=(1, 2)) < POCKET_CUTOFF
        ca = np.full((len(self.res_keys), 3), np.nan)
        has = np.asarray(self.ca_slot) >= 0
        ca[has] = x[np.asarray(self.ca_slot)[has]]
        return pocket, ca


class PaperSucosEvaluator:
    """Walker-level exact score of a live layout against a bundle; ``backend`` is ``"torch"`` or ``"rdkit"``."""

    def __init__(
        self,
        bundle: dict[str, Any],
        table: LiveAtomTable,
        *,
        backend: str = "torch",
        max_preiters: int = 100,
        max_postiters: int = 100,
        workers: int | None = None,
    ) -> None:
        if backend not in ("torch", "rdkit"):
            raise ValueError(f"backend must be 'torch' or 'rdkit', not {backend!r}")
        self.backend = backend
        self.geometry = BundleGeometry(bundle, table)
        self.ids = self.geometry.ids
        self.iters = (int(max_preiters), int(max_postiters))
        self._rdkit = ExactSucosRDKit(bundle, table, max_preiters=max_preiters, max_postiters=max_postiters, workers=workers) if backend == "rdkit" else None
        self._cache: tuple[tuple[Any, ...], dict[str, torch.Tensor], torch.Tensor] | None = None

    @property
    def n_ref(self) -> int:
        return len(self.ids)

    def _pairs_torch(self, x: np.ndarray) -> dict[str, np.ndarray]:
        from tps_cofolding.cvs.sucos.rdkit_exact.sucos_paper import (  # noqa: PLC0415
            score_pair_protein,
            score_pair_shape,
        )

        g = self.geometry
        pre, post = self.iters
        out = {n: np.zeros((x.shape[0], len(g.refs))) for n in EXACT_PAIR_NAMES}
        for b in range(x.shape[0]):
            lig = x[b, g.lig_idx]
            pocket, ca = g.pocket_and_ca(x[b])
            n_pocket = int(pocket.sum())
            for k, ref in enumerate(g.refs):
                shape = score_pair_shape(lig, g.query_static, ref.xyz, ref.static, max_preiters=pre, max_postiters=post)
                c = ca[ref.frame_res]
                ok = np.isfinite(c).all(1)
                if ok.sum() >= 3:
                    r, t = kabsch(ref.frame_ref_ca[ok], c[ok])
                    protein = score_pair_protein(lig, g.query_static, ref.xyz, ref.static, r, t).sucos
                else:
                    protein = 0.0
                out["sucos_shape"][b, k] = shape.sucos
                out["sucos_protein"][b, k] = protein
                out["pocket_qcov"][b, k] = (pocket & ref.covered).sum() / n_pocket if n_pocket else 0.0
                out["shape_tanimoto"][b, k] = shape.shape_tanimoto
                out["color_tanimoto"][b, k] = shape.color_tanimoto
                out["feature_map_shape"][b, k] = shape.feature_map
                out["protrude_shape"][b, k] = shape.protrude
        return out

    def _valid_walker_mask(self, x: np.ndarray) -> np.ndarray:
        """True for walkers with finite coordinates and non-exploded ligand span (<= 500 A)."""
        finite_all = np.isfinite(x).reshape(x.shape[0], -1).all(axis=1)
        lig = x[:, self.geometry.lig_idx]
        valid = finite_all.copy()
        for b in np.flatnonzero(valid):
            span = float(np.ptp(lig[b], axis=0).max()) if lig.shape[1] > 0 else 0.0
            if not np.isfinite(span) or span > 500.0:
                valid[b] = False
        return valid

    def evaluate_pairs(self, coords: torch.Tensor | np.ndarray) -> dict[str, np.ndarray]:
        """``(B, K)`` arrays for :data:`~.exact_cpu.EXACT_PAIR_NAMES`."""
        x = coords.detach().cpu().numpy() if isinstance(coords, torch.Tensor) else np.asarray(coords)
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 2:
            x = x[None]
        valid = self._valid_walker_mask(x)
        if not valid.all():
            if not valid.any():
                return {n: np.full((x.shape[0], len(self.geometry.refs)), np.nan, dtype=np.float64) for n in EXACT_PAIR_NAMES}
            x_safe = x.copy()
            good_idx = int(np.flatnonzero(valid)[0])
            x_safe[~valid] = x[good_idx]
            pairs = self._rdkit.evaluate_pairs(x_safe) if self._rdkit is not None else self._pairs_torch(x_safe)
            for arr in pairs.values():
                arr[~valid] = np.nan
            return pairs
        if self._rdkit is not None:
            return self._rdkit.evaluate_pairs(x)
        return self._pairs_torch(x)

    def evaluate(self, coords: torch.Tensor, *, need: Sequence[str] = PAPER_SUCOS_CV_NAMES) -> dict[str, torch.Tensor]:
        """Walker-level ``(B,)`` float64 tensors on ``coords.device`` for ``need``."""
        unknown = sorted(set(need) - set(PAPER_SUCOS_CV_NAMES))
        if unknown:
            raise ValueError(f"unknown Runs N' Poses CV names {unknown}; expected {PAPER_SUCOS_CV_NAMES}")
        pairs = self.evaluate_pairs(coords)
        shape_q = pairs["pocket_qcov"] * pairs["sucos_shape"]
        protein_q = pairs["pocket_qcov"] * pairs["sucos_protein"]
        valid_row = np.isfinite(shape_q).all(axis=1)
        safe_argmax = np.where(valid_row, np.nan_to_num(shape_q, nan=-1.0).argmax(1).astype(np.float64), np.nan)
        full = {
            "sucos_shape_pocket_qcov": np.where(valid_row, np.nanmax(np.where(valid_row[:, None], shape_q, 0.0), axis=1), np.nan),
            "sucos_protein_pocket_qcov": np.where(valid_row, np.nanmax(np.where(valid_row[:, None], protein_q, 0.0), axis=1), np.nan),
            "sucos_shape": np.where(valid_row, np.nanmax(np.where(valid_row[:, None], pairs["sucos_shape"], 0.0), axis=1), np.nan),
            "sucos_protein": np.where(valid_row, np.nanmax(np.where(valid_row[:, None], pairs["sucos_protein"], 0.0), axis=1), np.nan),
            "pocket_qcov": np.where(valid_row, np.nanmax(np.where(valid_row[:, None], pairs["pocket_qcov"], 0.0), axis=1), np.nan),
            "sucos_ref": safe_argmax,
        }
        dev = coords.device if isinstance(coords, torch.Tensor) else torch.device("cpu")
        return {n: torch.as_tensor(full[n], dtype=torch.float64, device=dev) for n in need}

    def cached(self, coords: torch.Tensor, names: Sequence[str]) -> dict[str, torch.Tensor]:
        """One evaluation per distinct coordinate tensor, shared by the per-name callables."""
        from tps_cofolding.cvs.crystal_pose import _same_coordinates  # noqa: PLC0415

        ver = None if coords.is_inference() else coords._version
        key = (coords.data_ptr(), ver, tuple(coords.shape), coords.dtype, str(coords.device), tuple(names))
        if not _same_coordinates(self._cache, key, coords):
            self._cache = (key, self.evaluate(coords, need=names), coords.detach().clone())
        return self._cache[1]

    def close(self) -> None:
        if self._rdkit is not None:
            self._rdkit.close()


def make_paper_sucos_cv_functions(evaluator: PaperSucosEvaluator, names: Sequence[str]) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """One callable per requested name, sharing ``evaluator`` (no gradients: the values are piecewise constant)."""
    wanted = tuple(n for n in PAPER_SUCOS_CV_NAMES if n in set(names))
    unknown = sorted(set(names) - set(PAPER_SUCOS_CV_NAMES))
    if unknown:
        raise ValueError(f"unknown Runs N' Poses CV names {unknown}; expected {PAPER_SUCOS_CV_NAMES}")

    def _make(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        def _cv(coords: torch.Tensor) -> torch.Tensor:
            vals = evaluator.cached(coords.detach(), wanted)[name].to(device=coords.device)
            return vals[0] if coords.dim() == 2 else vals

        _cv.__name__ = name
        _cv.paper_sucos_evaluator = evaluator  # type: ignore[attr-defined]
        return _cv

    return {name: _make(name) for name in wanted}
