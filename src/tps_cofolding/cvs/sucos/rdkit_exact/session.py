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
from concurrent.futures import ThreadPoolExecutor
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
    _allowed_cpus,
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
    hist: np.ndarray  # precomputed O3A MolHistogram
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
            ref_static = MolStatic.from_json(r["rdkit"]["static"])
            ref_xyz = np.asarray(r["rdkit"]["xyz"], dtype=np.float64)
            from tps_cofolding.cvs.sucos.rdkit_exact.o3a_crippen import mol_histogram  # noqa: PLC0415

            self.refs.append(_Ref(
                r["id"], ref_static, ref_xyz, mol_histogram(ref_xyz, ref_static.atomic_num),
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
        self.workers = int(workers) if workers is not None else max(1, min(32, _allowed_cpus()))
        self._rdkit = ExactSucosRDKit(bundle, table, max_preiters=max_preiters, max_postiters=max_postiters, workers=workers) if backend == "rdkit" else None
        self._thread_pool: ThreadPoolExecutor | None = None
        self._cache: tuple[tuple[Any, ...], dict[str, torch.Tensor], torch.Tensor] | None = None

    @property
    def n_ref(self) -> int:
        return len(self.ids)

    def _score_one_walker_torch(
        self,
        xb: np.ndarray,
        *,
        need_shape: bool,
        need_protein: bool,
        prune_shape: bool,
        prune_protein: bool,
    ) -> dict[str, np.ndarray]:
        from tps_cofolding.cvs.sucos.rdkit_exact import featmap  # noqa: PLC0415
        from tps_cofolding.cvs.sucos.rdkit_exact.canonical_frame import compute_canonical_transform  # noqa: PLC0415
        from tps_cofolding.cvs.sucos.rdkit_exact.o3a_crippen import mol_histogram  # noqa: PLC0415
        from tps_cofolding.cvs.sucos.rdkit_exact.pubchem_shape import prepare_conformer  # noqa: PLC0415
        from tps_cofolding.cvs.sucos.rdkit_exact.sucos_paper import score_pair_protein, score_pair_shape  # noqa: PLC0415

        g = self.geometry
        pre, post = self.iters
        n_refs = len(g.refs)
        row = {n: np.zeros(n_refs, dtype=np.float64) for n in EXACT_PAIR_NAMES}
        lig = xb[g.lig_idx]
        pocket, ca = g.pocket_and_ca(xb)
        n_pocket = int(pocket.sum())
        qcovs = np.array(
            [float((pocket & ref.covered).sum() / n_pocket) if n_pocket else 0.0 for ref in g.refs],
            dtype=np.float64,
        )
        row["pocket_qcov"][:] = qcovs

        # Precompute walker-constant quantities lazily (once per walker, not K times).
        q_canonical = None
        q_feats = None
        q_hist = None
        q_prepared = None

        def _ensure_common() -> None:
            nonlocal q_canonical, q_feats
            if q_canonical is None:
                q_canonical = compute_canonical_transform(lig, g.query_static.atomic_num)
            if q_feats is None:
                p1, f1 = featmap.feature_points(lig, g.query_static)
                q_feats = (p1, np.asarray(f1, dtype=np.int64))

        def _ensure_shape_prep() -> None:
            nonlocal q_hist, q_prepared
            _ensure_common()
            if q_hist is None:
                q_hist = mol_histogram(lig, g.query_static.atomic_num)
            if q_prepared is None:
                q_prepared = prepare_conformer(lig, g.query_static, use_colors=True, canonical=q_canonical)

        if need_shape:
            if prune_shape:
                order = sorted(range(n_refs), key=lambda k: (-float(qcovs[k]), k))
                best_q = 0.0
                best_k = 0
                for k in order:
                    qc = float(qcovs[k])
                    if qc == 0.0 or qc < best_q:
                        break
                    if qc == best_q and k > best_k:
                        continue
                    _ensure_shape_prep()
                    ref = g.refs[k]
                    shape = score_pair_shape(
                        lig, g.query_static, ref.xyz, ref.static,
                        max_preiters=pre, max_postiters=post,
                        query_hist=q_hist, ref_hist=ref.hist,
                        query_prepared=q_prepared,
                        query_feats=q_feats, query_canonical=q_canonical,
                    )
                    row["sucos_shape"][k] = shape.sucos
                    row["shape_tanimoto"][k] = shape.shape_tanimoto
                    row["color_tanimoto"][k] = shape.color_tanimoto
                    row["feature_map_shape"][k] = shape.feature_map
                    row["protrude_shape"][k] = shape.protrude
                    sq = qc * shape.sucos
                    if sq > best_q or (sq == best_q and k < best_k):
                        best_q = sq
                        best_k = k
            else:
                _ensure_shape_prep()
                for k, ref in enumerate(g.refs):
                    shape = score_pair_shape(
                        lig, g.query_static, ref.xyz, ref.static,
                        max_preiters=pre, max_postiters=post,
                        query_hist=q_hist, ref_hist=ref.hist,
                        query_prepared=q_prepared,
                        query_feats=q_feats, query_canonical=q_canonical,
                    )
                    row["sucos_shape"][k] = shape.sucos
                    row["shape_tanimoto"][k] = shape.shape_tanimoto
                    row["color_tanimoto"][k] = shape.color_tanimoto
                    row["feature_map_shape"][k] = shape.feature_map
                    row["protrude_shape"][k] = shape.protrude

        if need_protein:
            if prune_protein:
                order = sorted(range(n_refs), key=lambda k: (-float(qcovs[k]), k))
                best_pq = 0.0
                for k in order:
                    qc = float(qcovs[k])
                    if qc <= best_pq:
                        break
                    ref = g.refs[k]
                    c = ca[ref.frame_res]
                    ok = np.isfinite(c).all(1)
                    if ok.sum() >= 3:
                        _ensure_common()
                        r, t = kabsch(ref.frame_ref_ca[ok], c[ok])
                        ps = score_pair_protein(
                            lig, g.query_static, ref.xyz, ref.static, r, t,
                            query_feats=q_feats, query_canonical=q_canonical,
                        ).sucos
                        row["sucos_protein"][k] = ps
                        pq = qc * ps
                        if pq > best_pq:
                            best_pq = pq
            else:
                for k, ref in enumerate(g.refs):
                    c = ca[ref.frame_res]
                    ok = np.isfinite(c).all(1)
                    if ok.sum() >= 3:
                        _ensure_common()
                        r, t = kabsch(ref.frame_ref_ca[ok], c[ok])
                        row["sucos_protein"][k] = score_pair_protein(
                            lig, g.query_static, ref.xyz, ref.static, r, t,
                            query_feats=q_feats, query_canonical=q_canonical,
                        ).sucos
        return row

    def _pairs_torch(
        self,
        x: np.ndarray,
        *,
        need_shape: bool = True,
        need_protein: bool = True,
        prune_shape: bool = False,
        prune_protein: bool = False,
    ) -> dict[str, np.ndarray]:
        n_batch = int(x.shape[0])
        if n_batch == 1 or self.workers <= 1:
            rows = [
                self._score_one_walker_torch(
                    x[b],
                    need_shape=need_shape,
                    need_protein=need_protein,
                    prune_shape=prune_shape,
                    prune_protein=prune_protein,
                )
                for b in range(n_batch)
            ]
        else:
            if self._thread_pool is None:
                self._thread_pool = ThreadPoolExecutor(max_workers=min(self.workers, n_batch))
            futs = [
                self._thread_pool.submit(
                    self._score_one_walker_torch,
                    x[b],
                    need_shape=need_shape,
                    need_protein=need_protein,
                    prune_shape=prune_shape,
                    prune_protein=prune_protein,
                )
                for b in range(n_batch)
            ]
            rows = [f.result() for f in futs]
        return {n: np.stack([r[n] for r in rows]) for n in EXACT_PAIR_NAMES}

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

    def evaluate_pairs(
        self,
        coords: torch.Tensor | np.ndarray,
        *,
        need_shape: bool = True,
        need_protein: bool = True,
        prune_shape: bool = False,
        prune_protein: bool = False,
    ) -> dict[str, np.ndarray]:
        """``(B, K)`` arrays for :data:`~.exact_cpu.EXACT_PAIR_NAMES`."""
        x = coords.detach().cpu().numpy() if isinstance(coords, torch.Tensor) else np.asarray(coords)
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 2:
            x = x[None]
        call_kw = dict(
            need_shape=need_shape,
            need_protein=need_protein,
            prune_shape=prune_shape,
            prune_protein=prune_protein,
        )
        valid = self._valid_walker_mask(x)
        if not valid.all():
            if not valid.any():
                return {
                    n: np.full((x.shape[0], len(self.geometry.refs)), np.nan, dtype=np.float64)
                    for n in EXACT_PAIR_NAMES
                }
            x_safe = x.copy()
            good_idx = int(np.flatnonzero(valid)[0])
            x_safe[~valid] = x[good_idx]
            pairs = (
                self._rdkit.evaluate_pairs(x_safe, **call_kw)
                if self._rdkit is not None
                else self._pairs_torch(x_safe, **call_kw)
            )
            for arr in pairs.values():
                arr[~valid] = np.nan
            return pairs
        if self._rdkit is not None:
            return self._rdkit.evaluate_pairs(x, **call_kw)
        return self._pairs_torch(x, **call_kw)

    def evaluate(self, coords: torch.Tensor, *, need: Sequence[str] = PAPER_SUCOS_CV_NAMES) -> dict[str, torch.Tensor]:
        """Walker-level ``(B,)`` float64 tensors on ``coords.device`` for ``need``."""
        need_set = set(need)
        unknown = sorted(need_set - set(PAPER_SUCOS_CV_NAMES))
        if unknown:
            raise ValueError(f"unknown Runs N' Poses CV names {unknown}; expected {PAPER_SUCOS_CV_NAMES}")
        need_shape = bool(need_set & {"sucos_shape_pocket_qcov", "sucos_shape", "sucos_ref"})
        need_protein = bool(need_set & {"sucos_protein_pocket_qcov", "sucos_protein"})
        prune_shape = need_shape and ("sucos_shape" not in need_set)
        prune_protein = need_protein and ("sucos_protein" not in need_set)
        pairs = self.evaluate_pairs(
            coords,
            need_shape=need_shape,
            need_protein=need_protein,
            prune_shape=prune_shape,
            prune_protein=prune_protein,
        )
        shape_q = pairs["pocket_qcov"] * pairs["sucos_shape"]
        protein_q = pairs["pocket_qcov"] * pairs["sucos_protein"]
        valid_row = np.isfinite(pairs["pocket_qcov"]).all(axis=1)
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
        if self._thread_pool is not None:
            self._thread_pool.shutdown()
            self._thread_pool = None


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
