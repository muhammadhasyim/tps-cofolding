"""The Runs N' Poses score of each walker against the memorised poses, through RDKit on the CPU.

Exact by construction (it *is* the paper's code path, see :mod:`.oracle`), about 40 ms per
(walker, reference) pair on one core, parallel over walkers. Used for post-hoc re-scoring of
dumped structures and as the runtime cross-check of the torch ports.

Per walker ``b`` and reference ``k`` (the paper's columns, generalised from the crystal ligand to
the walker's ligand):

``sucos_shape[b, k]``     ``get_sucos_score`` after ``align_molecules`` (O3A + PubChem overlay)
``sucos_protein[b, k]``   ``get_sucos_score`` with the reference ligand carried into the walker's
                          frame by the Kabsch fit of the pocket frame pairs (the paper: Foldseek's
                          whole-chain superposition; the bundle records our structure-refined one)
``pocket_qcov[b, k]``     fraction of the walker's pocket residues (a heavy atom within 6 Å of a
                          ligand heavy atom) that align to the reference pocket
and the walker-level values are the paper's maxima over training systems:
``sucos_shape_pocket_qcov = max_k pocket_qcov * sucos_shape`` (``sucos_ref`` = that ``k``),
``sucos_protein_pocket_qcov``, ``sucos_shape``, ``sucos_protein``, ``pocket_qcov`` (each ``max_k``).
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from tps_cofolding.physics.cv.live_atoms import LiveAtomTable
from tps_cofolding.physics.cv.rdkit_exact import oracle

__all__ = ["EXACT_SUCOS_NAMES", "EXACT_PAIR_NAMES", "POCKET_CUTOFF", "ExactSucosRDKit", "kabsch", "live_residues"]

POCKET_CUTOFF = 6.0
EXACT_SUCOS_NAMES = (
    "sucos_shape_pocket_qcov", "sucos_protein_pocket_qcov", "sucos_shape", "sucos_protein", "pocket_qcov", "sucos_ref",
)
EXACT_PAIR_NAMES = ("sucos_shape", "sucos_protein", "pocket_qcov", "shape_tanimoto", "color_tanimoto", "feature_map_shape", "protrude_shape")


def _allowed_cpus() -> int:
    """CPUs this process may run on (the Slurm cgroup allocation, not the node's core count)."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(R, t)`` with ``mobile @ R.T + t`` the least-squares superposition onto ``target`` (proper rotation)."""
    cm, ct = mobile.mean(0), target.mean(0)
    h = (mobile - cm).T @ (target - ct)
    u, _s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, ct - cm @ r.T


def live_residues(table: LiveAtomTable) -> tuple[list[tuple[str, int]], list[list[int]], list[int]]:
    """Protein residues of the live layout: ``(chain, resseq)`` keys, their atom slots, and the CA slot (-1 if none)."""
    rid = table.residue_ids()
    keys: list[tuple[str, int]] = []
    slots: list[list[int]] = []
    ca: list[int] = []
    seen: dict[int, int] = {}
    for i in np.flatnonzero(table.is_protein):
        r = int(rid[i])
        if r not in seen:
            seen[r] = len(keys)
            keys.append((str(table.chain[i]), int(table.resseq[i])))
            slots.append([])
            ca.append(-1)
        k = seen[r]
        slots[k].append(int(i))
        if table.atom_name[i] == "CA":
            ca[k] = int(i)
    return keys, slots, ca


@dataclass
class _Reference:
    id: str
    mol: Any  # RDKit molecule with the memorised pose as its conformer (CCD atom order)
    covered: np.ndarray  # (n_res,) bool: live residues aligned to the reference pocket
    frame_res: np.ndarray  # (P,) live residue indices with a CA slot
    frame_ref_ca: np.ndarray  # (P, 3) reference CA positions paired with them


_STATE: dict[str, Any] = {}


def _query_mol(block: dict[str, Any]) -> Any:
    """The query molecule with an empty 3-D conformer whose positions are set per walker."""
    from rdkit import Chem  # noqa: PLC0415

    from tps_cofolding.physics.cv.sucos_reference import mol_from_rdkit_block  # noqa: PLC0415

    mol = mol_from_rdkit_block(block)
    mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.Set3D(True)
    mol.AddConformer(conf, assignId=True)
    return mol


def _worker_init(query_block: dict[str, Any], refs: list[tuple[str, dict[str, Any], np.ndarray, np.ndarray, np.ndarray]], iters: tuple[int, int]) -> None:
    # Molecules are rebuilt from their blocks here: RDKit's binary pickle stores conformer
    # coordinates as float32, which would move the memorised poses by ~1e-6 Å.
    from tps_cofolding.physics.cv.sucos_reference import mol_from_rdkit_block  # noqa: PLC0415

    _STATE["query"] = _query_mol(query_block)
    _STATE["refs"] = [_Reference(i, mol_from_rdkit_block(blk), c, fr, fc) for i, blk, c, fr, fc in refs]
    _STATE["iters"] = iters


def _score_walker(lig_xyz: np.ndarray, pocket: np.ndarray, ca_xyz: np.ndarray) -> dict[str, np.ndarray]:
    """All per-reference columns of one walker; ``ca_xyz`` is ``(n_res, 3)`` with NaN rows where no CA."""
    from rdkit.Geometry import Point3D  # noqa: PLC0415

    query = _STATE["query"]
    conf = query.GetConformer()
    for i, p in enumerate(lig_xyz):
        conf.SetAtomPosition(i, Point3D(float(p[0]), float(p[1]), float(p[2])))
    pre, post = _STATE["iters"]
    out: dict[str, list[float]] = {n: [] for n in EXACT_PAIR_NAMES}
    n_pocket = int(pocket.sum())
    for ref in _STATE["refs"]:
        shape = oracle.score_pair_shape(query, ref.mol, max_preiters=pre, max_postiters=post)
        ca = ca_xyz[ref.frame_res]
        ok = np.isfinite(ca).all(1)  # a crystal layout can leave CA slots unresolved
        if ok.sum() >= 3:
            r, t = kabsch(ref.frame_ref_ca[ok], ca[ok])
            protein_sucos = oracle.score_pair_protein(query, ref.mol, r, t).sucos
        else:
            protein_sucos = 0.0
        qcov = float((pocket & ref.covered).sum() / n_pocket) if n_pocket else 0.0
        out["sucos_shape"].append(shape.sucos)
        out["sucos_protein"].append(protein_sucos)
        out["pocket_qcov"].append(qcov)
        out["shape_tanimoto"].append(shape.shape_tanimoto)
        out["color_tanimoto"].append(shape.color_tanimoto)
        out["feature_map_shape"].append(shape.feature_map)
        out["protrude_shape"].append(shape.protrude)
    return {n: np.asarray(v, dtype=np.float64) for n, v in out.items()}


class ExactSucosRDKit:
    """Score walkers of one live layout against a (version >= 2) SuCOS bundle with the paper's RDKit calls."""

    def __init__(
        self,
        bundle: dict[str, Any],
        table: LiveAtomTable,
        *,
        max_preiters: int = 100,
        max_postiters: int = 100,
        workers: int | None = None,
    ) -> None:
        from tps_cofolding.physics.cv import sucos_reference as sr  # noqa: PLC0415

        sr.require_rdkit_blocks(bundle)
        qdef = bundle["query_ligand"]
        lig_mask = table.is_ligand & (table.res_name == qdef["code"])
        slot_by_name = {str(table.atom_name[i]): int(i) for i in np.flatnonzero(lig_mask)}
        missing = [n for n in qdef["atom_names"] if n not in slot_by_name]
        if missing:
            raise ValueError(f"query ligand {qdef['code']} atoms {missing[:8]} are not in the live layout")
        self.lig_idx = np.asarray([slot_by_name[n] for n in qdef["atom_names"]], dtype=np.int64)
        self.query_block = {"molblock": qdef["molblock"], "atom_names": qdef["atom_names"], "static": qdef["static"]}
        self.query_mol = _query_mol(self.query_block)
        self.res_keys, self.res_slots, self.ca_slot = live_residues(table)
        key_to_res = {k: i for i, k in enumerate(self.res_keys)}
        width = max(len(s) for s in self.res_slots)
        self.res_atom_idx = np.full((len(self.res_keys), width), -1, dtype=np.int64)
        for k, s in enumerate(self.res_slots):
            self.res_atom_idx[k, : len(s)] = s
        self.refs: list[_Reference] = []
        self._ref_blocks: list[dict[str, Any]] = []
        for r in bundle["references"]:
            mol = sr.mol_from_rdkit_block(r["rdkit"])
            if not np.array_equal(mol.GetConformer().GetPositions(), np.asarray(r["rdkit"]["xyz"], dtype=float)):
                raise ValueError(f"reference {r['id']}: mol block coordinates differ from the stored pose")
            self._ref_blocks.append(r["rdkit"])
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
            self.refs.append(_Reference(r["id"], mol, covered, np.asarray(frame_res, dtype=np.int64), np.asarray(frame_ca, dtype=float)))
        self.ids = tuple(r.id for r in self.refs)
        self.iters = (int(max_preiters), int(max_postiters))
        self.workers = int(workers) if workers is not None else max(1, min(32, _allowed_cpus()))
        self._pool: ProcessPoolExecutor | None = None

    # -- geometry of the walker -------------------------------------------------------------
    def _pocket_and_ca(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lig = x[self.lig_idx]
        res = x[np.where(self.res_atom_idx >= 0, self.res_atom_idx, 0)]  # (n_res, A, 3)
        d = np.linalg.norm(res[:, :, None, :] - lig[None, None, :, :], axis=-1)
        d[self.res_atom_idx < 0] = np.inf
        pocket = d.min(axis=(1, 2)) < POCKET_CUTOFF
        ca = np.full((len(self.res_keys), 3), np.nan)
        has = np.asarray(self.ca_slot) >= 0
        ca[has] = x[np.asarray(self.ca_slot)[has]]
        return pocket, ca

    def _pool_args(self) -> tuple[Any, ...]:
        refs = [(r.id, blk, r.covered, r.frame_res, r.frame_ref_ca) for r, blk in zip(self.refs, self._ref_blocks, strict=True)]
        return (self.query_block, refs, self.iters)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def evaluate_pairs(self, coords: np.ndarray) -> dict[str, np.ndarray]:
        """``(B, K)`` arrays for every name in :data:`EXACT_PAIR_NAMES`; ``coords`` is ``(B, n_live, 3)``."""
        x = np.asarray(coords, dtype=np.float64)
        jobs = []
        for b in range(x.shape[0]):
            pocket, ca = self._pocket_and_ca(x[b])
            jobs.append((x[b, self.lig_idx], pocket, ca))
        if self.workers <= 1 or x.shape[0] == 1:
            _worker_init(*self._pool_args())
            rows = [_score_walker(*j) for j in jobs]
        else:
            if self._pool is None:
                # spawn, not fork: the sampler process holds a CUDA context, which must not be forked.
                self._pool = ProcessPoolExecutor(
                    max_workers=self.workers, mp_context=multiprocessing.get_context("spawn"),
                    initializer=_worker_init, initargs=self._pool_args(),
                )
            rows = list(self._pool.map(_score_walker, *zip(*jobs, strict=True), chunksize=1))
        return {n: np.stack([r[n] for r in rows]) for n in EXACT_PAIR_NAMES}

    def evaluate(self, coords: np.ndarray, *, need: Sequence[str] = EXACT_SUCOS_NAMES) -> dict[str, np.ndarray]:
        """Walker-level values (``(B,)``) for ``need`` (names from :data:`EXACT_SUCOS_NAMES`); the pair arrays come along under ``pairs``."""
        pairs = self.evaluate_pairs(coords)
        shape_q = pairs["pocket_qcov"] * pairs["sucos_shape"]
        protein_q = pairs["pocket_qcov"] * pairs["sucos_protein"]
        best = shape_q.argmax(1)
        full = {
            "sucos_shape_pocket_qcov": shape_q.max(1),
            "sucos_protein_pocket_qcov": protein_q.max(1),
            "sucos_shape": pairs["sucos_shape"].max(1),
            "sucos_protein": pairs["sucos_protein"].max(1),
            "pocket_qcov": pairs["pocket_qcov"].max(1),
            "sucos_ref": best.astype(np.float64),
        }
        out = {n: full[n] for n in need}
        out["pairs"] = pairs
        return out
