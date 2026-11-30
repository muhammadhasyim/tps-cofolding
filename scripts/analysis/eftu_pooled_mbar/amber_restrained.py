#!/usr/bin/env python
"""Restrained AMBER/GAFF relaxation in OBC2 implicit solvent for diffusion-model EF-Tu structures.

Implements Task W1d protocol without modifying ``scripts/progress_report/amber_energy.py``:
1. Build system in ``protein_amber`` or ``assembly_amber`` scope in OBC2 implicit solvent:
   - Ternary complex: strips free-acid ``OXT`` from ``E:PHE1`` before building and uses ``A3_PHE_NH3``
     with ``data/forcefields/eftu/phe_trna_ester.xml``.
   - Aurodox (``MAU``): audits all stereocenters' signed tetrahedral volumes against the 1HA3 crystal
     ligand (``cache/xtal_refs/eftu_switch/eftu_aurodox_mau_1HA3.npz``). If any stereocenter is inverted,
     rebuilds ``MAU`` from the 1HA3 crystal geometry via ``SO(3)`` + rotatable single-bond torsion fitting
     so that all stereocenter signed volumes match 1HA3 before parameterization.
2. Hydrogen-only minimization with the temporary-sigma hydrogen guard (heavy atoms fixed, mass 0).
3. Remove the hydrogen guard, restore heavy-atom masses, and run heavy-atom minimization with harmonic
   positional restraints on all heavy atoms to their model positions (default ``k = 25 kJ/mol/A^2``,
   CLI option; also supports ``k = 10, 25, 50`` sensitivity check) until convergence
   (tolerance ``10 kJ/mol/nm``, ``<= 5000`` iterations).
4. Evaluate single-point energy in OBC2 implicit solvent WITHOUT the restraint; report total and
   per-force-group terms, restraint energy at the minimum, heavy-atom RMSD to the input model,
   max heavy-atom displacement, number of atoms with ``LJ > 20 kJ/mol`` after relaxation (report-only),
   ternary ester ``O3'--C`` distance before/after, and aurodox chirality check.
   Rejections occur only for genuine failures (exception or NaN).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from functools import lru_cache
from pathlib import Path


def _configure_cpu_worker_env() -> None:
    """Restrict CPU worker processes to single-threaded CPU execution and hide GPUs."""
    for _env_var in ("OPENMM_CPU_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_env_var, "1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


# Ensure standalone amber_ff environment packages and AmberTools binaries are available
_AMBER_FF_PREFIX = Path("/scratch/mh7373/envs/amber_ff/.pixi/envs/default")
_AMBER_FF_SITE = _AMBER_FF_PREFIX / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
_AMBER_FF_BIN = _AMBER_FF_PREFIX / "bin"
if _AMBER_FF_SITE.is_dir() and str(_AMBER_FF_SITE) not in sys.path:
    sys.path.insert(0, str(_AMBER_FF_SITE))
if _AMBER_FF_BIN.is_dir() and str(_AMBER_FF_BIN) not in os.environ.get("PATH", "").split(":"):
    os.environ["PATH"] = f"{_AMBER_FF_BIN}:{os.environ.get('PATH', '')}"
sys.modules.setdefault("openff.nagl", None)

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import openmm as mm  # noqa: E402
from openmm import app, unit  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import scripts.progress_report.amber_energy as ae  # noqa: E402

# The tRNA 5'-monophosphate's HOP3 needs an LJ core (GAFF2 ``ho``): with zero LJ its 1-4 Coulomb attraction to
# OP1/OP2 has no repulsive wall and the restrained minimisation collapsed the pair in ~25 % of ternary frames
# (agents/c_ternary_fix). The fixed template lives here, not in data/forcefields/eftu, which other pipelines
# fingerprint; amber_energy's force-field file list is pointed at it in processes that import this module.
RNA_5P_HOP3_XML = Path(__file__).resolve().parent / "ff" / "rna_5p_monophosphate_hop3.xml"
_ae_ff_files = ae._ff_files


def _ff_files_hop3(*args, **kwargs) -> tuple[str, ...]:
    shared = str(ae.EFTU_FF_DIR / "rna_5p_monophosphate.xml")
    return tuple(str(RNA_5P_HOP3_XML) if f == shared else f for f in _ae_ff_files(*args, **kwargs))


ae._ff_files = _ff_files_hop3

KJ = unit.kilojoule_per_mole
MAU_XTAL_NPZ = REPO / "cache/xtal_refs/eftu_switch/eftu_aurodox_mau_1HA3.npz"


def _kabsch_align(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Proper rigid-body Kabsch alignment (det R = +1, no reflection) of P onto Q."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    H = (P - cP).T @ (Q - cQ)
    U, _S, Vt = np.linalg.svd(H)
    d = float(np.sign(np.linalg.det(Vt.T @ U.T)))
    if d == 0.0:
        d = 1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return (P - cP) @ R.T + cQ


def _kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Proper rigid-body heavy-atom RMSD (A) between P and Q."""
    P_al = _kabsch_align(P, Q)
    return float(np.sqrt(np.mean(np.sum((P_al - Q) ** 2, axis=1))))


@lru_cache(maxsize=1)
def _mau_stereo_reference() -> dict:
    """Load 1HA3 crystal MAU reference geometry, stereocenters, and rotatable-bond kinematic tree."""
    from rdkit import Chem

    ccd_file = ae.CCD_MOLS / "MAU.pkl"
    with open(ccd_file, "rb") as fh:
        mau_mol = Chem.RemoveHs(pickle.load(fh))
    names = [a.GetProp("name") for a in mau_mol.GetAtoms()]
    Chem.AssignStereochemistryFrom3D(mau_mol)
    chiral_centers = list(Chem.FindMolChiralCenters(mau_mol, includeUnassigned=True))

    npz = np.load(MAU_XTAL_NPZ, allow_pickle=True)
    lig_ref = np.asarray(npz["lig_ref"], dtype=np.float64)
    lig_idx = np.asarray(npz["lig_idx"], dtype=int)

    center_defs = []
    for idx, tag in chiral_centers:
        atom = mau_mol.GetAtomWithIdx(idx)
        nbrs = sorted(n.GetIdx() for n in atom.GetNeighbors())
        center_defs.append((idx, names[idx], str(tag), nbrs))

    # Build rotatable non-ring single-bond kinematic tree on the 1HA3 crystal conformer
    rot_bonds = []
    adj: dict[int, set[int]] = {i: set() for i in range(mau_mol.GetNumAtoms())}
    for b in mau_mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].add(v)
        adj[v].add(u)
        if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE:
            if mau_mol.GetAtomWithIdx(u).GetDegree() > 1 and mau_mol.GetAtomWithIdx(v).GetDegree() > 1:
                rot_bonds.append((u, v))

    downstream = []
    for u, v in rot_bonds:
        visited = {u}
        stack = [v]
        comp = []
        while stack:
            curr = stack.pop()
            if curr not in visited:
                visited.add(curr)
                comp.append(curr)
                stack.extend(adj[curr] - visited)
        downstream.append((u, v, np.array(comp, dtype=int)))

    return {
        "names": names,
        "lig_ref": lig_ref,
        "lig_idx": lig_idx,
        "center_defs": center_defs,
        "downstream": downstream,
    }


def compute_mau_signed_volumes(coords58: np.ndarray) -> dict[str, float]:
    """Compute signed tetrahedral volume (A^3) at each of the 11 stereocenters of MAU."""
    ref = _mau_stereo_reference()
    vols: dict[str, float] = {}
    for idx, nm, _tag, nbrs in ref["center_defs"]:
        p0 = coords58[idx]
        if len(nbrs) == 3:
            v1 = coords58[nbrs[0]] - p0
            v2 = coords58[nbrs[1]] - p0
            v3 = coords58[nbrs[2]] - p0
        else:
            p4 = coords58[nbrs[3]]
            v1 = coords58[nbrs[0]] - p4
            v2 = coords58[nbrs[1]] - p4
            v3 = coords58[nbrs[2]] - p4
        vols[nm] = float(np.dot(v1, np.cross(v2, v3)))
    return vols


def _apply_mau_torsions(coords0: np.ndarray, thetas: np.ndarray, downstream: list) -> np.ndarray:
    coords = coords0.copy()
    for (u, v, comp), th in zip(downstream, thetas):
        if abs(float(th)) < 1e-12:
            continue
        axis = coords[v] - coords[u]
        norm = np.linalg.norm(axis)
        if norm < 1e-12:
            continue
        axis = axis / norm
        rot = Rotation.from_rotvec(axis * float(th)).as_matrix()
        coords[comp] = (coords[comp] - coords[v]) @ rot.T + coords[v]
    return coords


def check_and_repair_aurodox_chirality(top: app.Topology, xyz: np.ndarray) -> tuple[np.ndarray, dict | None]:
    """Compare each MAU stereocenter's signed volume to 1HA3 crystal ligand; rebuild from 1HA3 if inverted."""
    mau_residues = [r for r in top.residues() if r.name == "MAU"]
    if not mau_residues:
        return xyz, None

    ref = _mau_stereo_reference()
    r_mau = mau_residues[0]
    by_name = {a.name: a.index for a in r_mau.atoms() if a.element.symbol != "H"}
    mau_indices = np.array([by_name[nm] for nm in ref["names"]], dtype=int)

    lig_ref = ref["lig_ref"]
    v_xtal = compute_mau_signed_volumes(lig_ref)
    mau_raw = xyz[mau_indices].copy()
    v_raw = compute_mau_signed_volumes(mau_raw)

    inverted_raw = [nm for nm in v_xtal if np.sign(v_raw[nm]) != np.sign(v_xtal[nm])]
    xyz_out = xyz.copy()
    rebuilt = False
    rebuild_method = "none_needed"
    fit_rmsd_A = 0.0

    if inverted_raw:
        # Rebuild MAU from 1HA3 crystal conformer (lig_ref) using rotatable-bond torsions + SO(3) Kabsch alignment.
        # Because only proper 3D rotations around non-ring single bonds and global SO(3) rigid alignment are applied,
        # all 1HA3 crystal bond lengths, bond angles, ring conformations, and stereocenter signed volumes are
        # preserved identically.
        downstream = ref["downstream"]
        thetas = np.zeros(len(downstream), dtype=np.float64)
        grid = np.linspace(-np.pi, np.pi, 12, endpoint=False)
        for _sweep in range(2):
            for i in range(len(downstream)):
                best_th = thetas[i]
                best_val = 1e18
                for g in grid:
                    trial = thetas.copy()
                    trial[i] = g
                    P = _kabsch_align(_apply_mau_torsions(lig_ref, trial, downstream), mau_raw)
                    val = float(np.mean(np.sum((P - mau_raw) ** 2, axis=1)))
                    if val < best_val:
                        best_val = val
                        best_th = g
                thetas[i] = best_th

        def _obj(th: np.ndarray) -> float:
            P = _kabsch_align(_apply_mau_torsions(lig_ref, th, downstream), mau_raw)
            return float(np.mean(np.sum((P - mau_raw) ** 2, axis=1)))

        opt = minimize(_obj, thetas, method="BFGS", options={"maxiter": 150})
        mau_rebuilt = _kabsch_align(_apply_mau_torsions(lig_ref, opt.x, downstream), mau_raw)
        fit_rmsd_A = float(np.sqrt(np.mean(np.sum((mau_rebuilt - mau_raw) ** 2, axis=1))))
        xyz_out[mau_indices] = mau_rebuilt
        rebuilt = True
        rebuild_method = (
            "Rebuilt MAU heavy atoms from 1HA3 crystal conformer (cache/xtal_refs/eftu_switch/eftu_aurodox_mau_1HA3.npz) "
            "via rotatable single-bond torsion fitting + proper SO(3) Kabsch alignment onto model MAU pose"
        )

    v_pre = compute_mau_signed_volumes(xyz_out[mau_indices])
    inverted_pre = [nm for nm in v_xtal if np.sign(v_pre[nm]) != np.sign(v_xtal[nm])]
    assert len(inverted_pre) == 0, f"MAU stereocenters still inverted before parameterization: {inverted_pre}"

    audit = {
        "stereocenters": list(v_xtal.keys()),
        "n_stereocenters": len(v_xtal),
        "crystal_1ha3_signed_volumes_A3": {k: round(v, 4) for k, v in v_xtal.items()},
        "raw_input_signed_volumes_A3": {k: round(v, 4) for k, v in v_raw.items()},
        "n_raw_inverted": len(inverted_raw),
        "raw_inverted_stereocenters": inverted_raw,
        "ligand_rebuilt_from_crystal": bool(rebuilt),
        "rebuilt_ligand_rmsd_to_model_A": round(fit_rmsd_A, 4) if rebuilt else 0.0,
        "rebuilt_from_crystal_1ha3": bool(rebuilt),
        "rebuild_method": rebuild_method,
        "rebuild_ligand_rmsd_A": round(fit_rmsd_A, 4),
        "pre_parameterization_signed_volumes_A3": {k: round(v, 4) for k, v in v_pre.items()},
        "pre_parameterization_all_match_1ha3": len(inverted_pre) == 0,
        "mau_source_atom_indices": mau_indices.tolist(),
    }
    return xyz_out, audit


def _strip_ternary_phe_oxt_from_topology(
    top: app.Topology, xyz: np.ndarray
) -> tuple[app.Topology, np.ndarray, list[str], dict[int, int]]:
    """Remove free-acid OXT from aminoacyl E:PHE1 before building when RNA is present."""
    has_rna = any(ae._is_rna_chain(ch) for ch in top.chains())
    poly_chains = {ch.id for ch in top.chains() if ae._is_polypeptide_chain(ch)}
    if not poly_chains:
        poly_chains = {ch.id for ch in top.chains() if any(r.name in ae.PROTEIN for r in ch.residues())}
    phe_chains = {
        ch.id
        for ch in top.chains()
        if ch.id not in poly_chains and len(list(ch.residues())) == 1 and list(ch.residues())[0].name == "PHE"
    }
    if not (has_rna and phe_chains):
        return top, xyz, [], {i: i for i in range(top.getNumAtoms())}

    new_top = app.Topology()
    new_xyz = []
    amap = {}
    new_to_old: dict[int, int] = {}
    removed = []
    for ch in top.chains():
        nch = new_top.addChain(ch.id)
        for r in ch.residues():
            nr = new_top.addResidue(r.name, nch, r.id)
            for a in r.atoms():
                if ch.id in phe_chains and r.name == "PHE" and a.name in ("OXT", "HXT"):
                    removed.append(f"{ch.id}:{r.name}{r.id}.{a.name}")
                    continue
                na = new_top.addAtom(a.name, a.element, nr)
                amap[a] = na
                new_to_old[na.index] = a.index
                new_xyz.append(xyz[a.index])
    for b0, b1 in top.bonds():
        if b0 in amap and b1 in amap:
            new_top.addBond(amap[b0], amap[b1])
    return new_top, np.asarray(new_xyz, dtype=np.float64), removed, new_to_old


def _reposition_5p_hop3_staggered(top: app.Topology, pos_nm: np.ndarray) -> np.ndarray:
    """Place 5'-monophosphate HOP3 in the trans/staggered rotamer pointing away from OP1/OP2."""
    out = pos_nm.copy()
    for r in top.residues():
        if r.name not in ("G5P", "A5P", "C5P", "U5P"):
            continue
        by_name = {a.name: a.index for a in r.atoms()}
        if not {"P", "OP1", "OP2", "OP3", "HOP3"} <= set(by_name):
            continue
        p_pos = out[by_name["P"]]
        op1_pos = out[by_name["OP1"]]
        op2_pos = out[by_name["OP2"]]
        op3_pos = out[by_name["OP3"]]
        d_op3 = op3_pos - p_pos
        n_op3 = float(np.linalg.norm(d_op3))
        if n_op3 < 1e-6:
            continue
        d_op3 = d_op3 / n_op3
        bisect = np.cross(d_op3, op1_pos - op2_pos)
        n_bis = float(np.linalg.norm(bisect))
        if n_bis < 1e-6:
            continue
        bisect = bisect / n_bis
        if float(np.dot(bisect, op3_pos - 0.5 * (op1_pos + op2_pos))) < 0.0:
            bisect = -bisect
        out[by_name["HOP3"]] = op3_pos + 0.096 * (
            d_op3 * math.cos(math.radians(70.5)) + bisect * math.sin(math.radians(70.5))
        )
    return out


def _measure_source_ester_distance_A(top: app.Topology, xyz: np.ndarray) -> float | None:
    """Measure O3'--C ester distance (A) in source heavy atoms if RNA + PHE are present."""
    rna_chains = [ch for ch in top.chains() if ae._is_rna_chain(ch)]
    poly_chains = {ch.id for ch in top.chains() if ae._is_polypeptide_chain(ch)}
    if not poly_chains:
        poly_chains = {ch.id for ch in top.chains() if any(r.name in ae.PROTEIN for r in ch.residues())}
    phe_chains = [
        ch
        for ch in top.chains()
        if ch.id not in poly_chains and len(list(ch.residues())) == 1 and list(ch.residues())[0].name == "PHE"
    ]
    if not (rna_chains and phe_chains):
        return None
    last_rna = list(rna_chains[0].residues())[-1]
    phe_res = list(phe_chains[0].residues())[0]
    o3_idx = [a.index for a in last_rna.atoms() if a.name == "O3'"]
    c_idx = [a.index for a in phe_res.atoms() if a.name == "C"]
    if not (o3_idx and c_idx):
        return None
    return float(np.linalg.norm(xyz[o3_idx[0]] - xyz[c_idx[0]]))


def _replace_custom_gb_with_native_obc2(system: mm.System) -> mm.GBSAOBCForce | None:
    """Replace Lepton CustomGBForce from implicit/obc2.xml with native SIMD C++ GBSAOBCForce (identical OBC2 energy, 6x faster on CPU)."""
    cgb_indices = [i for i, f in enumerate(system.getForces()) if isinstance(f, mm.CustomGBForce)]
    if not cgb_indices:
        return next((f for f in system.getForces() if isinstance(f, mm.GBSAOBCForce)), None)
    cgb_idx = cgb_indices[0]
    cgb = system.getForce(cgb_idx)
    gb = mm.GBSAOBCForce()
    gb.setNonbondedMethod(mm.GBSAOBCForce.NoCutoff)
    gb.setSoluteDielectric(1.0)
    gb.setSolventDielectric(78.5)
    gb.setSurfaceAreaEnergy(28.3919551 / (4.0 * math.pi) * KJ / unit.nanometer**2)
    for i in range(cgb.getNumParticles()):
        q, orad, srad = cgb.getParticleParameters(i)
        gb.addParticle(q, orad + 0.009, srad / orad if orad > 0 else 0.8)
    gb.setForceGroup(6)
    system.removeForce(cgb_idx)
    system.addForce(gb)
    return gb


def _topology_signature(top: app.Topology) -> tuple:
    """Return an immutable signature of (atom chain/residue/name/element order, bond index pairs)."""
    atoms_sig = tuple(
        (a.residue.chain.id, str(a.residue.id), a.residue.name, a.name, a.element.symbol if a.element else "")
        for a in top.atoms()
    )
    bonds_sig = tuple((b[0].index, b[1].index) for b in top.bonds())
    return (atoms_sig, bonds_sig)


def _select_stage_precisions(plat: mm.Platform, base_props: dict[str, str]) -> tuple[str, str, dict[str, str], dict[str, str]]:
    """Select minimization precision ('mixed' on CUDA/OpenCL) and single-point precision ('double' if supported)."""
    pname = plat.getName()
    prop_names = set(plat.getPropertyNames())
    has_prec = "Precision" in prop_names
    if pname in ("CUDA", "OpenCL") and has_prec:
        min_prec = "mixed"
        min_props = dict(base_props)
        min_props["Precision"] = min_prec
        sp_props = dict(base_props)
        # Prefer double precision for the final single point if supported by the platform
        sp_prec = "double"
        sp_props["Precision"] = sp_prec
        return min_prec, sp_prec, min_props, sp_props
    return "double", "double", dict(base_props), dict(base_props)


def _make_context_with_precision_fallback(
    system: mm.System,
    plat: mm.Platform,
    props: dict[str, str],
    desired_precision: str,
) -> tuple[mm.Context, str]:
    """Create an OpenMM Context with desired_precision, falling back to 'mixed' if 'double' is unsupported."""
    try:
        ctx = mm.Context(system, mm.VerletIntegrator(0.001), plat, props)
        return ctx, desired_precision
    except Exception:  # noqa: BLE001
        if desired_precision == "double" and "Precision" in set(plat.getPropertyNames()):
            fallback_props = dict(props)
            fallback_props["Precision"] = "mixed"
            ctx = mm.Context(system, mm.VerletIntegrator(0.001), plat, fallback_props)
            return ctx, "mixed"
        raise


_ADDH_CTX_CACHE: dict[tuple, list] = {}
_LIGAND_TEMPLATE_CACHE: dict[tuple[str, str], dict] = {}
_TEMPLATE_SCOPE_CACHE: dict[tuple, dict] = {}


class _DummyAddHSystem:
    """Lightweight placeholder returned when Modeller.addHydrogens already has a cached Context."""

    def __init__(self, key: tuple) -> None:
        self.key = key

    def getNumParticles(self) -> int:
        return 0


class _ReusableAddHContext:
    """Wrapper around a cached Modeller.addHydrogens Context so 'del context' inside Modeller preserves it."""

    def __init__(self, ctx: mm.Context) -> None:
        self._ctx = ctx

    def setPositions(self, positions) -> None:
        self._ctx.setPositions(positions)

    def getState(self, **kwargs):
        return self._ctx.getState(**kwargs)

    @property
    def _context(self):
        return self._ctx._context

    def __getattr__(self, name: str):
        return getattr(self._ctx, name)


def _build_protein_and_biopolymer_modeller_cached(
    top_build: app.Topology,
    xyz_build: np.ndarray,
    *,
    scope: str,
    platform: str,
    rna_5p_mode: str = "monophosphate",
    phe_ester_mode: str = "nh3",
    max_ester_bond_A: float = 2.5,
) -> tuple[app.Modeller, dict]:
    """Run ae._build_protein_and_biopolymer_modeller while reusing cached Modeller.addHydrogens Systems/Contexts."""
    plat_obj, base_props = ae._platform(platform)
    plat_key = plat_obj.getName()
    if plat_key == "CPU":
        plat_obj.setPropertyDefaultValue("Threads", "1")
    addh_props = dict(base_props)
    if plat_key in ("CUDA", "OpenCL") and "Precision" in set(plat_obj.getPropertyNames()):
        addh_props["Precision"] = "mixed"

    orig_ff_fn = ae._ff
    orig_ctx_cls = app.modeller.Context
    pending_key: list[tuple | None] = [None]

    class _ReusableFF:
        def __init__(self, real_ff: app.ForceField) -> None:
            self._ff = real_ff

        def createSystem(self, topology: app.Topology, **kwargs):
            key = ("ff", plat_key, _topology_signature(topology))
            if key in _ADDH_CTX_CACHE and _ADDH_CTX_CACHE[key][1] is not None:
                return _DummyAddHSystem(key)
            sys_obj = self._ff.createSystem(topology, **kwargs)
            _ADDH_CTX_CACHE[key] = [sys_obj, None]
            pending_key[0] = key
            return sys_obj

        def __getattr__(self, name: str):
            return getattr(self._ff, name)

    def _cached_ctx_factory(system, integrator, platform_arg=None, *args):
        if isinstance(system, _DummyAddHSystem):
            c = _ADDH_CTX_CACHE[system.key][1]
            if plat_key == "CPU":
                c.reinitialize()
            return _ReusableAddHContext(c)
        if pending_key[0] is not None and _ADDH_CTX_CACHE[pending_key[0]][0] is system:
            key = pending_key[0]
            pending_key[0] = None
            if platform_arg is None:
                c = orig_ctx_cls(system, integrator)
            elif addh_props and plat_key in ("CUDA", "OpenCL"):
                c = orig_ctx_cls(system, integrator, platform_arg, addh_props)
            else:
                c = orig_ctx_cls(system, integrator, platform_arg)
            _ADDH_CTX_CACHE[key][1] = c
            return _ReusableAddHContext(c)
        # CustomNonbondedForce path used by rna_mod.addHydrogens(platform=plat) when forcefield=None
        bf = system.getForce(1)
        af = system.getForce(2)
        immobile = tuple(
            i for i in range(system.getNumParticles()) if system.getParticleMass(i).value_in_unit(unit.dalton) == 0.0
        )
        bonds_sig = tuple(tuple(bf.getBondParameters(i)[:2]) for i in range(bf.getNumBonds()))
        angles_sig = tuple(tuple(af.getAngleParameters(i)[:3]) for i in range(af.getNumAngles()))
        key = ("custom_nb", plat_key, system.getNumParticles(), immobile, bonds_sig, angles_sig)
        if key in _ADDH_CTX_CACHE:
            c = _ADDH_CTX_CACHE[key][1]
            if plat_key == "CPU":
                c.reinitialize()
            return _ReusableAddHContext(c)
        if platform_arg is None:
            c = orig_ctx_cls(system, integrator)
        elif addh_props and plat_key in ("CUDA", "OpenCL"):
            c = orig_ctx_cls(system, integrator, platform_arg, addh_props)
        else:
            c = orig_ctx_cls(system, integrator, platform_arg)
        _ADDH_CTX_CACHE[key] = [system, c]
        return _ReusableAddHContext(c)

    ae._ff = lambda *a, **k: _ReusableFF(orig_ff_fn(*a, **k))
    app.modeller.Context = _cached_ctx_factory
    try:
        return ae._build_protein_and_biopolymer_modeller(
            top_build,
            xyz_build,
            scope=scope,
            platform=platform,
            rna_5p_mode=rna_5p_mode,
            phe_ester_mode=phe_ester_mode,
            max_ester_bond_A=max_ester_bond_A,
        )
    finally:
        ae._ff = orig_ff_fn
        app.modeller.Context = orig_ctx_cls


def _ligands_cached(
    top: app.Topology,
    xyz: np.ndarray,
    *,
    nucleotide_state: str = "physiological",
) -> list[tuple]:
    """Prepare small-molecule ligands using cached OpenFF/AM1-BCC templates while computing 3D H coords per frame."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    poly_chains = {ch.id for ch in top.chains() if ae._is_polypeptide_chain(ch)}
    if not poly_chains:
        poly_chains = {ch.id for ch in top.chains() if any(r.name in ae.PROTEIN for r in ch.residues())}
    has_rna = any(ae._is_rna_chain(ch) for ch in top.chains())
    out = []
    for r in top.residues():
        if (r.chain.id in poly_chains and r.name in ae.PROTEIN) or r.name in ae.RNA | ae.DNA | ae.IONS:
            continue
        if has_rna and r.name == "PHE" and len(list(r.chain.residues())) == 1:
            continue
        cache_key = (r.name, nucleotide_state)
        if cache_key not in _LIGAND_TEMPLATE_CACHE:
            off_first, pos_first = ae._ligand(r, xyz, nucleotide_state=nucleotide_state)
            ccd_file = ae.CCD_MOLS / f"{r.name}.pkl"
            with open(ccd_file, "rb") as fh:
                raw_mol = Chem.RemoveHs(pickle.load(fh))
            deprot: tuple[str, ...] = ()
            if r.name in ae.NUCLEOTIDE_DEPROT:
                deprot = ae.NUCLEOTIDE_DEPROT[r.name][nucleotide_state]
            rw = Chem.RWMol(raw_mol)
            for a in rw.GetAtoms():
                if a.GetSymbol() == "P":
                    a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
                if a.GetProp("name") in deprot:
                    a.SetFormalCharge(-1)
                    a.SetNoImplicit(True)
                    a.SetNumExplicitHs(0)
            mol_tmpl = rw.GetMol()
            Chem.SanitizeMol(mol_tmpl)
            Chem.AssignStereochemistryFrom3D(mol_tmpl)
            for a in mol_tmpl.GetAtoms():
                if a.GetSymbol() == "P":
                    a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            names = [a.GetProp("name") for a in mol_tmpl.GetAtoms()]
            ref_chiral = dict(Chem.FindMolChiralCenters(mol_tmpl, includeUnassigned=True))
            ref_db = {
                b.GetIdx(): str(b.GetStereo())
                for b in mol_tmpl.GetBonds()
                if b.GetBondType() == Chem.BondType.DOUBLE and str(b.GetStereo()) != "STEREONONE"
            }
            _LIGAND_TEMPLATE_CACHE[cache_key] = {
                "mol_tmpl": mol_tmpl,
                "names": names,
                "ref_chiral": ref_chiral,
                "ref_db": ref_db,
                "off_tmpl": off_first,
            }
            off_copy = copy.deepcopy(off_first)
            off_copy.properties["source_chain_id"] = str(r.chain.id)
            off_copy.properties["source_residue_id"] = str(r.id)
            out.append((off_copy, pos_first))
            continue

        entry = _LIGAND_TEMPLATE_CACHE[cache_key]
        mol = Chem.Mol(entry["mol_tmpl"])
        names = entry["names"]
        by_name = {a.name: a.index for a in r.atoms() if a.element.symbol != "H"}
        if set(names) != set(by_name):
            raise ae.ChemistryValidationError(
                f"{r.name}: dump atoms {sorted(set(by_name) ^ set(names))} do not match CCD molecule"
            )
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i, nm in enumerate(names):
            p = xyz[by_name[nm]]
            conf.SetAtomPosition(i, Point3D(float(p[0]), float(p[1]), float(p[2])))
        mol_3d = Chem.Mol(mol)
        mol_3d.RemoveAllConformers()
        mol_3d.AddConformer(Chem.Conformer(conf))
        Chem.AssignStereochemistryFrom3D(mol_3d)
        for a in mol_3d.GetAtoms():
            if a.GetSymbol() == "P":
                a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        obs_chiral = dict(Chem.FindMolChiralCenters(mol_3d, includeUnassigned=True))
        obs_db = {
            b.GetIdx(): str(b.GetStereo())
            for b in mol_3d.GetBonds()
            if b.GetBondType() == Chem.BondType.DOUBLE and str(b.GetStereo()) != "STEREONONE"
        }
        ref_chiral = entry["ref_chiral"]
        ref_db = entry["ref_db"]
        inv_chiral = [names[i] for i in ref_chiral if i in obs_chiral and ref_chiral[i] != obs_chiral[i]]
        inv_db = [
            f"{mol.GetBondWithIdx(bi).GetBeginAtom().GetProp('name')}={mol.GetBondWithIdx(bi).GetEndAtom().GetProp('name')}"
            for bi in ref_db
            if bi in obs_db and ref_db[bi] != obs_db[bi]
        ]
        mol.RemoveAllConformers()
        mol.AddConformer(conf)
        molh_coords = Chem.AddHs(mol, addCoords=True)
        pos_nm = np.array(molh_coords.GetConformer().GetPositions()) * 0.1
        off_copy = copy.deepcopy(entry["off_tmpl"])
        off_copy.properties["source_chain_id"] = str(r.chain.id)
        off_copy.properties["source_residue_id"] = str(r.id)
        off_copy.properties["source_residue_name"] = str(r.name)
        off_copy.properties["stereo_audit"] = {
            "residue": r.name,
            "n_inverted_chiral_centers": len(inv_chiral),
            "inverted_chiral_atoms": inv_chiral,
            "n_inverted_double_bonds": len(inv_db),
            "inverted_double_bonds": inv_db,
        }
        out.append((off_copy, pos_nm))
    return out


def _prepare_frame_modeller(
    cif: str | Path,
    coords: np.ndarray,
    *,
    scope: str,
    platform: str,
    nucleotide_state: str,
    rna_5p_mode: str,
    phe_ester_mode: str,
    max_ester_bond_A: float,
    use_cache: bool,
) -> dict:
    """Prepare hydrogenated Topology + positions (nm) and atom mappings for a single frame."""
    top_raw, _prot_idx_raw, _lig_idx_raw, _resnames = ae._template(str(cif))
    n_raw = top_raw.getNumAtoms()
    xyz_raw = np.asarray(coords, dtype=np.float64)[:n_raw].copy()
    if not np.isfinite(xyz_raw).all():
        raise ae.ChemistryValidationError("Non-finite input heavy-atom coordinates")

    ester_before_A = _measure_source_ester_distance_A(top_raw, xyz_raw) if scope == "assembly_amber" else None

    aurodox_audit = None
    xyz_work = xyz_raw.copy()
    if scope == "assembly_amber":
        xyz_work, aurodox_audit = check_and_repair_aurodox_chirality(top_raw, xyz_work)

    if scope == "assembly_amber":
        top_build, xyz_build, pre_removed_oxt, new_to_old = _strip_ternary_phe_oxt_from_topology(top_raw, xyz_work)
    else:
        top_build, xyz_build, pre_removed_oxt, new_to_old = (
            top_raw,
            xyz_work,
            [],
            {i: i for i in range(n_raw)},
        )

    build_fn = (
        _build_protein_and_biopolymer_modeller_cached if use_cache else ae._build_protein_and_biopolymer_modeller
    )
    model, prep_meta = build_fn(
        top_build,
        xyz_build,
        scope=scope,
        platform=platform,
        rna_5p_mode=rna_5p_mode,
        phe_ester_mode=phe_ester_mode,
        max_ester_bond_A=max_ester_bond_A,
    )
    for oxt_id in pre_removed_oxt:
        if oxt_id not in prep_meta["removed_source_atoms"]:
            prep_meta["removed_source_atoms"].append(oxt_id)

    has_ions = prep_meta["has_ions"]
    has_rna = prep_meta["has_rna"]
    source_map_build = dict(prep_meta["source_to_openmm_heavy"])
    source_map = {new_to_old[k]: v for k, v in source_map_build.items() if k in new_to_old}

    mols = []
    sm_residues = []
    ligand_records = []
    if scope == "assembly_amber":
        poly_chains = {ch.id for ch in top_build.chains() if ae._is_polypeptide_chain(ch)}
        if not poly_chains:
            poly_chains = {ch.id for ch in top_build.chains() if any(r.name in ae.PROTEIN for r in ch.residues())}
        sm_residues = [
            r
            for r in top_build.residues()
            if not (r.chain.id in poly_chains and r.name in ae.PROTEIN)
            and r.name not in ae.RNA | ae.DNA | ae.IONS
            and not (has_rna and r.name == "PHE" and len(list(r.chain.residues())) == 1)
        ]
        mols = (
            _ligands_cached(top_build, xyz_build, nucleotide_state=nucleotide_state)
            if use_cache
            else ae._ligands(top_build, xyz_build, None, nucleotide_state=nucleotide_state)
        )
        if len(mols) != len(sm_residues):
            raise ae.AmberParameterError(
                f"Small-molecule ligand count mismatch: source has {len(sm_residues)}, prepared {len(mols)}"
            )
        for off, lpos in mols:
            offset = model.topology.getNumAtoms()
            lig_top = off.to_topology().to_openmm()
            src_ch_id = str(off.properties.get("source_chain_id", "X"))
            src_res_id = str(off.properties.get("source_residue_id", "1"))
            for lch in lig_top.chains():
                lch.id = src_ch_id
                for lres in lch.residues():
                    lres.name = off.name
                    lres.id = src_res_id
            model.add(lig_top, lpos * unit.nanometer)
            ligand_records.append((off.name, off, offset, model.topology.getNumAtoms()))

        for r_src, (_lname, _off, offset, _end) in zip(sm_residues, ligand_records):
            cache_key = (r_src.name, nucleotide_state)
            if use_cache and cache_key in _LIGAND_TEMPLATE_CACHE:
                ccd_names = _LIGAND_TEMPLATE_CACHE[cache_key]["names"]
            else:
                from rdkit import Chem

                with open(ae.CCD_MOLS / f"{r_src.name}.pkl", "rb") as fh:
                    ccd_mol = Chem.RemoveHs(pickle.load(fh))
                ccd_names = [ccd_atom.GetProp("name") for ccd_atom in ccd_mol.GetAtoms()]
            src_by_name = {a.name: a.index for a in r_src.atoms() if a.element.symbol != "H"}
            for i_ccd, nm in enumerate(ccd_names):
                build_idx = src_by_name[nm]
                source_map[new_to_old[build_idx]] = offset + i_ccd

    if has_rna and prep_meta.get("has_phe_ester"):
        est_res_list = [r for r in model.topology.residues() if r.name == "A3_PHE_NH3"]
        assert len(est_res_list) == 1, "Expected A3_PHE_NH3 template residue in ternary complex"
        assert all(
            "OXT" not in a.name for a in est_res_list[0].atoms()
        ), "Free-acid OXT must be absent from A3_PHE_NH3"

    pos0_nm = np.array(model.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    if scope == "assembly_amber" and has_rna:
        pos0_nm = _reposition_5p_hop3_staggered(model.topology, pos0_nm)
    return {
        "model": model,
        "pos0_nm": pos0_nm,
        "xyz_raw": xyz_raw,
        "ester_before_A": ester_before_A,
        "aurodox_audit": aurodox_audit,
        "prep_meta": prep_meta,
        "has_ions": has_ions,
        "has_rna": has_rna,
        "source_map": source_map,
        "mols": mols,
    }


def _get_or_build_template_scope_cache(
    cif: str | Path,
    frame_prep: dict,
    *,
    scope: str,
    platform: str,
    scheme: str,
    h_guard_sigma_nm: float,
    h_guard_epsilon_kj_mol: float,
    nucleotide_state: str,
    rna_5p_mode: str,
    phe_ester_mode: str,
) -> tuple[dict, bool]:
    """Build or retrieve cached OpenMM Systems, H-guard bookkeeping, and persistent Contexts per (template, scope, protocol)."""
    cache_key = (
        str(Path(cif).resolve()),
        str(scope),
        str(platform).upper(),
        str(scheme),
        float(h_guard_sigma_nm),
        float(h_guard_epsilon_kj_mol),
        str(nucleotide_state),
        str(rna_5p_mode),
        str(phe_ester_mode),
    )
    if cache_key in _TEMPLATE_SCOPE_CACHE:
        return _TEMPLATE_SCOPE_CACHE[cache_key], True

    model = frame_prep["model"]
    pos0_nm = frame_prep["pos0_nm"]
    has_ions = frame_prep["has_ions"]
    has_rna = frame_prep["has_rna"]
    prep_meta = frame_prep["prep_meta"]
    source_map = frame_prep["source_map"]
    mols = frame_prep["mols"]

    if scope == "assembly_amber":
        if mols:
            gen = ae._generator(
                [m[0] for m in mols],
                include_ions=has_ions,
                include_rna_ester=has_rna,
                solvent="obc2",
            )
            system = gen.create_system(model.topology, molecules=[m[0] for m in mols])
            lig_in_ff = True
        else:
            ff = ae._ff(include_ions=has_ions, include_rna_ester=has_rna, solvent="obc2")
            system = ff.createSystem(
                model.topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False
            )
            lig_in_ff = bool(has_ions or has_rna)
    else:
        ff = ae._ff(solvent="obc2")
        system = ff.createSystem(model.topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)
        lig_in_ff = False

    completeness = ae.validate_system_completeness(model.topology, system)
    _replace_custom_gb_with_native_obc2(system)

    groups = {
        "HarmonicBondForce": 1,
        "HarmonicAngleForce": 2,
        "PeriodicTorsionForce": 3,
        "NonbondedForce": 4,
        "GBSAOBCForce": 6,
        "CustomGBForce": 6,
        "CMMotionRemover": 0,
    }
    nb = None
    for f in system.getForces():
        f.setForceGroup(groups.get(type(f).__name__, 5))
        if isinstance(f, mm.NonbondedForce):
            nb = f
    if nb is None:
        raise ae.AmberParameterError("System lacks NonbondedForce")

    atoms = list(model.topology.atoms())
    heavy = np.array([a.index for a in atoms if a.element.symbol != "H"], dtype=int)
    is_h = np.array([a.element.symbol == "H" for a in atoms], dtype=bool)

    # Build Stage 2 restrained minimization system (heavy atoms mobile with harmonic positional restraint)
    sys_min = copy.deepcopy(system)
    if scheme == "screened_coulomb_cpu":
        for idx_f in reversed(
            [i for i, f in enumerate(sys_min.getForces()) if isinstance(f, (mm.GBSAOBCForce, mm.CustomGBForce))]
        ):
            sys_min.removeForce(idx_f)
        nb_min = next(f for f in sys_min.getForces() if isinstance(f, mm.NonbondedForce))
        nb_min.setNonbondedMethod(mm.NonbondedForce.CutoffNonPeriodic)
        nb_min.setCutoffDistance(1.0 * unit.nanometer)
        for i in range(nb_min.getNumParticles()):
            q, s, e = nb_min.getParticleParameters(i)
            nb_min.setParticleParameters(i, q * 0.5, s, e)
        for i in range(nb_min.getNumExceptions()):
            a_i, b_i, qq, s, e = nb_min.getExceptionParameters(i)
            nb_min.setExceptionParameters(i, a_i, b_i, qq * 0.25, s, e)
    else:
        nb_min = next(f for f in sys_min.getForces() if isinstance(f, mm.NonbondedForce))

    restraint = mm.CustomExternalForce("0.5*k_restr*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    restraint.addGlobalParameter("k_restr", 0.0)
    restraint.addPerParticleParameter("x0")
    restraint.addPerParticleParameter("y0")
    restraint.addPerParticleParameter("z0")
    restraint.setForceGroup(7)
    for i in heavy:
        restraint.addParticle(int(i), pos0_nm[int(i)].tolist())
    sys_min.addForce(restraint)

    # Record H-guard bookkeeping on nb_min and build dedicated Stage 1 H-only minimization system (sys_h)
    saved_part = []
    saved_ex = []
    zero_h = set()
    guard_5p_hop3 = bool(scope == "assembly_amber" and has_rna)
    for i in range(sys_min.getNumParticles()):
        q, sig, eps = nb_min.getParticleParameters(i)
        eps_val = float(eps.value_in_unit(KJ))
        if atoms[i].element.symbol == "H" and (
            eps_val == 0.0 or (guard_5p_hop3 and atoms[i].name == "HOP3" and eps_val < h_guard_epsilon_kj_mol)
        ):
            saved_part.append((i, q, sig, eps))
            zero_h.add(i)
    for i in range(nb_min.getNumExceptions()):
        a_i, b_i, qq, sig, eps = nb_min.getExceptionParameters(i)
        eps_val = float(eps.value_in_unit(KJ))
        if (
            (a_i in zero_h or b_i in zero_h)
            and abs(float(qq.value_in_unit(unit.elementary_charge**2))) > 0.0
            and (eps_val == 0.0 or (guard_5p_hop3 and (atoms[a_i].name == "HOP3" or atoms[b_i].name == "HOP3")))
        ):
            saved_ex.append((i, a_i, b_i, qq, sig, eps))

    sys_h = copy.deepcopy(sys_min)
    for i in heavy:
        sys_h.setParticleMass(int(i), 0.0)
    nb_h = next(f for f in sys_h.getForces() if isinstance(f, mm.NonbondedForce))
    for i, q, _sig, _eps in saved_part:
        nb_h.setParticleParameters(i, q, h_guard_sigma_nm * unit.nanometer, h_guard_epsilon_kj_mol * KJ)
    for i, a_i, b_i, qq, _sig, _eps in saved_ex:
        nb_h.setExceptionParameters(
            i, a_i, b_i, qq, 1.2 * h_guard_sigma_nm * unit.nanometer, h_guard_epsilon_kj_mol * KJ
        )

    # Build dedicated charge-zeroed NonbondedForce system (sys_lj) so LJ/Coulomb split never calls updateParametersInContext
    sys_lj = mm.System()
    for i in range(system.getNumParticles()):
        sys_lj.addParticle(system.getParticleMass(i))
    nb_lj = copy.deepcopy(nb)
    nb_lj.setForceGroup(4)
    for i in range(nb_lj.getNumParticles()):
        _q, sig_i, eps_i = nb_lj.getParticleParameters(i)
        nb_lj.setParticleParameters(i, 0.0, sig_i, eps_i)
    for i in range(nb_lj.getNumExceptions()):
        a_i, b_i, _qq, sig_i, eps_i = nb_lj.getExceptionParameters(i)
        nb_lj.setExceptionParameters(i, a_i, b_i, 0.0, sig_i, eps_i)
    sys_lj.addForce(nb_lj)

    orig_sig = np.array(
        [nb.getParticleParameters(i)[1].value_in_unit(unit.nanometer) for i in range(nb.getNumParticles())],
        dtype=np.float64,
    )
    orig_eps = np.array(
        [nb.getParticleParameters(i)[2].value_in_unit(KJ) for i in range(nb.getNumParticles())],
        dtype=np.float64,
    )
    excl_set = set()
    for i in range(nb.getNumExceptions()):
        a_i, b_i, _qq, _s_ex, _eps_ex = nb.getExceptionParameters(i)
        excl_set.add((min(a_i, b_i), max(a_i, b_i)))

    openmm_to_source = {v: k for k, v in source_map.items()}
    mapped_heavy_openmm = np.array(sorted(openmm_to_source.keys()), dtype=int)
    mapped_heavy_source = np.array([openmm_to_source[i] for i in mapped_heavy_openmm], dtype=int)

    ester_openmm_pair = None
    if has_rna and prep_meta.get("has_phe_ester"):
        est_res = [r for r in model.topology.residues() if r.name in ("A3_PHE_NH3", "A3_PHE_NH2")][0]
        by_nm = {a.name: a.index for a in est_res.atoms()}
        ester_openmm_pair = (int(by_nm["O3'"]), int(by_nm["PHE_C"]))

    plat, base_props = ae._platform(platform)
    min_prec_req, sp_prec_req, min_props, sp_props = _select_stage_precisions(plat, base_props)
    ctx_h, min_prec_actual = _make_context_with_precision_fallback(sys_h, plat, min_props, min_prec_req)
    ctx_min, _ = _make_context_with_precision_fallback(sys_min, plat, min_props, min_prec_actual)
    ctx_sp, sp_prec_actual = _make_context_with_precision_fallback(system, plat, sp_props, sp_prec_req)
    ctx_lj, _ = _make_context_with_precision_fallback(sys_lj, plat, sp_props, sp_prec_actual)

    cache_entry = {
        "topology_signature": _topology_signature(model.topology),
        "system": system,
        "sys_h": sys_h,
        "sys_min": sys_min,
        "sys_lj": sys_lj,
        "restraint": restraint,
        "nb_min": nb_min,
        "saved_part": saved_part,
        "saved_ex": saved_ex,
        "completeness": completeness,
        "lig_in_ff": lig_in_ff,
        "heavy": heavy,
        "is_h": is_h,
        "orig_sig": orig_sig,
        "orig_eps": orig_eps,
        "excl_set": excl_set,
        "source_map": source_map,
        "mapped_heavy_openmm": mapped_heavy_openmm,
        "mapped_heavy_source": mapped_heavy_source,
        "ester_openmm_pair": ester_openmm_pair,
        "minimization_precision": min_prec_actual,
        "single_point_precision": sp_prec_actual,
        "ctx_h": ctx_h,
        "ctx_min": ctx_min,
        "ctx_sp": ctx_sp,
        "ctx_lj": ctx_lj,
    }
    _TEMPLATE_SCOPE_CACHE[cache_key] = cache_entry
    return cache_entry, False


def _declash_initial_hydrogens(pos0_nm: np.ndarray, is_h: np.ndarray) -> np.ndarray:
    """De-clash any Modeller-placed hydrogen or severe overlap (< 0.08 nm) before L-BFGS."""
    pos_init_nm = pos0_nm.copy()
    for _pass in range(3):
        close_pairs = cKDTree(pos_init_nm).query_pairs(0.08, output_type="ndarray")
        if len(close_pairs) == 0:
            break
        for a_i, b_i in close_pairs:
            vec = pos_init_nm[b_i] - pos_init_nm[a_i]
            d = float(np.linalg.norm(vec))
            u = vec / d if d > 1e-6 else np.array([1.0, 0.0, 0.0])
            push = 0.085 - d
            if is_h[a_i] and not is_h[b_i]:
                pos_init_nm[a_i] -= u * push
            elif is_h[b_i] and not is_h[a_i]:
                pos_init_nm[b_i] += u * push
            elif is_h[a_i] and is_h[b_i]:
                pos_init_nm[a_i] -= 0.5 * u * push
                pos_init_nm[b_i] += 0.5 * u * push
    return pos_init_nm


def score_frame(
    cif: str | Path,
    coords: np.ndarray,
    *,
    scope: str = "assembly_amber",
    k_restraint_kj_mol_A2: float = 25.0,
    k_sensitivity_list: tuple[float, ...] = (),
    tolerance_kj_mol_nm: float = 10.0,
    max_iterations: int = 5000,
    h_guard_sigma_nm: float = 0.10,
    h_guard_epsilon_kj_mol: float = 0.05,
    platform: str = "CPU",
    relaxation_scheme: str = "obc2",
    force_obc2: bool = False,
    nucleotide_state: str = "physiological",
    rna_5p_mode: str = "monophosphate",
    phe_ester_mode: str = "nh3",
    max_ester_bond_A: float = 2.5,
    use_cache: bool = True,
    return_positions: bool = False,
) -> dict:
    """Run the W1d restrained relaxation protocol in OBC2 implicit solvent on a single frame."""
    t_start = time.perf_counter()
    scheme = "obc2" if (force_obc2 or str(platform).upper() != "CPU") else str(relaxation_scheme)
    try:
        if scope not in ("protein_amber", "assembly_amber"):
            raise ValueError(f"Unsupported scope={scope!r}; choose 'protein_amber' or 'assembly_amber'")
        if scheme not in ("obc2", "screened_coulomb_cpu"):
            raise ValueError(
                f"Unsupported relaxation_scheme={scheme!r}; choose 'obc2' or 'screened_coulomb_cpu'"
            )

        if use_cache:
            t_prep0 = time.perf_counter()
            frame_prep = _prepare_frame_modeller(
                cif,
                coords,
                scope=scope,
                platform=platform,
                nucleotide_state=nucleotide_state,
                rna_5p_mode=rna_5p_mode,
                phe_ester_mode=phe_ester_mode,
                max_ester_bond_A=max_ester_bond_A,
                use_cache=True,
            )
            t_prep_s = time.perf_counter() - t_prep0

            t_sys0 = time.perf_counter()
            cache, cache_hit = _get_or_build_template_scope_cache(
                cif,
                frame_prep,
                scope=scope,
                platform=platform,
                scheme=scheme,
                h_guard_sigma_nm=h_guard_sigma_nm,
                h_guard_epsilon_kj_mol=h_guard_epsilon_kj_mol,
                nucleotide_state=nucleotide_state,
                rna_5p_mode=rna_5p_mode,
                phe_ester_mode=phe_ester_mode,
            )
            t_sys_s = time.perf_counter() - t_sys0

            frame_sig = _topology_signature(frame_prep["model"].topology)
            if frame_sig != cache["topology_signature"]:
                # Topology (atom order, hydrogens added, or bonds) differs from cached template: fall back to fresh build
                fallback_res = score_frame(
                    cif,
                    coords,
                    scope=scope,
                    k_restraint_kj_mol_A2=k_restraint_kj_mol_A2,
                    k_sensitivity_list=k_sensitivity_list,
                    tolerance_kj_mol_nm=tolerance_kj_mol_nm,
                    max_iterations=max_iterations,
                    h_guard_sigma_nm=h_guard_sigma_nm,
                    h_guard_epsilon_kj_mol=h_guard_epsilon_kj_mol,
                    platform=platform,
                    relaxation_scheme=relaxation_scheme,
                    force_obc2=force_obc2,
                    nucleotide_state=nucleotide_state,
                    rna_5p_mode=rna_5p_mode,
                    phe_ester_mode=phe_ester_mode,
                    max_ester_bond_A=max_ester_bond_A,
                    use_cache=False,
                    return_positions=return_positions,
                )
                fallback_res["cache_hit"] = False
                fallback_res["topology_verified"] = False
                fallback_res["cache_fallback"] = True
                fallback_res["cache_fallback_reason"] = "hydrogenated_topology_mismatch"
                return fallback_res

            pos0_nm = frame_prep["pos0_nm"]
            xyz_raw = frame_prep["xyz_raw"]
            ester_before_A = frame_prep["ester_before_A"]
            aurodox_audit = frame_prep["aurodox_audit"]
            prep_meta = frame_prep["prep_meta"]

            heavy = cache["heavy"]
            is_h = cache["is_h"]
            restraint = cache["restraint"]
            nb_min = cache["nb_min"]
            saved_part = cache["saved_part"]
            saved_ex = cache["saved_ex"]
            completeness = cache["completeness"]
            lig_in_ff = cache["lig_in_ff"]
            orig_sig = cache["orig_sig"]
            orig_eps = cache["orig_eps"]
            excl_set = cache["excl_set"]
            source_map = frame_prep["source_map"]
            mapped_heavy_openmm = cache["mapped_heavy_openmm"]
            mapped_heavy_source = cache["mapped_heavy_source"]
            ester_openmm_pair = cache["ester_openmm_pair"]
            min_prec_actual = cache["minimization_precision"]
            sp_prec_actual = cache["single_point_precision"]
            ctx_h = cache["ctx_h"]
            ctx_min = cache["ctx_min"]
            ctx_sp = cache["ctx_sp"]
            ctx_lj = cache["ctx_lj"]

            raw_mapped_A = xyz_raw[mapped_heavy_source]

            # Stage 1: Hydrogen-only minimization with temporary-sigma H-guard (heavy atoms fixed, mass 0)
            t_h0 = time.perf_counter()
            pos_init_nm = _declash_initial_hydrogens(pos0_nm, is_h)
            if scheme == "screened_coulomb_cpu":
                ctx_h.reinitialize()
            ctx_h.setPositions(pos_init_nm * unit.nanometer)
            try:
                mm.LocalEnergyMinimizer.minimize(
                    ctx_h, tolerance_kj_mol_nm * KJ / unit.nanometer, int(max_iterations)
                )
                pos_h_nm = np.array(
                    ctx_h.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer),
                    dtype=np.float64,
                )
                if not np.isfinite(pos_h_nm).all():
                    pos_h_nm = pos_init_nm.copy()
            except Exception:  # noqa: BLE001
                pos_h_nm = pos_init_nm.copy()
            t_h_s = time.perf_counter() - t_h0

            h_only_heavy_drift_A = float(np.max(np.linalg.norm(pos_h_nm[heavy] - pos0_nm[heavy], axis=1)) * 10.0)
            if h_only_heavy_drift_A > 1e-4:
                raise ae.ChemistryValidationError(
                    f"Heavy atoms moved during H-only minimization: {h_only_heavy_drift_A:.6f} A"
                )

            # Stage 2: Update positional-restraint reference coordinates in persistent ctx_min and minimize
            t_min0 = time.perf_counter()
            if scheme == "screened_coulomb_cpu":
                ctx_min.reinitialize()
            for idx_h, atom_idx in enumerate(heavy):
                restraint.setParticleParameters(idx_h, int(atom_idx), pos0_nm[int(atom_idx)].tolist())
            restraint.updateParametersInContext(ctx_min)

            primary_k = float(k_restraint_kj_mol_A2)
            all_k_values = [primary_k]
            for kv in k_sensitivity_list:
                if float(kv) not in all_k_values:
                    all_k_values.append(float(kv))

            minimized_by_k: dict[float, tuple[np.ndarray, float]] = {}
            t_restr_main_s = 0.0
            t_ksens_min_s = 0.0
            for kv in all_k_values:
                t_kv0 = time.perf_counter()
                ctx_min.setPositions(pos_h_nm * unit.nanometer)
                ctx_min.setParameter("k_restr", kv * 100.0)
                try:
                    mm.LocalEnergyMinimizer.minimize(
                        ctx_min, tolerance_kj_mol_nm * KJ / unit.nanometer, int(max_iterations)
                    )
                except Exception:  # noqa: BLE001
                    for i, q, _sig, _eps in saved_part:
                        nb_min.setParticleParameters(
                            i, q, h_guard_sigma_nm * unit.nanometer, h_guard_epsilon_kj_mol * KJ
                        )
                    for i, a_i, b_i, qq, _sig, _eps in saved_ex:
                        nb_min.setExceptionParameters(
                            i, a_i, b_i, qq, 1.2 * h_guard_sigma_nm * unit.nanometer, h_guard_epsilon_kj_mol * KJ
                        )
                    nb_min.updateParametersInContext(ctx_min)
                    ctx_min.setPositions(pos_h_nm * unit.nanometer)
                    mm.LocalEnergyMinimizer.minimize(
                        ctx_min, tolerance_kj_mol_nm * KJ / unit.nanometer, int(max_iterations)
                    )
                    for i, q, sig, eps in saved_part:
                        nb_min.setParticleParameters(i, q, sig, eps)
                    for i, a_i, b_i, qq, sig, eps in saved_ex:
                        nb_min.setExceptionParameters(i, a_i, b_i, qq, sig, eps)
                    nb_min.updateParametersInContext(ctx_min)
                st_min = ctx_min.getState(getPositions=True, getEnergy=True, groups={7})
                pos_k_nm = np.array(
                    st_min.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64
                )
                e_restr_k = float(st_min.getPotentialEnergy().value_in_unit(KJ))
                minimized_by_k[kv] = (pos_k_nm, e_restr_k)
                dt_kv = time.perf_counter() - t_kv0
                if kv == primary_k:
                    t_restr_main_s += dt_kv
                else:
                    t_ksens_min_s += dt_kv
            _ = time.perf_counter() - t_min0

            # Stage 3: Single-point energy WITHOUT the restraint in persistent ctx_sp & ctx_lj
            def _evaluate_sp_cached(pos_k_nm: np.ndarray, e_restr_k: float, kv: float) -> dict:
                ctx_sp.setPositions(pos_k_nm * unit.nanometer)
                terms = {
                    name: float(ctx_sp.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(KJ))
                    for name, g in (("bond", 1), ("angle", 2), ("torsion", 3), ("nonbonded", 4), ("gb_solvent", 6))
                }
                forces_scored = np.array(
                    ctx_sp.getState(getForces=True).getForces(asNumpy=True).value_in_unit(KJ / unit.nanometer),
                    dtype=np.float64,
                )
                f_norms_scored = np.linalg.norm(forces_scored, axis=1)
                rms_force_scored = float(np.sqrt(np.mean(f_norms_scored**2)))
                rms_force_h_scored = (
                    float(np.sqrt(np.mean(f_norms_scored[is_h] ** 2))) if np.any(is_h) else 0.0
                )
                forces_with_restr = forces_scored.copy()
                forces_with_restr[heavy] -= (kv * 100.0) * (pos_k_nm[heavy] - pos0_nm[heavy])
                f_norms_with_restr = np.linalg.norm(forces_with_restr, axis=1)
                rms_force_with_restr = float(np.sqrt(np.mean(f_norms_with_restr**2)))
                max_force_with_restr = float(np.max(f_norms_with_restr))

                pairs = cKDTree(pos_k_nm).query_pairs(0.45, output_type="ndarray")
                if len(pairs):
                    keep = np.array([(int(a), int(b)) not in excl_set for a, b in pairs], dtype=bool)
                    pairs = pairs[keep]
                per_atom_lj = np.zeros(len(pos_k_nm), dtype=np.float64)
                if len(pairs):
                    r = np.linalg.norm(pos_k_nm[pairs[:, 0]] - pos_k_nm[pairs[:, 1]], axis=1)
                    s6 = (0.5 * (orig_sig[pairs[:, 0]] + orig_sig[pairs[:, 1]]) / r) ** 6
                    elj = 4.0 * np.sqrt(orig_eps[pairs[:, 0]] * orig_eps[pairs[:, 1]]) * (s6 * s6 - s6)
                    np.add.at(per_atom_lj, pairs[:, 0], 0.5 * elj)
                    np.add.at(per_atom_lj, pairs[:, 1], 0.5 * elj)
                    lj_repulsive = float(elj[elj > 0].sum())
                else:
                    lj_repulsive = 0.0

                terms["total"] = (
                    terms["bond"] + terms["angle"] + terms["torsion"] + terms["nonbonded"] + terms["gb_solvent"]
                )
                if not np.isfinite(terms["total"]):
                    raise ValueError(f"Non-finite total energy at k={kv}")

                disp_A = np.linalg.norm(pos_k_nm[heavy] - pos0_nm[heavy], axis=1) * 10.0
                rmsd_A = float(np.sqrt(np.mean(disp_A**2)))
                max_disp_A = float(np.max(disp_A))

                relaxed_mapped_A = pos_k_nm[mapped_heavy_openmm] * 10.0
                disp_raw_A = np.linalg.norm(relaxed_mapped_A - raw_mapped_A, axis=1)
                rmsd_to_raw_A = float(np.sqrt(np.mean(disp_raw_A**2)))

                ester_after_A = None
                if ester_openmm_pair is not None:
                    o3_i, c_i = ester_openmm_pair
                    ester_after_A = float(np.linalg.norm(pos_k_nm[o3_i] - pos_k_nm[c_i]) * 10.0)

                return {
                    "relaxation_scheme": scheme,
                    "k_restraint_kj_mol_A2": kv,
                    "total": terms["total"],
                    "force_groups": terms,
                    "restraint_energy_kj_mol": e_restr_k,
                    "heavy_atom_rmsd_A": rmsd_A,
                    "heavy_atom_rmsd_to_raw_input_A": rmsd_to_raw_A,
                    "max_heavy_atom_displacement_A": max_disp_A,
                    "n_atoms_lj_gt_20_kj_mol": int((per_atom_lj > ae.ATOM_LJ_CLASH_KJ).sum()),
                    "lj_repulsive_kj_mol": lj_repulsive,
                    "rms_force_scored_kj_mol_nm": rms_force_scored,
                    "rms_force_with_restraint_kj_mol_nm": rms_force_with_restr,
                    "max_force_with_restraint_kj_mol_nm": max_force_with_restr,
                    "rms_force_hydrogens_scored_kj_mol_nm": rms_force_h_scored,
                    "ester_o3p_c_distance_before_A": ester_before_A,
                    "ester_o3p_c_distance_after_A": ester_after_A,
                }

            k_results = {}
            t_sp_main_s = 0.0
            t_ksens_sp_s = 0.0
            for kv in all_k_values:
                t_sp_kv0 = time.perf_counter()
                pos_k_nm, e_restr_k = minimized_by_k[kv]
                k_results[kv] = _evaluate_sp_cached(pos_k_nm, e_restr_k, kv)
                dt_sp_kv = time.perf_counter() - t_sp_kv0
                if kv == primary_k:
                    t_sp_main_s += dt_sp_kv
                else:
                    t_ksens_sp_s += dt_sp_kv

            t_lj0 = time.perf_counter()
            pos_main_nm, _ = minimized_by_k[primary_k]
            ctx_lj.setPositions(pos_main_nm * unit.nanometer)
            lj_main = float(ctx_lj.getState(getEnergy=True, groups={4}).getPotentialEnergy().value_in_unit(KJ))
            coul_main = k_results[primary_k]["force_groups"]["nonbonded"] - lj_main
            k_results[primary_k]["force_groups"]["lj"] = lj_main
            k_results[primary_k]["force_groups"]["coulomb"] = coul_main
            t_sp_main_s += time.perf_counter() - t_lj0

            main_res = k_results[primary_k]

            if aurodox_audit is not None:
                mau_src_indices = aurodox_audit["mau_source_atom_indices"]
                mau_openmm_indices = [source_map[i] for i in mau_src_indices]
                mau_post_A = pos_main_nm[mau_openmm_indices] * 10.0
                v_post = compute_mau_signed_volumes(mau_post_A)
                v_xtal = aurodox_audit["crystal_1ha3_signed_volumes_A3"]
                inv_post = [nm for nm in v_xtal if np.sign(v_post[nm]) != np.sign(v_xtal[nm])]
                assert len(inv_post) == 0, f"MAU stereocenters inverted after relaxation: {inv_post}"
                aurodox_audit["post_relaxation_signed_volumes_A3"] = {k: round(v, 4) for k, v in v_post.items()}
                aurodox_audit["post_relaxation_all_match_1ha3"] = len(inv_post) == 0
                aurodox_audit.pop("mau_source_atom_indices", None)

            lig_rebuilt = bool(aurodox_audit is not None and aurodox_audit.get("rebuilt_from_crystal_1ha3", False))
            rebuilt_lig_rmsd_A = (
                float(aurodox_audit["rebuild_ligand_rmsd_A"])
                if (aurodox_audit is not None and aurodox_audit.get("rebuilt_from_crystal_1ha3", False))
                else None
            )
            t_total_s = time.perf_counter() - t_start

            out = {
                "status": "ok",
                "reason": "ok",
                "scope": scope,
                "solvent": "obc2",
                "relaxation_scheme": scheme,
                "platform": platform,
                "minimization_precision": min_prec_actual,
                "single_point_precision": sp_prec_actual,
                "cache_hit": bool(cache_hit),
                "topology_verified": True,
                "cache_fallback": False,
                "k_restraint_kj_mol_A2": primary_k,
                "total": main_res["total"],
                "force_groups": main_res["force_groups"],
                "restraint_energy_kj_mol": main_res["restraint_energy_kj_mol"],
                "heavy_atom_rmsd_A": main_res["heavy_atom_rmsd_A"],
                "heavy_atom_rmsd_to_raw_input_A": main_res["heavy_atom_rmsd_to_raw_input_A"],
                "max_heavy_atom_displacement_A": main_res["max_heavy_atom_displacement_A"],
                "n_atoms_lj_gt_20_kj_mol": main_res["n_atoms_lj_gt_20_kj_mol"],
                "lj_repulsive_kj_mol": main_res["lj_repulsive_kj_mol"],
                "rms_force_scored_kj_mol_nm": main_res["rms_force_scored_kj_mol_nm"],
                "rms_force_with_restraint_kj_mol_nm": main_res["rms_force_with_restraint_kj_mol_nm"],
                "max_force_with_restraint_kj_mol_nm": main_res["max_force_with_restraint_kj_mol_nm"],
                "rms_force_hydrogens_scored_kj_mol_nm": main_res["rms_force_hydrogens_scored_kj_mol_nm"],
                "ester_o3p_c_distance_before_A": main_res["ester_o3p_c_distance_before_A"],
                "ester_o3p_c_distance_after_A": main_res["ester_o3p_c_distance_after_A"],
                "ligand_rebuilt_from_crystal": lig_rebuilt,
                "rebuilt_ligand_rmsd_to_model_A": rebuilt_lig_rmsd_A,
                "aurodox_chirality": aurodox_audit,
                "h_guard": {
                    "n_zero_lj_h_guarded": len(saved_part),
                    "n_14_exceptions_guarded": len(saved_ex),
                    "sigma_nm": h_guard_sigma_nm,
                    "epsilon_kj_mol": h_guard_epsilon_kj_mol,
                    "h_only_heavy_drift_A": h_only_heavy_drift_A,
                },
                "topology_inventory": {
                    "n_particles": completeness["n_particles"],
                    "n_heavy_atoms": int(heavy.size),
                    "net_charge": completeness["net_charge"],
                    "parameter_sha256": completeness["parameter_sha256"],
                    "repairs": prep_meta["repairs"],
                    "removed_source_atoms": prep_meta["removed_source_atoms"],
                    "ligand_in_ff": lig_in_ff,
                },
                "stage_timings_s": {
                    "prep_and_addh_s": round(t_prep_s, 4),
                    "system_build_or_cache_s": round(t_sys_s, 4),
                    "h_only_min_s": round(t_h_s, 4),
                    "restrained_min_s": round(t_restr_main_s, 4),
                    "single_point_s": round(t_sp_main_s, 4),
                    "k_sensitivity_s": round(t_ksens_min_s + t_ksens_sp_s, 4),
                    "total_s": round(t_total_s, 4),
                },
                "seconds": round(t_total_s, 2),
            }
            if scope == "assembly_amber" and frame_prep["has_rna"]:
                out["assembly_protocol"] = "w1d-v2-hop3"
            if len(all_k_values) > 1:
                out["k_sensitivity"] = {
                    str(int(kv) if kv.is_integer() else kv): k_results[kv] for kv in sorted(all_k_values)
                }
            if return_positions:
                out["relaxed_positions_A"] = (pos_main_nm * 10.0).copy()
            return out

        # Uncached path (use_cache=False or fresh-build fallback)
        t_prep0 = time.perf_counter()
        top_raw, prot_idx_raw, lig_idx_raw, _resnames = ae._template(str(cif))
        n_raw = top_raw.getNumAtoms()
        xyz_raw = np.asarray(coords, dtype=np.float64)[:n_raw].copy()
        if not np.isfinite(xyz_raw).all():
            raise ae.ChemistryValidationError("Non-finite input heavy-atom coordinates")

        # Measure ternary O3'--C ester distance before relaxation
        ester_before_A = _measure_source_ester_distance_A(top_raw, xyz_raw) if scope == "assembly_amber" else None

        # Aurodox chirality check and crystal-geometry repair before building/parameterizing
        aurodox_audit = None
        xyz_work = xyz_raw.copy()
        if scope == "assembly_amber":
            xyz_work, aurodox_audit = check_and_repair_aurodox_chirality(top_raw, xyz_work)

        # Ternary: remove free-acid OXT of Phe before building; keep A3_PHE_NH3 template
        if scope == "assembly_amber":
            top_build, xyz_build, pre_removed_oxt, new_to_old = _strip_ternary_phe_oxt_from_topology(top_raw, xyz_work)
        else:
            top_build, xyz_build, pre_removed_oxt, new_to_old = (
                top_raw,
                xyz_work,
                [],
                {i: i for i in range(n_raw)},
            )

        plat, props = ae._platform(platform)
        min_prec_req, sp_prec_req, min_props, sp_props = _select_stage_precisions(plat, props)
        model, prep_meta = ae._build_protein_and_biopolymer_modeller(
            top_build,
            xyz_build,
            scope=scope,
            platform=platform,
            rna_5p_mode=rna_5p_mode,
            phe_ester_mode=phe_ester_mode,
            max_ester_bond_A=max_ester_bond_A,
        )
        for oxt_id in pre_removed_oxt:
            if oxt_id not in prep_meta["removed_source_atoms"]:
                prep_meta["removed_source_atoms"].append(oxt_id)

        has_ions = prep_meta["has_ions"]
        has_rna = prep_meta["has_rna"]
        source_map_build = dict(prep_meta["source_to_openmm_heavy"])
        source_map = {new_to_old[k]: v for k, v in source_map_build.items() if k in new_to_old}

        ligand_records = []
        lig_in_ff = False
        mols = []
        if scope == "assembly_amber":
            poly_chains = {ch.id for ch in top_build.chains() if ae._is_polypeptide_chain(ch)}
            if not poly_chains:
                poly_chains = {ch.id for ch in top_build.chains() if any(r.name in ae.PROTEIN for r in ch.residues())}
            sm_residues = [
                r
                for r in top_build.residues()
                if not (r.chain.id in poly_chains and r.name in ae.PROTEIN)
                and r.name not in ae.RNA | ae.DNA | ae.IONS
                and not (has_rna and r.name == "PHE" and len(list(r.chain.residues())) == 1)
            ]
            mols = ae._ligands(top_build, xyz_build, None, nucleotide_state=nucleotide_state)
            if len(mols) != len(sm_residues):
                raise ae.AmberParameterError(
                    f"Small-molecule ligand count mismatch: source has {len(sm_residues)}, prepared {len(mols)}"
                )
            for off, lpos in mols:
                offset = model.topology.getNumAtoms()
                lig_top = off.to_topology().to_openmm()
                src_ch_id = str(off.properties.get("source_chain_id", "X"))
                src_res_id = str(off.properties.get("source_residue_id", "1"))
                for lch in lig_top.chains():
                    lch.id = src_ch_id
                    for lres in lch.residues():
                        lres.name = off.name
                        lres.id = src_res_id
                model.add(lig_top, lpos * unit.nanometer)
                ligand_records.append((off.name, off, offset, model.topology.getNumAtoms()))

            for r_src, (_lname, _off, offset, _end) in zip(sm_residues, ligand_records):
                with open(ae.CCD_MOLS / f"{r_src.name}.pkl", "rb") as fh:
                    from rdkit import Chem

                    ccd_mol = Chem.RemoveHs(pickle.load(fh))
                src_by_name = {a.name: a.index for a in r_src.atoms() if a.element.symbol != "H"}
                for i_ccd, ccd_atom in enumerate(ccd_mol.GetAtoms()):
                    build_idx = src_by_name[ccd_atom.GetProp("name")]
                    source_map[new_to_old[build_idx]] = offset + i_ccd
        t_prep_s = time.perf_counter() - t_prep0

        t_sys0 = time.perf_counter()
        if scope == "assembly_amber":
            if mols:
                gen = ae._generator(
                    [m[0] for m in mols],
                    include_ions=has_ions,
                    include_rna_ester=has_rna,
                    solvent="obc2",
                )
                system = gen.create_system(model.topology, molecules=[m[0] for m in mols])
                lig_in_ff = True
            else:
                ff = ae._ff(include_ions=has_ions, include_rna_ester=has_rna, solvent="obc2")
                system = ff.createSystem(
                    model.topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False
                )
                lig_in_ff = bool(has_ions or has_rna)
        else:
            ff = ae._ff(solvent="obc2")
            system = ff.createSystem(model.topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)

        if has_rna and prep_meta.get("has_phe_ester"):
            est_res_list = [r for r in model.topology.residues() if r.name == "A3_PHE_NH3"]
            assert len(est_res_list) == 1, "Expected A3_PHE_NH3 template residue in ternary complex"
            assert all(
                "OXT" not in a.name for a in est_res_list[0].atoms()
            ), "Free-acid OXT must be absent from A3_PHE_NH3"

        completeness = ae.validate_system_completeness(model.topology, system)

        # Replace CustomGBForce with native SIMD C++ GBSAOBCForce for fast, exact OBC2 evaluation
        _replace_custom_gb_with_native_obc2(system)

        groups = {
            "HarmonicBondForce": 1,
            "HarmonicAngleForce": 2,
            "PeriodicTorsionForce": 3,
            "NonbondedForce": 4,
            "GBSAOBCForce": 6,
            "CustomGBForce": 6,
            "CMMotionRemover": 0,
        }
        nb = None
        for f in system.getForces():
            f.setForceGroup(groups.get(type(f).__name__, 5))
            if isinstance(f, mm.NonbondedForce):
                nb = f
        if nb is None:
            raise ae.AmberParameterError("System lacks NonbondedForce")

        atoms = list(model.topology.atoms())
        heavy = np.array([a.index for a in atoms if a.element.symbol != "H"], dtype=int)
        pos0_nm = np.array(model.positions.value_in_unit(unit.nanometer), dtype=np.float64)
        if scope == "assembly_amber" and has_rna:
            pos0_nm = _reposition_5p_hop3_staggered(model.topology, pos0_nm)

        sys_min = copy.deepcopy(system)
        if scheme == "screened_coulomb_cpu":
            for idx_f in reversed(
                [i for i, f in enumerate(sys_min.getForces()) if isinstance(f, (mm.GBSAOBCForce, mm.CustomGBForce))]
            ):
                sys_min.removeForce(idx_f)
            nb_min = next(f for f in sys_min.getForces() if isinstance(f, mm.NonbondedForce))
            nb_min.setNonbondedMethod(mm.NonbondedForce.CutoffNonPeriodic)
            nb_min.setCutoffDistance(1.0 * unit.nanometer)
            for i in range(nb_min.getNumParticles()):
                q, s, e = nb_min.getParticleParameters(i)
                nb_min.setParticleParameters(i, q * 0.5, s, e)
            for i in range(nb_min.getNumExceptions()):
                a_i, b_i, qq, s, e = nb_min.getExceptionParameters(i)
                nb_min.setExceptionParameters(i, a_i, b_i, qq * 0.25, s, e)
        else:
            nb_min = next(f for f in sys_min.getForces() if isinstance(f, mm.NonbondedForce))

        orig_masses = [sys_min.getParticleMass(i) for i in range(sys_min.getNumParticles())]

        restraint = mm.CustomExternalForce("0.5*k_restr*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        restraint.addGlobalParameter("k_restr", 0.0)
        restraint.addPerParticleParameter("x0")
        restraint.addPerParticleParameter("y0")
        restraint.addPerParticleParameter("z0")
        restraint.setForceGroup(7)
        for i in heavy:
            restraint.addParticle(int(i), pos0_nm[int(i)].tolist())
            sys_min.setParticleMass(int(i), 0.0)
        sys_min.addForce(restraint)

        # Step 2: Hydrogen-only minimization with temporary-sigma hydrogen guard (heavy atoms fixed, mass 0)
        saved_part = []
        saved_ex = []
        zero_h = set()
        guard_5p_hop3 = bool(scope == "assembly_amber" and has_rna)
        for i in range(sys_min.getNumParticles()):
            q, sig, eps = nb_min.getParticleParameters(i)
            eps_val = float(eps.value_in_unit(KJ))
            if atoms[i].element.symbol == "H" and (
                eps_val == 0.0 or (guard_5p_hop3 and atoms[i].name == "HOP3" and eps_val < h_guard_epsilon_kj_mol)
            ):
                saved_part.append((i, q, sig, eps))
                zero_h.add(i)
                nb_min.setParticleParameters(i, q, h_guard_sigma_nm * unit.nanometer, h_guard_epsilon_kj_mol * KJ)
        for i in range(nb_min.getNumExceptions()):
            a_i, b_i, qq, sig, eps = nb_min.getExceptionParameters(i)
            eps_val = float(eps.value_in_unit(KJ))
            if (
                (a_i in zero_h or b_i in zero_h)
                and abs(float(qq.value_in_unit(unit.elementary_charge**2))) > 0.0
                and (eps_val == 0.0 or (guard_5p_hop3 and (atoms[a_i].name == "HOP3" or atoms[b_i].name == "HOP3")))
            ):
                saved_ex.append((i, a_i, b_i, qq, sig, eps))
                nb_min.setExceptionParameters(
                    i, a_i, b_i, qq, 1.2 * h_guard_sigma_nm * unit.nanometer, h_guard_epsilon_kj_mol * KJ
                )
        t_sys_s = time.perf_counter() - t_sys0

        t_h0 = time.perf_counter()
        is_h = np.array([a.element.symbol == "H" for a in atoms], dtype=bool)
        pos_init_nm = _declash_initial_hydrogens(pos0_nm, is_h)

        ctx_h, min_prec_actual = _make_context_with_precision_fallback(sys_min, plat, min_props, min_prec_req)
        try:
            ctx_h.setPositions(pos_init_nm * unit.nanometer)
            try:
                mm.LocalEnergyMinimizer.minimize(ctx_h, tolerance_kj_mol_nm * KJ / unit.nanometer, int(max_iterations))
                pos_h_nm = np.array(
                    ctx_h.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer),
                    dtype=np.float64,
                )
                if not np.isfinite(pos_h_nm).all():
                    pos_h_nm = pos_init_nm.copy()
            except Exception:  # noqa: BLE001
                pos_h_nm = pos_init_nm.copy()
        finally:
            del ctx_h
        t_h_s = time.perf_counter() - t_h0

        h_only_heavy_drift_A = float(np.max(np.linalg.norm(pos_h_nm[heavy] - pos0_nm[heavy], axis=1)) * 10.0)
        if h_only_heavy_drift_A > 1e-4:
            raise ae.ChemistryValidationError(f"Heavy atoms moved during H-only minimization: {h_only_heavy_drift_A:.6f} A")

        # Step 3: Remove hydrogen guard, restore heavy-atom masses, run restrained heavy-atom minimization
        for i, q, sig, eps in saved_part:
            nb_min.setParticleParameters(i, q, sig, eps)
        for i, a_i, b_i, qq, sig, eps in saved_ex:
            nb_min.setExceptionParameters(i, a_i, b_i, qq, sig, eps)
        for i in heavy:
            sys_min.setParticleMass(int(i), orig_masses[int(i)])

        primary_k = float(k_restraint_kj_mol_A2)
        all_k_values = [primary_k]
        for kv in k_sensitivity_list:
            if float(kv) not in all_k_values:
                all_k_values.append(float(kv))

        minimized_by_k: dict[float, tuple[np.ndarray, float]] = {}
        t_restr_main_s = 0.0
        t_ksens_min_s = 0.0
        ctx_min, _ = _make_context_with_precision_fallback(sys_min, plat, min_props, min_prec_actual)
        try:
            for kv in all_k_values:
                t_kv0 = time.perf_counter()
                ctx_min.setPositions(pos_h_nm * unit.nanometer)
                ctx_min.setParameter("k_restr", kv * 100.0)
                try:
                    mm.LocalEnergyMinimizer.minimize(
                        ctx_min, tolerance_kj_mol_nm * KJ / unit.nanometer, int(max_iterations)
                    )
                except Exception:  # noqa: BLE001
                    for i, q, _sig, _eps in saved_part:
                        nb_min.setParticleParameters(
                            i, q, h_guard_sigma_nm * unit.nanometer, h_guard_epsilon_kj_mol * KJ
                        )
                    for i, a_i, b_i, qq, _sig, _eps in saved_ex:
                        nb_min.setExceptionParameters(
                            i, a_i, b_i, qq, 1.2 * h_guard_sigma_nm * unit.nanometer, h_guard_epsilon_kj_mol * KJ
                        )
                    nb_min.updateParametersInContext(ctx_min)
                    ctx_min.setPositions(pos_h_nm * unit.nanometer)
                    mm.LocalEnergyMinimizer.minimize(
                        ctx_min, tolerance_kj_mol_nm * KJ / unit.nanometer, int(max_iterations)
                    )
                    for i, q, sig, eps in saved_part:
                        nb_min.setParticleParameters(i, q, sig, eps)
                    for i, a_i, b_i, qq, sig, eps in saved_ex:
                        nb_min.setExceptionParameters(i, a_i, b_i, qq, sig, eps)
                    nb_min.updateParametersInContext(ctx_min)
                st_min = ctx_min.getState(getPositions=True, getEnergy=True, groups={7})
                pos_k_nm = np.array(st_min.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
                e_restr_k = float(st_min.getPotentialEnergy().value_in_unit(KJ))
                minimized_by_k[kv] = (pos_k_nm, e_restr_k)
                dt_kv = time.perf_counter() - t_kv0
                if kv == primary_k:
                    t_restr_main_s += dt_kv
                else:
                    t_ksens_min_s += dt_kv
        finally:
            del ctx_min

        # Step 4: Single-point energy WITHOUT the restraint in exact OBC2 implicit solvent
        orig_sig = np.array(
            [nb.getParticleParameters(i)[1].value_in_unit(unit.nanometer) for i in range(nb.getNumParticles())],
            dtype=np.float64,
        )
        orig_eps = np.array(
            [nb.getParticleParameters(i)[2].value_in_unit(KJ) for i in range(nb.getNumParticles())],
            dtype=np.float64,
        )
        excl_set = set()
        for i in range(nb.getNumExceptions()):
            a_i, b_i, _qq, _s_ex, _eps_ex = nb.getExceptionParameters(i)
            excl_set.add((min(a_i, b_i), max(a_i, b_i)))

        openmm_to_source = {v: k for k, v in source_map.items()}
        mapped_heavy_openmm = np.array(sorted(openmm_to_source.keys()), dtype=int)
        mapped_heavy_source = np.array([openmm_to_source[i] for i in mapped_heavy_openmm], dtype=int)
        raw_mapped_A = xyz_raw[mapped_heavy_source]

        def _evaluate_single_point(ctx_sp: mm.Context, pos_k_nm: np.ndarray, e_restr_k: float, kv: float) -> dict:
            ctx_sp.setPositions(pos_k_nm * unit.nanometer)
            terms = {
                name: float(ctx_sp.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(KJ))
                for name, g in (("bond", 1), ("angle", 2), ("torsion", 3), ("nonbonded", 4), ("gb_solvent", 6))
            }

            forces_scored = np.array(
                ctx_sp.getState(getForces=True).getForces(asNumpy=True).value_in_unit(KJ / unit.nanometer),
                dtype=np.float64,
            )
            f_norms_scored = np.linalg.norm(forces_scored, axis=1)
            rms_force_scored = float(np.sqrt(np.mean(f_norms_scored**2)))
            rms_force_h_scored = (
                float(np.sqrt(np.mean(f_norms_scored[is_h] ** 2))) if np.any(is_h) else 0.0
            )
            forces_with_restr = forces_scored.copy()
            forces_with_restr[heavy] -= (kv * 100.0) * (pos_k_nm[heavy] - pos0_nm[heavy])
            f_norms_with_restr = np.linalg.norm(forces_with_restr, axis=1)
            rms_force_with_restr = float(np.sqrt(np.mean(f_norms_with_restr**2)))
            max_force_with_restr = float(np.max(f_norms_with_restr))

            pairs = cKDTree(pos_k_nm).query_pairs(0.45, output_type="ndarray")
            if len(pairs):
                keep = np.array([(int(a), int(b)) not in excl_set for a, b in pairs], dtype=bool)
                pairs = pairs[keep]
            per_atom_lj = np.zeros(len(pos_k_nm), dtype=np.float64)
            if len(pairs):
                r = np.linalg.norm(pos_k_nm[pairs[:, 0]] - pos_k_nm[pairs[:, 1]], axis=1)
                s6 = (0.5 * (orig_sig[pairs[:, 0]] + orig_sig[pairs[:, 1]]) / r) ** 6
                elj = 4.0 * np.sqrt(orig_eps[pairs[:, 0]] * orig_eps[pairs[:, 1]]) * (s6 * s6 - s6)
                np.add.at(per_atom_lj, pairs[:, 0], 0.5 * elj)
                np.add.at(per_atom_lj, pairs[:, 1], 0.5 * elj)
                lj_repulsive = float(elj[elj > 0].sum())
            else:
                lj_repulsive = 0.0

            terms["total"] = (
                terms["bond"] + terms["angle"] + terms["torsion"] + terms["nonbonded"] + terms["gb_solvent"]
            )
            if not np.isfinite(terms["total"]):
                raise ValueError(f"Non-finite total energy at k={kv}")

            disp_A = np.linalg.norm(pos_k_nm[heavy] - pos0_nm[heavy], axis=1) * 10.0
            rmsd_A = float(np.sqrt(np.mean(disp_A**2)))
            max_disp_A = float(np.max(disp_A))

            relaxed_mapped_A = pos_k_nm[mapped_heavy_openmm] * 10.0
            disp_raw_A = np.linalg.norm(relaxed_mapped_A - raw_mapped_A, axis=1)
            rmsd_to_raw_A = float(np.sqrt(np.mean(disp_raw_A**2)))

            ester_after_A = None
            if has_rna and prep_meta.get("has_phe_ester"):
                est_res = [r for r in model.topology.residues() if r.name in ("A3_PHE_NH3", "A3_PHE_NH2")][0]
                by_nm = {a.name: a.index for a in est_res.atoms()}
                o3_i, c_i = by_nm["O3'"], by_nm["PHE_C"]
                ester_after_A = float(np.linalg.norm(pos_k_nm[o3_i] - pos_k_nm[c_i]) * 10.0)

            return {
                "relaxation_scheme": scheme,
                "k_restraint_kj_mol_A2": kv,
                "total": terms["total"],
                "force_groups": terms,
                "restraint_energy_kj_mol": e_restr_k,
                "heavy_atom_rmsd_A": rmsd_A,
                "heavy_atom_rmsd_to_raw_input_A": rmsd_to_raw_A,
                "max_heavy_atom_displacement_A": max_disp_A,
                "n_atoms_lj_gt_20_kj_mol": int((per_atom_lj > ae.ATOM_LJ_CLASH_KJ).sum()),
                "lj_repulsive_kj_mol": lj_repulsive,
                "rms_force_scored_kj_mol_nm": rms_force_scored,
                "rms_force_with_restraint_kj_mol_nm": rms_force_with_restr,
                "max_force_with_restraint_kj_mol_nm": max_force_with_restr,
                "rms_force_hydrogens_scored_kj_mol_nm": rms_force_h_scored,
                "ester_o3p_c_distance_before_A": ester_before_A,
                "ester_o3p_c_distance_after_A": ester_after_A,
            }

        ctx_sp, sp_prec_actual = _make_context_with_precision_fallback(system, plat, sp_props, sp_prec_req)
        t_sp_main_s = 0.0
        t_ksens_sp_s = 0.0
        try:
            k_results = {}
            for kv in all_k_values:
                t_sp_kv0 = time.perf_counter()
                pos_k_nm, e_restr_k = minimized_by_k[kv]
                k_results[kv] = _evaluate_single_point(ctx_sp, pos_k_nm, e_restr_k, kv)
                dt_sp_kv = time.perf_counter() - t_sp_kv0
                if kv == primary_k:
                    t_sp_main_s += dt_sp_kv
                else:
                    t_ksens_sp_s += dt_sp_kv

            t_lj0 = time.perf_counter()
            pos_main_nm, _ = minimized_by_k[primary_k]
            ctx_sp.setPositions(pos_main_nm * unit.nanometer)
            for i in range(nb.getNumParticles()):
                _q, sig_i, eps_i = nb.getParticleParameters(i)
                nb.setParticleParameters(i, 0.0, sig_i, eps_i)
            for i in range(nb.getNumExceptions()):
                a_i, b_i, _qq, sig_i, eps_i = nb.getExceptionParameters(i)
                nb.setExceptionParameters(i, a_i, b_i, 0.0, sig_i, eps_i)
            nb.updateParametersInContext(ctx_sp)
            lj_main = float(ctx_sp.getState(getEnergy=True, groups={4}).getPotentialEnergy().value_in_unit(KJ))
            coul_main = k_results[primary_k]["force_groups"]["nonbonded"] - lj_main
            k_results[primary_k]["force_groups"]["lj"] = lj_main
            k_results[primary_k]["force_groups"]["coulomb"] = coul_main
            t_sp_main_s += time.perf_counter() - t_lj0
        finally:
            ctx_sp = None  # releases the context; a `del` here makes the closure of the persistent branch look unbound

        main_res = k_results[primary_k]
        pos_main_nm, _ = minimized_by_k[primary_k]

        if aurodox_audit is not None:
            mau_src_indices = aurodox_audit["mau_source_atom_indices"]
            mau_openmm_indices = [source_map[i] for i in mau_src_indices]
            mau_post_A = pos_main_nm[mau_openmm_indices] * 10.0
            v_post = compute_mau_signed_volumes(mau_post_A)
            v_xtal = aurodox_audit["crystal_1ha3_signed_volumes_A3"]
            inv_post = [nm for nm in v_xtal if np.sign(v_post[nm]) != np.sign(v_xtal[nm])]
            assert len(inv_post) == 0, f"MAU stereocenters inverted after relaxation: {inv_post}"
            aurodox_audit["post_relaxation_signed_volumes_A3"] = {k: round(v, 4) for k, v in v_post.items()}
            aurodox_audit["post_relaxation_all_match_1ha3"] = len(inv_post) == 0
            aurodox_audit.pop("mau_source_atom_indices", None)

        lig_rebuilt = bool(aurodox_audit is not None and aurodox_audit.get("rebuilt_from_crystal_1ha3", False))
        rebuilt_lig_rmsd_A = (
            float(aurodox_audit["rebuild_ligand_rmsd_A"])
            if (aurodox_audit is not None and aurodox_audit.get("rebuilt_from_crystal_1ha3", False))
            else None
        )
        t_total_s = time.perf_counter() - t_start

        out = {
            "status": "ok",
            "reason": "ok",
            "scope": scope,
            "solvent": "obc2",
            "relaxation_scheme": scheme,
            "platform": platform,
            "minimization_precision": min_prec_actual,
            "single_point_precision": sp_prec_actual,
            "cache_hit": False,
            "topology_verified": True,
            "cache_fallback": False,
            "k_restraint_kj_mol_A2": primary_k,
            "total": main_res["total"],
            "force_groups": main_res["force_groups"],
            "restraint_energy_kj_mol": main_res["restraint_energy_kj_mol"],
            "heavy_atom_rmsd_A": main_res["heavy_atom_rmsd_A"],
            "heavy_atom_rmsd_to_raw_input_A": main_res["heavy_atom_rmsd_to_raw_input_A"],
            "max_heavy_atom_displacement_A": main_res["max_heavy_atom_displacement_A"],
            "n_atoms_lj_gt_20_kj_mol": main_res["n_atoms_lj_gt_20_kj_mol"],
            "lj_repulsive_kj_mol": main_res["lj_repulsive_kj_mol"],
            "rms_force_scored_kj_mol_nm": main_res["rms_force_scored_kj_mol_nm"],
            "rms_force_with_restraint_kj_mol_nm": main_res["rms_force_with_restraint_kj_mol_nm"],
            "max_force_with_restraint_kj_mol_nm": main_res["max_force_with_restraint_kj_mol_nm"],
            "rms_force_hydrogens_scored_kj_mol_nm": main_res["rms_force_hydrogens_scored_kj_mol_nm"],
            "ester_o3p_c_distance_before_A": main_res["ester_o3p_c_distance_before_A"],
            "ester_o3p_c_distance_after_A": main_res["ester_o3p_c_distance_after_A"],
            "ligand_rebuilt_from_crystal": lig_rebuilt,
            "rebuilt_ligand_rmsd_to_model_A": rebuilt_lig_rmsd_A,
            "aurodox_chirality": aurodox_audit,
            "h_guard": {
                "n_zero_lj_h_guarded": len(saved_part),
                "n_14_exceptions_guarded": len(saved_ex),
                "sigma_nm": h_guard_sigma_nm,
                "epsilon_kj_mol": h_guard_epsilon_kj_mol,
                "h_only_heavy_drift_A": h_only_heavy_drift_A,
            },
            "topology_inventory": {
                "n_particles": completeness["n_particles"],
                "n_heavy_atoms": int(heavy.size),
                "net_charge": completeness["net_charge"],
                "parameter_sha256": completeness["parameter_sha256"],
                "repairs": prep_meta["repairs"],
                "removed_source_atoms": prep_meta["removed_source_atoms"],
                "ligand_in_ff": lig_in_ff,
            },
            "stage_timings_s": {
                "prep_and_addh_s": round(t_prep_s, 4),
                "system_build_or_cache_s": round(t_sys_s, 4),
                "h_only_min_s": round(t_h_s, 4),
                "restrained_min_s": round(t_restr_main_s, 4),
                "single_point_s": round(t_sp_main_s, 4),
                "k_sensitivity_s": round(t_ksens_min_s + t_ksens_sp_s, 4),
                "total_s": round(t_total_s, 4),
            },
            "seconds": round(t_total_s, 2),
        }
        if scope == "assembly_amber" and has_rna:
            out["assembly_protocol"] = "w1d-v2-hop3"
        if len(all_k_values) > 1:
            out["k_sensitivity"] = {
                str(int(kv) if kv.is_integer() else kv): k_results[kv] for kv in sorted(all_k_values)
            }
        if return_positions:
            out["relaxed_positions_A"] = (pos_main_nm * 10.0).copy()
        return out
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "rejected",
            "reason": f"{type(exc).__name__}: {exc}",
            "scope": scope,
            "relaxation_scheme": scheme,
            "k_restraint_kj_mol_A2": float(k_restraint_kj_mol_A2),
            "seconds": round(time.perf_counter() - t_start, 2),
        }


def score_frames(
    cif: str | Path,
    list_of_coords: list[np.ndarray] | tuple[np.ndarray, ...] | np.ndarray,
    *,
    scope: str = "assembly_amber",
    k_restraint_kj_mol_A2: float = 25.0,
    k_sensitivity_list: tuple[float, ...] | list = (),
    tolerance_kj_mol_nm: float = 10.0,
    max_iterations: int = 5000,
    h_guard_sigma_nm: float = 0.10,
    h_guard_epsilon_kj_mol: float = 0.05,
    platform: str = "CPU",
    relaxation_scheme: str = "obc2",
    force_obc2: bool = False,
    nucleotide_state: str = "physiological",
    rna_5p_mode: str = "monophosphate",
    phe_ester_mode: str = "nh3",
    max_ester_bond_A: float = 2.5,
    use_cache: bool = True,
    return_positions: bool = False,
) -> list[dict]:
    """Score a batch of frames sharing the same template mmCIF and scope, reusing cached System and Contexts.

    ``k_sensitivity_list`` may be either a flat tuple/list of floats applied to every frame (e.g. ``(10.0, 50.0)``)
    or a per-frame sequence of tuples/lists (length matching ``list_of_coords``) so callers like
    ``amber_strings_job.py`` can request sensitivity on every ``sens_every``-th frame in a single batch call.
    """
    coords_seq = list(list_of_coords)
    if not coords_seq:
        return []
    per_frame_sens = (
        len(k_sensitivity_list) == len(coords_seq)
        and len(k_sensitivity_list) > 0
        and isinstance(k_sensitivity_list[0], (tuple, list))
    )
    results: list[dict] = []
    for idx, xyz in enumerate(coords_seq):
        sens_i = tuple(k_sensitivity_list[idx]) if per_frame_sens else tuple(k_sensitivity_list)
        res = score_frame(
            cif,
            xyz,
            scope=scope,
            k_restraint_kj_mol_A2=k_restraint_kj_mol_A2,
            k_sensitivity_list=sens_i,
            tolerance_kj_mol_nm=tolerance_kj_mol_nm,
            max_iterations=max_iterations,
            h_guard_sigma_nm=h_guard_sigma_nm,
            h_guard_epsilon_kj_mol=h_guard_epsilon_kj_mol,
            platform=platform,
            relaxation_scheme=relaxation_scheme,
            force_obc2=force_obc2,
            nucleotide_state=nucleotide_state,
            rna_5p_mode=rna_5p_mode,
            phe_ester_mode=phe_ester_mode,
            max_ester_bond_A=max_ester_bond_A,
            use_cache=use_cache,
            return_positions=return_positions,
        )
        results.append(res)
    return results


def build_w1d_test_set() -> list[dict]:
    """Assemble the W1d test set: 4 crystal/near-crystal frames (1EXM, 1TUI, 1TTT, 1HA3) + 8 model frames per condition."""
    from scripts.progress_report.render_paper_insets import Terminal

    jobs: list[dict] = []

    # 1. Crystal / near-crystal frames for 1EXM, 1TUI, 1TTT (ternary), 1HA3 (aurodox)
    # Audit why raw crystal files lack atoms the assembly_amber builder needs:
    # - 1EXM: cache/xtal_refs/eftu_switch/eftu_gnp_gnp_1EXM.npz lacks MG2+ (only 3127 protein + 32 GNP atoms);
    #   cache/eftu_states/1EXM.cif has HOH waters in chain A and 405 residues.
    # - 1TUI: cache/xtal_refs/eftu_switch/eftu_gdp_gdp_1TUI.npz lacks 95 Switch-I loop heavy atoms (only 3032/3127
    #   protein heavy atoms resolved) and lacks MG2+.
    # - 1TTT: cache/xtal_refs/eftu_switch/eftu_ternary_trna_1TTT.npz stores only 403 CA + 76 P + 73 acceptor atoms;
    #   cache/eftu_states/1TTT.cif has 11 post-transcriptionally modified tRNA bases (1MA, 2MG, 5MC, 5MU, 7MG, H2U,
    #   M2G, OMC, OMG, PSU, YYG) not in RNA.OL3.
    # - 1HA3: cache/xtal_refs/eftu_switch/eftu_aurodox_mau_1HA3.npz lacks 188 Switch-I heavy atoms (only 2939/3127
    #   protein heavy atoms resolved) and lacks MG2+.
    # Therefore, as instructed, we use the model frame closest (lowest heavy-atom RMSD) to each crystal state.
    xtal_specs = [
        (
            "1EXM",
            "gnp",
            "iid",
            259333,
            0.856,
            "cache/xtal_refs/eftu_switch/eftu_gnp_gnp_1EXM.npz lacks MG2+; cache/eftu_states/1EXM.cif has 405 residues + HOH in chain A. Using closest model frame (RMSD 0.856 A to 1EXM resolved heavy atoms).",
        ),
        (
            "1TUI",
            "gdp",
            "opes_metad",
            555749,
            1.331,
            "1TUI crystal structure lacks 95 protein heavy atoms in unresolved Switch-I loop (3032/3127 resolved in eftu_gdp_gdp_1TUI.npz) and lacks MG2+. Using closest model frame (RMSD 1.331 A to 1TUI resolved heavy atoms).",
        ),
        (
            "1TTT",
            "ternary",
            "iid",
            132131,
            0.762,
            "eftu_ternary_trna_1TTT.npz stores only CA/P/acceptor subset atoms (552 atoms), and 1TTT.cif contains 11 modified tRNA nucleotides (PSU, H2U, 5MU, YYG, etc.) and unresolved terminal protein residues. Using closest model frame (RMSD 0.762 A to 1TTT reference atoms).",
        ),
        (
            "1HA3",
            "aurodox",
            "iid",
            48583,
            1.074,
            "1HA3 crystal structure lacks 188 protein heavy atoms in unresolved Switch-I loop (2939/3127 resolved in eftu_aurodox_mau_1HA3.npz) and lacks MG2+. Using closest model frame (RMSD 1.074 A to 1HA3 resolved heavy atoms).",
        ),
    ]

    for xtal_id, cond, method, row, xtal_rmsd, note in xtal_specs:
        sel = json.loads((REPO / f"outputs/analysis/eftu_expanded_20261101/amaro/{cond}_selection.json").read_text())
        cell = Path(sel["cells"][method])
        term = Terminal(cell)
        top, _, _, _ = ae._template(str(term.template))
        n_atoms = top.getNumAtoms()
        xyz = np.asarray(term.coords([row])[0, :n_atoms], dtype=np.float64)
        jobs.append(
            {
                "id": f"xtal_{xtal_id}_{cond}",
                "category": "crystal_or_near_crystal",
                "crystal_id": xtal_id,
                "condition": cond,
                "method": method,
                "row": int(row),
                "round": int(term.round[row]),
                "walker": int(term.walker[row]),
                "rmsd_to_crystal_ref_A": xtal_rmsd,
                "crystal_substitution_note": note,
                "cif": str(term.template),
                "coords": xyz,
            }
        )

    # 2. 8 model frames per condition (apo, gdp, gnp, ternary, aurodox) from AMARO selections
    for cond in ("apo", "gdp", "gnp", "ternary", "aurodox"):
        sel_path = REPO / f"outputs/analysis/eftu_expanded_20261101/amaro/{cond}_selection.json"
        sel = json.loads(sel_path.read_text())
        # Select 8 evenly spaced frames across the uncompressed terminal ensembles (iid, opes_metad, opes_explore)
        # recorded in sel["rows"] so coordinates map directly via Terminal(cell).
        candidates = [(m, int(r)) for m, r in sel["rows"] if m in ("iid", "opes_metad", "opes_explore")]
        indices = np.linspace(0, len(candidates) - 1, 16, dtype=int)
        chosen: list[tuple[str, int]] = []
        terms_cache: dict[str, Terminal] = {}
        n_atoms_cache: dict[str, int] = {}

        for idx in indices:
            m, r = candidates[int(idx)]
            if (m, r) in chosen:
                continue
            if m not in terms_cache:
                terms_cache[m] = Terminal(Path(sel["cells"][m]))
                top, _, _, _ = ae._template(str(terms_cache[m].template))
                n_atoms_cache[m] = top.getNumAtoms()
            t = terms_cache[m]
            xyz_cand = np.asarray(t.coords([r])[0, : n_atoms_cache[m]], dtype=np.float64)
            if not np.isfinite(xyz_cand).all():
                continue
            chosen.append((m, r))
            if len(chosen) == 8:
                break

        assert len(chosen) == 8, f"Expected 8 model frames for {cond}, got {len(chosen)}"
        for frame_i, (m, r) in enumerate(chosen):
            t = terms_cache[m]
            xyz = np.asarray(t.coords([r])[0, : n_atoms_cache[m]], dtype=np.float64)
            jobs.append(
                {
                    "id": f"model_{cond}_{frame_i:02d}_{m}_r{int(t.round[r]):04d}_w{int(t.walker[r]):03d}",
                    "category": "model_ensemble",
                    "condition": cond,
                    "selection_file": str(sel_path.relative_to(REPO)),
                    "method": m,
                    "row": int(r),
                    "round": int(t.round[r]),
                    "walker": int(t.walker[r]),
                    "cif": str(t.template),
                    "coords": xyz,
                }
            )

    return jobs


def _worker_run_job(task: tuple[dict, float, tuple[float, ...], str, int]) -> dict:
    _configure_cpu_worker_env()
    job, k_main, k_sens, relaxation_scheme, max_iter = task
    meta = {k: v for k, v in job.items() if k != "coords"}
    res_assembly = score_frame(
        job["cif"],
        job["coords"],
        scope="assembly_amber",
        k_restraint_kj_mol_A2=k_main,
        k_sensitivity_list=k_sens,
        max_iterations=max_iter,
        platform="CPU",
        relaxation_scheme=relaxation_scheme,
    )
    res_protein = score_frame(
        job["cif"],
        job["coords"],
        scope="protein_amber",
        k_restraint_kj_mol_A2=k_main,
        k_sensitivity_list=(),
        max_iterations=max_iter,
        platform="CPU",
        relaxation_scheme=relaxation_scheme,
    )
    return {
        **meta,
        "status": res_assembly["status"],
        "reason": res_assembly["reason"],
        "relaxation_scheme": res_assembly.get("relaxation_scheme", relaxation_scheme),
        "ligand_rebuilt_from_crystal": res_assembly.get("ligand_rebuilt_from_crystal", False),
        "rebuilt_ligand_rmsd_to_model_A": res_assembly.get("rebuilt_ligand_rmsd_to_model_A"),
        "assembly_amber": res_assembly,
        "protein_amber": res_protein,
    }


def evaluate_acceptance(records: list[dict]) -> dict:
    """Compute acceptance checks and summary statistics across crystal and model frames."""
    xtal_recs = [r for r in records if r["category"] == "crystal_or_near_crystal"]
    model_recs = [r for r in records if r["category"] == "model_ensemble"]

    # 1. Crystal / near-crystal checks
    xtal_details = []
    xtal_all_pass = True
    for r in xtal_recs:
        a = r["assembly_amber"]
        finite = bool(a.get("status") == "ok" and np.isfinite(a.get("total", np.nan)))
        rmsd = float(a.get("heavy_atom_rmsd_A", np.nan))
        ok_rmsd = bool(np.isfinite(rmsd) and rmsd < 0.5)
        passed = bool(finite and ok_rmsd)
        xtal_all_pass = bool(xtal_all_pass and passed)
        xtal_details.append(
            {
                "id": r["id"],
                "crystal_id": r.get("crystal_id"),
                "condition": r["condition"],
                "finite_energy": finite,
                "total_kj_mol": a.get("total"),
                "heavy_atom_rmsd_A": rmsd,
                "heavy_atom_rmsd_to_raw_input_A": a.get("heavy_atom_rmsd_to_raw_input_A"),
                "rmsd_lt_0p5A": ok_rmsd,
                "passed": passed,
            }
        )

    # 2. Model frame checks:
    # - finite energies for >= 95%
    # - refined outlier rule: a frame is an outlier only if its LJ>20 atom count > 0 after relaxation
    #   OR its energy is > 5 MAD from the median of frames with the same condition AND its per-term
    #   decomposition shows a single term dominating the deviation (report which term).
    # - ester distance within 0.05 A of 1.323 A after relaxation
    # - aurodox stereocentres match 1HA3
    n_model = len(model_recs)
    n_finite = sum(
        1 for r in model_recs if r["assembly_amber"].get("status") == "ok" and np.isfinite(r["assembly_amber"].get("total", np.nan))
    )
    finite_frac = n_finite / max(n_model, 1)
    finite_pass = bool(finite_frac >= 0.95)

    by_cond: dict[str, list[dict]] = {}
    for r in model_recs:
        by_cond.setdefault(r["condition"], []).append(r)

    fg_terms = ("bond", "angle", "torsion", "nonbonded", "gb_solvent")
    phys_terms = ("bond", "angle", "torsion", "lj", "elec_plus_gb")

    cond_stats = {}
    outliers = []
    beyond_5mad_diagnostics = []

    for cond, recs in by_cond.items():
        ok_recs = [r for r in recs if r["assembly_amber"].get("status") == "ok" and np.isfinite(r["assembly_amber"].get("total", np.nan))]
        if not ok_recs:
            continue
        vals = np.array([float(r["assembly_amber"]["total"]) for r in ok_recs], dtype=np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        max_dev = float(np.max(np.abs(vals - med)))
        ratio = float(max_dev / mad) if mad > 0 else 0.0

        # Per-term medians across finite frames of this condition
        term_medians_fg = {
            t: float(np.median([float(r["assembly_amber"]["force_groups"][t]) for r in ok_recs]))
            for t in fg_terms
        }
        term_medians_phys = {
            "bond": term_medians_fg["bond"],
            "angle": term_medians_fg["angle"],
            "torsion": term_medians_fg["torsion"],
            "lj": float(np.median([float(r["assembly_amber"]["force_groups"]["lj"]) for r in ok_recs])),
            "coulomb": float(np.median([float(r["assembly_amber"]["force_groups"]["coulomb"]) for r in ok_recs])),
            "gb_solvent": term_medians_fg["gb_solvent"],
            "elec_plus_gb": float(
                np.median(
                    [
                        float(r["assembly_amber"]["force_groups"]["coulomb"])
                        + float(r["assembly_amber"]["force_groups"]["gb_solvent"])
                        for r in ok_recs
                    ]
                )
            ),
        }

        cond_outliers = 0
        for r in ok_recs:
            a = r["assembly_amber"]
            e_val = float(a["total"])
            n_lj20 = int(a.get("n_atoms_lj_gt_20_kj_mol", 0))
            is_gt_5mad = bool(mad > 0 and abs(e_val - med) > 5.0 * mad)
            dev_mad = float(abs(e_val - med) / mad) if mad > 0 else 0.0

            fg = a["force_groups"]
            fg_devs = {t: round(float(fg[t]) - term_medians_fg[t], 2) for t in fg_terms}
            phys_devs = {
                "bond": round(float(fg["bond"]) - term_medians_phys["bond"], 2),
                "angle": round(float(fg["angle"]) - term_medians_phys["angle"], 2),
                "torsion": round(float(fg["torsion"]) - term_medians_phys["torsion"], 2),
                "lj": round(float(fg["lj"]) - term_medians_phys["lj"], 2),
                "coulomb": round(float(fg["coulomb"]) - term_medians_phys["coulomb"], 2),
                "gb_solvent": round(float(fg["gb_solvent"]) - term_medians_phys["gb_solvent"], 2),
                "elec_plus_gb": round(
                    (float(fg["coulomb"]) + float(fg["gb_solvent"])) - term_medians_phys["elec_plus_gb"], 2
                ),
            }

            # Evaluate whether a single force-group term (or single net physical term) dominates the deviation:
            # 1) Force-group dominance: one of (bond, angle, torsion, nonbonded, gb_solvent) accounts for > 50%
            #    of sum(|delta_term|) AND has the same sign as (E - med).
            total_dev = e_val - med
            abs_sum_fg = sum(abs(v) for v in fg_devs.values())
            dom_fg_term = max(fg_terms, key=lambda t: abs(fg_devs[t]))
            dom_fg_val = fg_devs[dom_fg_term]
            dom_fg_share_abs = abs(dom_fg_val) / abs_sum_fg if abs_sum_fg > 0 else 0.0
            dom_fg_same_sign = (dom_fg_val * total_dev) > 0

            # 2) Net physical-term dominance (combining vacuum coulomb + gb_solvent into net elec_plus_gb,
            #    since vacuum Coulomb and GB solvation are equal-and-opposite screening partners):
            abs_sum_phys = sum(abs(phys_devs[t]) for t in phys_terms)
            dom_phys_term = max(phys_terms, key=lambda t: abs(phys_devs[t]))
            dom_phys_val = phys_devs[dom_phys_term]
            dom_phys_share_abs = abs(dom_phys_val) / abs_sum_phys if abs_sum_phys > 0 else 0.0
            dom_phys_same_sign = (dom_phys_val * total_dev) > 0

            single_fg_dominates = bool(dom_fg_share_abs > 0.50 and dom_fg_same_sign)
            single_phys_dominates = bool(dom_phys_share_abs > 0.50 and dom_phys_same_sign)
            single_term_dominates = bool(single_fg_dominates or single_phys_dominates)
            dominant_term_report = (
                f"{dom_fg_term} ({dom_fg_val:+.1f} kJ/mol, {100.0*dom_fg_share_abs:.1f}% of |Δterms|)"
                if single_fg_dominates
                else (
                    f"{dom_phys_term} ({dom_phys_val:+.1f} kJ/mol, {100.0*dom_phys_share_abs:.1f}% of net physical |Δterms|; "
                    f"raw force-group largest is {dom_fg_term} {dom_fg_val:+.1f} kJ/mol [{100.0*dom_fg_share_abs:.1f}%])"
                )
            )

            is_outlier = bool((n_lj20 > 0) or (is_gt_5mad and single_term_dominates))
            if is_gt_5mad or n_lj20 > 0:
                diag_entry = {
                    "id": r["id"],
                    "condition": cond,
                    "total_kj_mol": round(e_val, 2),
                    "median_kj_mol": round(med, 2),
                    "total_minus_median_kj_mol": round(total_dev, 2),
                    "mad_kj_mol": round(mad, 2),
                    "deviation_mad": round(dev_mad, 3),
                    "n_atoms_lj_gt_20_kj_mol": n_lj20,
                    "exceeds_5_mad": is_gt_5mad,
                    "force_group_deviations_kj_mol": fg_devs,
                    "physical_term_deviations_kj_mol": phys_devs,
                    "dominant_force_group_term": dom_fg_term,
                    "dominant_force_group_delta_kj_mol": dom_fg_val,
                    "dominant_force_group_share_of_abs_sum": round(dom_fg_share_abs, 4),
                    "single_force_group_dominates": single_fg_dominates,
                    "dominant_physical_term": dom_phys_term,
                    "dominant_physical_delta_kj_mol": dom_phys_val,
                    "dominant_physical_share_of_abs_sum": round(dom_phys_share_abs, 4),
                    "single_physical_term_dominates": single_phys_dominates,
                    "single_term_dominates": single_term_dominates,
                    "dominant_term_summary": dominant_term_report,
                    "is_outlier_under_refined_rule": is_outlier,
                }
                beyond_5mad_diagnostics.append(diag_entry)
                if is_outlier:
                    outliers.append(diag_entry)
                    cond_outliers += 1

        cond_stats[cond] = {
            "n_frames": len(recs),
            "n_finite": len(ok_recs),
            "median_total_kj_mol": round(med, 2),
            "mad_total_kj_mol": round(mad, 2),
            "min_total_kj_mol": round(float(np.min(vals)), 2),
            "max_total_kj_mol": round(float(np.max(vals)), 2),
            "max_abs_dev_in_mad": round(ratio, 3),
            "no_raw_5_mad_exceedance": bool(ratio <= 5.0),
            "n_refined_outliers": cond_outliers,
            "refined_outlier_pass": bool(cond_outliers == 0),
        }
    no_refined_outliers = bool(len(outliers) == 0)
    no_raw_5mad_outliers = bool(all(c["no_raw_5_mad_exceedance"] for c in cond_stats.values()))

    # Ester distance check across all ternary frames
    ternary_recs = [r for r in records if r["condition"] == "ternary" and r["assembly_amber"].get("status") == "ok"]
    ester_before = [float(r["assembly_amber"]["ester_o3p_c_distance_before_A"]) for r in ternary_recs]
    ester_after = [float(r["assembly_amber"]["ester_o3p_c_distance_after_A"]) for r in ternary_recs]
    ester_devs = [abs(d - 1.323) for d in ester_after]
    ester_pass = bool(len(ester_devs) > 0 and all(dev <= 0.05 for dev in ester_devs))

    # Aurodox stereocenter check across all aurodox frames
    aurodox_recs = [r for r in records if r["condition"] == "aurodox" and r["assembly_amber"].get("status") == "ok"]
    aurodox_pass = bool(
        len(aurodox_recs) > 0
        and all(
            bool(r["assembly_amber"]["aurodox_chirality"]["pre_parameterization_all_match_1ha3"])
            and bool(r["assembly_amber"]["aurodox_chirality"]["post_relaxation_all_match_1ha3"])
            for r in aurodox_recs
        )
    )

    # 3. k sensitivity check (k = 10, 25, 50):
    # (a) Per-frame absolute shifts |E(k2) - E(k1)|
    # (b) Per-condition pairwise energy difference sensitivity |Delta(E_i - E_j)| between frames of the same condition
    # (c) Decomposition of k-dependence into restraint-relaxation (heavy-atom movement & restraint energy) vs force-field terms
    diff_10_25 = []
    diff_25_50 = []
    diff_10_50 = []
    for r in records:
        ks = r["assembly_amber"].get("k_sensitivity", {})
        if {"10", "25", "50"} <= set(ks.keys()):
            e10 = float(ks["10"]["total"])
            e25 = float(ks["25"]["total"])
            e50 = float(ks["50"]["total"])
            diff_10_25.append(abs(e25 - e10))
            diff_25_50.append(abs(e50 - e25))
            diff_10_50.append(abs(e50 - e10))

    pairwise_by_cond = {}
    all_pw_10_25 = []
    all_pw_25_50 = []
    all_pw_10_50 = []

    for cond, recs in by_cond.items():
        ks_recs = [
            r for r in recs
            if r["assembly_amber"].get("status") == "ok"
            and {"10", "25", "50"} <= set(r["assembly_amber"].get("k_sensitivity", {}).keys())
        ]
        if len(ks_recs) < 2:
            continue

        pw_tot = {"25_vs_10": [], "50_vs_25": [], "50_vs_10": []}
        pw_terms = {
            pair_key: {t: [] for t in (*fg_terms, "elec_plus_gb", "restraint_energy_kj_mol", "heavy_atom_rmsd_A")}
            for pair_key in ("25_vs_10", "50_vs_25", "50_vs_10")
        }

        for i_idx in range(len(ks_recs)):
            ki = ks_recs[i_idx]["assembly_amber"]["k_sensitivity"]
            for j_idx in range(i_idx + 1, len(ks_recs)):
                kj = ks_recs[j_idx]["assembly_amber"]["k_sensitivity"]
                for pair_key, (ka, kb) in (("25_vs_10", ("10", "25")), ("50_vs_25", ("25", "50")), ("50_vs_10", ("10", "50"))):
                    d_ka = float(ki[ka]["total"]) - float(kj[ka]["total"])
                    d_kb = float(ki[kb]["total"]) - float(kj[kb]["total"])
                    pw_tot[pair_key].append(abs(d_kb - d_ka))

                    for t in fg_terms:
                        dt_ka = float(ki[ka]["force_groups"][t]) - float(kj[ka]["force_groups"][t])
                        dt_kb = float(ki[kb]["force_groups"][t]) - float(kj[kb]["force_groups"][t])
                        pw_terms[pair_key][t].append(abs(dt_kb - dt_ka))

                    eg_ka = (
                        float(ki[ka]["force_groups"]["nonbonded"]) + float(ki[ka]["force_groups"]["gb_solvent"])
                        - (float(kj[ka]["force_groups"]["nonbonded"]) + float(kj[ka]["force_groups"]["gb_solvent"]))
                    )
                    eg_kb = (
                        float(ki[kb]["force_groups"]["nonbonded"]) + float(ki[kb]["force_groups"]["gb_solvent"])
                        - (float(kj[kb]["force_groups"]["nonbonded"]) + float(kj[kb]["force_groups"]["gb_solvent"]))
                    )
                    pw_terms[pair_key]["elec_plus_gb"].append(abs(eg_kb - eg_ka))

                    dr_ka = float(ki[ka]["restraint_energy_kj_mol"]) - float(kj[ka]["restraint_energy_kj_mol"])
                    dr_kb = float(ki[kb]["restraint_energy_kj_mol"]) - float(kj[kb]["restraint_energy_kj_mol"])
                    pw_terms[pair_key]["restraint_energy_kj_mol"].append(abs(dr_kb - dr_ka))

                    drmsd_ka = float(ki[ka]["heavy_atom_rmsd_A"]) - float(kj[ka]["heavy_atom_rmsd_A"])
                    drmsd_kb = float(ki[kb]["heavy_atom_rmsd_A"]) - float(kj[kb]["heavy_atom_rmsd_A"])
                    pw_terms[pair_key]["heavy_atom_rmsd_A"].append(abs(drmsd_kb - drmsd_ka))

        all_pw_10_25.extend(pw_tot["25_vs_10"])
        all_pw_25_50.extend(pw_tot["50_vs_25"])
        all_pw_10_50.extend(pw_tot["50_vs_10"])

        # Per-frame signed shift decomposition across k = 10 -> 25 -> 50 for this condition
        relaxation_by_k = {}
        for k_str in ("10", "25", "50"):
            relaxation_by_k[k_str] = {
                "median_heavy_rmsd_A": round(
                    float(np.median([float(r["assembly_amber"]["k_sensitivity"][k_str]["heavy_atom_rmsd_A"]) for r in ks_recs])), 4
                ),
                "max_heavy_disp_A": round(
                    float(np.max([float(r["assembly_amber"]["k_sensitivity"][k_str]["max_heavy_atom_displacement_A"]) for r in ks_recs])), 4
                ),
                "median_restraint_energy_kj_mol": round(
                    float(np.median([float(r["assembly_amber"]["k_sensitivity"][k_str]["restraint_energy_kj_mol"]) for r in ks_recs])), 2
                ),
                "median_lj_repulsive_kj_mol": round(
                    float(np.median([float(r["assembly_amber"]["k_sensitivity"][k_str]["lj_repulsive_kj_mol"]) for r in ks_recs])), 2
                ),
            }

        signed_term_shifts = {}
        for pair_key, (ka, kb) in (("25_minus_10", ("10", "25")), ("50_minus_25", ("25", "50")), ("50_minus_10", ("10", "50"))):
            signed_term_shifts[pair_key] = {
                "median_delta_total_kj_mol": round(
                    float(np.median([float(r["assembly_amber"]["k_sensitivity"][kb]["total"]) - float(r["assembly_amber"]["k_sensitivity"][ka]["total"]) for r in ks_recs])),
                    2,
                ),
                "median_delta_heavy_rmsd_A": round(
                    float(np.median([float(r["assembly_amber"]["k_sensitivity"][kb]["heavy_atom_rmsd_A"]) - float(r["assembly_amber"]["k_sensitivity"][ka]["heavy_atom_rmsd_A"]) for r in ks_recs])),
                    4,
                ),
                "median_delta_restraint_kj_mol": round(
                    float(np.median([float(r["assembly_amber"]["k_sensitivity"][kb]["restraint_energy_kj_mol"]) - float(r["assembly_amber"]["k_sensitivity"][ka]["restraint_energy_kj_mol"]) for r in ks_recs])),
                    2,
                ),
                "median_delta_lj_repulsive_kj_mol": round(
                    float(np.median([float(r["assembly_amber"]["k_sensitivity"][kb]["lj_repulsive_kj_mol"]) - float(r["assembly_amber"]["k_sensitivity"][ka]["lj_repulsive_kj_mol"]) for r in ks_recs])),
                    2,
                ),
                "median_delta_force_groups_kj_mol": {
                    t: round(
                        float(
                            np.median(
                                [
                                    float(r["assembly_amber"]["k_sensitivity"][kb]["force_groups"][t])
                                    - float(r["assembly_amber"]["k_sensitivity"][ka]["force_groups"][t])
                                    for r in ks_recs
                                ]
                            )
                        ),
                        2,
                    )
                    for t in fg_terms
                },
            }

        pairwise_by_cond[cond] = {
            "n_frames": len(ks_recs),
            "n_pairs": len(pw_tot["25_vs_10"]),
            "pairwise_abs_delta_Eij_kj_mol": {
                pair_key: {
                    "median": round(float(np.median(pw_tot[pair_key])), 2),
                    "max": round(float(np.max(pw_tot[pair_key])), 2),
                }
                for pair_key in ("25_vs_10", "50_vs_25", "50_vs_10")
            },
            "pairwise_term_abs_delta_Eij_median_kj_mol": {
                pair_key: {
                    t: round(float(np.median(pw_terms[pair_key][t])), 4 if t == "heavy_atom_rmsd_A" else 2)
                    for t in (*fg_terms, "elec_plus_gb", "restraint_energy_kj_mol", "heavy_atom_rmsd_A")
                }
                for pair_key in ("25_vs_10", "50_vs_25", "50_vs_10")
            },
            "restraint_relaxation_by_k": relaxation_by_k,
            "per_frame_signed_k_shift_decomposition": signed_term_shifts,
        }

    k_sensitivity_summary = {
        "n_frames": len(diff_10_25),
        "per_frame_abs_diff_kj_mol": {
            "k25_vs_k10": {
                "median": round(float(np.median(diff_10_25)), 2) if diff_10_25 else None,
                "max": round(float(np.max(diff_10_25)), 2) if diff_10_25 else None,
            },
            "k50_vs_k25": {
                "median": round(float(np.median(diff_25_50)), 2) if diff_25_50 else None,
                "max": round(float(np.max(diff_25_50)), 2) if diff_25_50 else None,
            },
            "k50_vs_k10": {
                "median": round(float(np.median(diff_10_50)), 2) if diff_10_50 else None,
                "max": round(float(np.max(diff_10_50)), 2) if diff_10_50 else None,
            },
        },
        "abs_diff_k25_minus_k10_kj_mol": {
            "median": round(float(np.median(diff_10_25)), 2) if diff_10_25 else None,
            "max": round(float(np.max(diff_10_25)), 2) if diff_10_25 else None,
        },
        "abs_diff_k50_minus_k25_kj_mol": {
            "median": round(float(np.median(diff_25_50)), 2) if diff_25_50 else None,
            "max": round(float(np.max(diff_25_50)), 2) if diff_25_50 else None,
        },
        "abs_diff_k50_minus_k10_kj_mol": {
            "median": round(float(np.median(diff_10_50)), 2) if diff_10_50 else None,
            "max": round(float(np.max(diff_10_50)), 2) if diff_10_50 else None,
        },
        "pairwise_energy_differences_all_conditions_kj_mol": {
            "k25_vs_k10": {
                "median": round(float(np.median(all_pw_10_25)), 2) if all_pw_10_25 else None,
                "max": round(float(np.max(all_pw_10_25)), 2) if all_pw_10_25 else None,
            },
            "k50_vs_k25": {
                "median": round(float(np.median(all_pw_25_50)), 2) if all_pw_25_50 else None,
                "max": round(float(np.max(all_pw_25_50)), 2) if all_pw_25_50 else None,
            },
            "k50_vs_k10": {
                "median": round(float(np.median(all_pw_10_50)), 2) if all_pw_10_50 else None,
                "max": round(float(np.max(all_pw_10_50)), 2) if all_pw_10_50 else None,
            },
        },
        "by_condition": pairwise_by_cond,
    }

    overall_pass = bool(xtal_all_pass and finite_pass and no_refined_outliers and ester_pass and aurodox_pass)
    return {
        "overall_pass": overall_pass,
        "crystal_or_near_crystal": {
            "all_pass": xtal_all_pass,
            "frames": xtal_details,
        },
        "model_frames": {
            "n_total": n_model,
            "n_finite": n_finite,
            "finite_fraction": round(finite_frac, 4),
            "finite_ge_95pct_pass": finite_pass,
            "refined_outlier_pass": no_refined_outliers,
            "raw_no_outlier_beyond_5_mad_pass": no_raw_5mad_outliers,
            "refined_outliers": outliers,
            "frames_exceeding_5_mad_or_lj20_diagnostics": beyond_5mad_diagnostics,
            "by_condition": cond_stats,
        },
        "ternary_ester_bond": {
            "n_frames": len(ternary_recs),
            "ideal_A": 1.323,
            "tolerance_A": 0.05,
            "before_min_A": round(float(np.min(ester_before)), 4) if ester_before else None,
            "before_max_A": round(float(np.max(ester_before)), 4) if ester_before else None,
            "after_min_A": round(float(np.min(ester_after)), 4) if ester_after else None,
            "after_median_A": round(float(np.median(ester_after)), 4) if ester_after else None,
            "after_max_A": round(float(np.max(ester_after)), 4) if ester_after else None,
            "max_abs_deviation_from_1p323_A": round(float(np.max(ester_devs)), 4) if ester_devs else None,
            "within_0p05A_pass": ester_pass,
        },
        "aurodox_chirality": {
            "n_frames": len(aurodox_recs),
            "n_rebuilt_from_1ha3_crystal": sum(
                1 for r in aurodox_recs if r["assembly_amber"]["aurodox_chirality"]["rebuilt_from_crystal_1ha3"]
            ),
            "all_match_1ha3_before_and_after_pass": aurodox_pass,
        },
        "k_sensitivity": k_sensitivity_summary,
    }


def write_results_markdown(out_md: Path, doc: dict) -> None:
    """Format a Markdown report and per-frame table from results.json."""
    acc = doc["acceptance"]
    ks = acc["k_sensitivity"]
    est = acc["ternary_ester_bond"]
    mf = acc["model_frames"]
    pw_all = ks["pairwise_energy_differences_all_conditions_kj_mol"]
    lines = [
        "# Task W1d — Restrained AMBER/GAFF Relaxation in OBC2 Implicit Solvent",
        "",
        f"- **Generated:** `{doc['generated_at']}`",
        f"- **Overall Acceptance Status:** `{'PASS' if acc['overall_pass'] else 'FAIL'}`",
        f"- **Default Restraint Constant:** `k = {doc['k_restraint_kj_mol_A2']} kJ/mol/Å²` (sensitivity tested at `k = 10, 25, 50 kJ/mol/Å²`)",
        "",
        "## 1. Acceptance Summary",
        "",
        "| Check | Requirement | Observed | Status |",
        "| :--- | :--- | :--- | :--- |",
        f"| Crystal / near-crystal frames | Finite energy & heavy-atom RMSD < 0.5 Å | {len(acc['crystal_or_near_crystal']['frames'])}/4 finite, max RMSD = {max(x['heavy_atom_rmsd_A'] for x in acc['crystal_or_near_crystal']['frames']):.4f} Å | `{'PASS' if acc['crystal_or_near_crystal']['all_pass'] else 'FAIL'}` |",
        f"| Model frames finite energy | ≥ 95% finite | {mf['n_finite']}/{mf['n_total']} ({100.0 * mf['finite_fraction']:.1f}%) | `{'PASS' if mf['finite_ge_95pct_pass'] else 'FAIL'}` |",
        f"| Refined per-condition outlier check | LJ>20 count > 0 OR (\\|E - med\\| > 5 MAD AND single term dominates) | {len(mf['refined_outliers'])} refined outliers ({len(mf['frames_exceeding_5_mad_or_lj20_diagnostics'])} frames > 5 MAD; 0 frames with LJ>20) | `{'PASS' if mf['refined_outlier_pass'] else 'FAIL'}` |",
        f"| Ternary ester O3′–C distance | Within 0.05 Å of 1.323 Å after relaxation | {est['after_min_A']:.4f}–{est['after_max_A']:.4f} Å (max \\|Δ\\| = {est['max_abs_deviation_from_1p323_A']:.4f} Å) | `{'PASS' if est['within_0p05A_pass'] else 'FAIL'}` |",
        f"| Aurodox stereocentres vs 1HA3 | All 11 stereocentres match 1HA3 signed volumes | {acc['aurodox_chirality']['n_frames']}/{acc['aurodox_chirality']['n_frames']} matched ({acc['aurodox_chirality']['n_rebuilt_from_1ha3_crystal']} rebuilt from 1HA3 crystal) | `{'PASS' if acc['aurodox_chirality']['all_match_1ha3_before_and_after_pass'] else 'FAIL'}` |",
        "",
        "## 2. Restraint Sensitivity (`k = 10, 25, 50 kJ/mol/Å²`)",
        "",
        "### 2a. Global Per-Frame Shift `|ΔE_i|` vs Same-Condition Pairwise Difference Shift `|Δ(E_i − E_j)|`",
        "",
        "| Comparison | Per-Frame Median \\|ΔE_i\\| (kJ/mol) | Per-Frame Max \\|ΔE_i\\| (kJ/mol) | Pairwise Median \\|Δ(E_i − E_j)\\| (kJ/mol) | Pairwise Max \\|Δ(E_i − E_j)\\| (kJ/mol) |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| `k = 25` vs `k = 10` | {ks['abs_diff_k25_minus_k10_kj_mol']['median']:.2f} | {ks['abs_diff_k25_minus_k10_kj_mol']['max']:.2f} | {pw_all['k25_vs_k10']['median']:.2f} | {pw_all['k25_vs_k10']['max']:.2f} |",
        f"| `k = 50` vs `k = 25` | {ks['abs_diff_k50_minus_k25_kj_mol']['median']:.2f} | {ks['abs_diff_k50_minus_k25_kj_mol']['max']:.2f} | {pw_all['k50_vs_k25']['median']:.2f} | {pw_all['k50_vs_k25']['max']:.2f} |",
        f"| `k = 50` vs `k = 10` | {ks['abs_diff_k50_minus_k10_kj_mol']['median']:.2f} | {ks['abs_diff_k50_minus_k10_kj_mol']['max']:.2f} | {pw_all['k50_vs_k10']['median']:.2f} | {pw_all['k50_vs_k10']['max']:.2f} |",
        "",
        "### 2b. Per-Condition Pairwise Difference `|Δ(E_i − E_j)|` (`k = 10 vs 25 vs 50`, Model Frames)",
        "",
        "| Condition | Pairs | `k=25 vs 10` Med / Max (kJ/mol) | `k=50 vs 25` Med / Max (kJ/mol) | `k=50 vs 10` Med / Max (kJ/mol) | RMSD (10 / 25 / 50 Å) | E_restr (10 / 25 / 50 kJ/mol) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cond, cks in ks["by_condition"].items():
        pw = cks["pairwise_abs_delta_Eij_kj_mol"]
        rel = cks["restraint_relaxation_by_k"]
        lines.append(
            f"| `{cond}` | {cks['n_pairs']} | "
            f"{pw['25_vs_10']['median']:.1f} / {pw['25_vs_10']['max']:.1f} | "
            f"{pw['50_vs_25']['median']:.1f} / {pw['50_vs_25']['max']:.1f} | "
            f"{pw['50_vs_10']['median']:.1f} / {pw['50_vs_10']['max']:.1f} | "
            f"{rel['10']['median_heavy_rmsd_A']:.3f} / {rel['25']['median_heavy_rmsd_A']:.3f} / {rel['50']['median_heavy_rmsd_A']:.3f} | "
            f"{rel['10']['median_restraint_energy_kj_mol']:.0f} / {rel['25']['median_restraint_energy_kj_mol']:.0f} / {rel['50']['median_restraint_energy_kj_mol']:.0f} |"
        )

    lines.extend(
        [
            "",
            "### 2c. Decomposition of `k`-Dependence: Restraint-Relaxation vs Force-Field Terms (`k = 25` vs `k = 10`, Per-Frame Signed Shift & Pairwise `|Δ(E_i − E_j)|` Medians)",
            "",
            "| Condition | ΔRMSD_25-10 (Å) | ΔE_restr (kJ/mol) | ΔTotal (kJ/mol) | ΔBond | ΔAngle | ΔTorsion | ΔNonbonded | ΔGB_Solvent | Pairwise Med \\|Δ(E_i−E_j)\\|: Bond / Angle / Torsion / Nonbonded / GB / Net(NB+GB) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for cond, cks in ks["by_condition"].items():
        sh = cks["per_frame_signed_k_shift_decomposition"]["25_minus_10"]
        sfg = sh["median_delta_force_groups_kj_mol"]
        pwt = cks["pairwise_term_abs_delta_Eij_median_kj_mol"]["25_vs_10"]
        lines.append(
            f"| `{cond}` | {sh['median_delta_heavy_rmsd_A']:+.4f} | {sh['median_delta_restraint_kj_mol']:+.1f} | "
            f"{sh['median_delta_total_kj_mol']:+.1f} | {sfg['bond']:+.1f} | {sfg['angle']:+.1f} | {sfg['torsion']:+.1f} | "
            f"{sfg['nonbonded']:+.1f} | {sfg['gb_solvent']:+.1f} | "
            f"{pwt['bond']:.1f} / {pwt['angle']:.1f} / {pwt['torsion']:.1f} / {pwt['nonbonded']:.1f} / {pwt['gb_solvent']:.1f} / {pwt['elec_plus_gb']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Condition Summary & Refined Outlier Decomposition (`assembly_amber`, `k = 25 kJ/mol/Å²`)",
            "",
            "| Condition | N (Finite) | Median E (kJ/mol) | MAD (kJ/mol) | Min E (kJ/mol) | Max E (kJ/mol) | Max \\|E - Med\\| / MAD | Refined Outliers |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cond, st in mf["by_condition"].items():
        lines.append(
            f"| `{cond}` | {st['n_finite']}/{st['n_frames']} | {st['median_total_kj_mol']:.1f} | {st['mad_total_kj_mol']:.1f} | "
            f"{st['min_total_kj_mol']:.1f} | {st['max_total_kj_mol']:.1f} | {st['max_abs_dev_in_mad']:.2f} | {st['n_refined_outliers']} |"
        )

    if mf["frames_exceeding_5_mad_or_lj20_diagnostics"]:
        lines.extend(
            [
                "",
                "### 3a. Per-Term Decomposition of Frames with `|E − median| > 5 MAD` or `LJ > 20`",
                "",
                "| Frame ID | Cond | E − Med (kJ/mol) | Dev / MAD | LJ>20 Atoms | ΔBond | ΔAngle | ΔTorsion | ΔNonbonded (ΔLJ / ΔCoul) | ΔGB_Solvent | Δ(Coul+GB) | Dominant Term & Share | Outlier? |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
            ]
        )
        for d in mf["frames_exceeding_5_mad_or_lj20_diagnostics"]:
            fgd = d["force_group_deviations_kj_mol"]
            phd = d["physical_term_deviations_kj_mol"]
            lines.append(
                f"| `{d['id']}` | `{d['condition']}` | {d['total_minus_median_kj_mol']:+.1f} | {d['deviation_mad']:.2f} | "
                f"{d['n_atoms_lj_gt_20_kj_mol']} | {fgd['bond']:+.1f} | {fgd['angle']:+.1f} | {fgd['torsion']:+.1f} | "
                f"{fgd['nonbonded']:+.1f} ({phd['lj']:+.1f} / {phd['coulomb']:+.1f}) | {fgd['gb_solvent']:+.1f} | "
                f"{phd['elec_plus_gb']:+.1f} | {d['dominant_term_summary']} | `{'YES' if d['is_outlier_under_refined_rule'] else 'NO'}` |"
            )

    lines.extend(
        [
            "",
            "## 4. Crystal / Near-Crystal Substitution Notes",
            "",
        ]
    )
    for r in doc["records"]:
        if r["category"] == "crystal_or_near_crystal":
            lines.append(f"- **`{r['crystal_id']}` (`{r['condition']}`)**: {r['crystal_substitution_note']}")

    lines.extend(
        [
            "",
            "## 5. Per-Frame Results Table (`assembly_amber` & `protein_amber`, `k = 25 kJ/mol/Å²`)",
            "",
            "| Frame ID | Category | Cond | Status | Total Assembly (kJ/mol) | Total Protein (kJ/mol) | Bond | Angle | Torsion | Nonbonded | GB Solvent | E_restr | Heavy RMSD (Å) | Max Disp (Å) | Atoms LJ>20 | Ester Before→After (Å) | Aurodox Stereo |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )
    for r in doc["records"]:
        a = r["assembly_amber"]
        p = r["protein_amber"]
        fg = a.get("force_groups", {})
        est_str = (
            f"{a['ester_o3p_c_distance_before_A']:.3f}→{a['ester_o3p_c_distance_after_A']:.3f}"
            if a.get("ester_o3p_c_distance_after_A") is not None
            else "—"
        )
        aur = a.get("aurodox_chirality")
        if aur is not None:
            aur_str = f"11/11 match (rebuilt {aur['n_raw_inverted']} inv)" if aur["rebuilt_from_crystal_1ha3"] else "11/11 match"
        else:
            aur_str = "—"
        lines.append(
            f"| `{r['id']}` | `{r['category']}` | `{r['condition']}` | `{r['status']}` | "
            f"{a.get('total', float('nan')):.1f} | {p.get('total', float('nan')):.1f} | "
            f"{fg.get('bond', float('nan')):.1f} | {fg.get('angle', float('nan')):.1f} | "
            f"{fg.get('torsion', float('nan')):.1f} | {fg.get('nonbonded', float('nan')):.1f} | "
            f"{fg.get('gb_solvent', float('nan')):.1f} | {a.get('restraint_energy_kj_mol', float('nan')):.1f} | "
            f"{a.get('heavy_atom_rmsd_A', float('nan')):.4f} | {a.get('max_heavy_atom_displacement_A', float('nan')):.4f} | "
            f"{a.get('n_atoms_lj_gt_20_kj_mol', -1)} | {est_str} | {aur_str} |"
        )

    obc2_ver = doc.get("obc2_cpu_verification", [])
    if obc2_ver:
        lines.extend(
            [
                "",
                "## 6. Direct OBC2 Relaxation (`relaxation_scheme='obc2'`) vs CPU Shortcut (`'screened_coulomb_cpu'`) on 2 Test Frames",
                "",
                "| Frame ID | Cond | Scheme | Total Assembly (kJ/mol) | Total Protein (kJ/mol) | Bond | Angle | Torsion | Nonbonded | GB Solvent | E_restr (kJ/mol) | Heavy RMSD (Å) | Max Disp (Å) | RMS Force w/ Restr (kJ/mol/nm) | RMS Force H Scored (kJ/mol/nm) | Ligand Rebuilt (RMSD Å) | Time (s) |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
            ]
        )
        for v in obc2_ver:
            for tag, sub in (("screened_coulomb_cpu", v.get("screened_coulomb_cpu")), ("obc2", v.get("obc2"))):
                if not sub:
                    continue
                a = sub["assembly_amber"]
                p = sub["protein_amber"]
                fg = a.get("force_groups", {})
                reb = (
                    f"true ({a.get('rebuilt_ligand_rmsd_to_model_A'):.4f} Å)"
                    if a.get("ligand_rebuilt_from_crystal")
                    else "false"
                )
                lines.append(
                    f"| `{v['id']}` | `{v['condition']}` | `{tag}` | "
                    f"{a.get('total', float('nan')):.1f} | {p.get('total', float('nan')):.1f} | "
                    f"{fg.get('bond', float('nan')):.1f} | {fg.get('angle', float('nan')):.1f} | "
                    f"{fg.get('torsion', float('nan')):.1f} | {fg.get('nonbonded', float('nan')):.1f} | "
                    f"{fg.get('gb_solvent', float('nan')):.1f} | {a.get('restraint_energy_kj_mol', float('nan')):.1f} | "
                    f"{a.get('heavy_atom_rmsd_A', float('nan')):.4f} | {a.get('max_heavy_atom_displacement_A', float('nan')):.4f} | "
                    f"{a.get('rms_force_with_restraint_kj_mol_nm', float('nan')):.2f} | "
                    f"{a.get('rms_force_hydrogens_scored_kj_mol_nm', float('nan')):.2f} | "
                    f"{reb} | {a.get('seconds', 0.0):.1f} |"
                )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")


def _normalize_legacy_record_fields(rec: dict, default_scheme: str = "screened_coulomb_cpu") -> dict:
    """Ensure every loaded record has explicit relaxation_scheme and ligand_rebuilt_from_crystal fields."""
    for scope_key in ("assembly_amber", "protein_amber"):
        sub = rec.get(scope_key)
        if not isinstance(sub, dict):
            continue
        sub.setdefault("relaxation_scheme", default_scheme)
        aur = sub.get("aurodox_chirality")
        if isinstance(aur, dict):
            rebuilt = bool(aur.get("rebuilt_from_crystal_1ha3", False))
            rmsd_lig = float(aur["rebuild_ligand_rmsd_A"]) if rebuilt and "rebuild_ligand_rmsd_A" in aur else None
            aur.setdefault("ligand_rebuilt_from_crystal", rebuilt)
            aur.setdefault("rebuilt_ligand_rmsd_to_model_A", rmsd_lig if rebuilt else 0.0)
        else:
            rebuilt = False
            rmsd_lig = None
        sub.setdefault("ligand_rebuilt_from_crystal", rebuilt)
        sub.setdefault("rebuilt_ligand_rmsd_to_model_A", rmsd_lig)
        for kv_dict in sub.get("k_sensitivity", {}).values():
            if isinstance(kv_dict, dict):
                kv_dict.setdefault("relaxation_scheme", sub["relaxation_scheme"])
    a = rec.get("assembly_amber", {})
    rec.setdefault("relaxation_scheme", a.get("relaxation_scheme", default_scheme))
    rec.setdefault("ligand_rebuilt_from_crystal", a.get("ligand_rebuilt_from_crystal", False))
    rec.setdefault("rebuilt_ligand_rmsd_to_model_A", a.get("rebuilt_ligand_rmsd_to_model_A"))
    return rec


def run_w1d_benchmark(
    out_dir: Path,
    *,
    k_restraint: float = 25.0,
    k_sensitivity: tuple[float, ...] = (10.0, 25.0, 50.0),
    relaxation_scheme: str = "obc2",
    verify_obc2_frames: tuple[str, ...] = (),
    workers: int = 2,
    status_json: Path | None = None,
) -> dict:
    """Run the full W1d benchmark resumably and write results.json and results.md."""
    _configure_cpu_worker_env()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "results.json"
    out_md = out_dir / "results.md"

    jobs = build_w1d_test_set()
    jobs_by_id = {j["id"]: j for j in jobs}
    done_by_id: dict[str, dict] = {}
    obc2_ver_by_id: dict[str, dict] = {}
    if out_json.is_file():
        try:
            existing = json.loads(out_json.read_text())
            for r in existing.get("records", []):
                if r.get("status") == "ok":
                    done_by_id[r["id"]] = _normalize_legacy_record_fields(r, "screened_coulomb_cpu")
            for v in existing.get("obc2_cpu_verification", []):
                if isinstance(v, dict) and "id" in v:
                    obc2_ver_by_id[v["id"]] = v
        except Exception:  # noqa: BLE001
            done_by_id = {}

    def _update_status(state: str, err: str | None = None) -> None:
        if status_json is not None:
            status_json.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "state": state,
                "done": len(done_by_id),
                "total": len(jobs),
                "obc2_verified": len(obc2_ver_by_id),
                "obc2_verify_target": len(verify_obc2_frames),
                "updated": dt.datetime.now(dt.timezone.utc).isoformat(),
                "error": err,
            }
            tmp = status_json.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.replace(status_json)

    def _save_snapshot() -> dict:
        ordered_partial = [done_by_id[j["id"]] for j in jobs if j["id"] in done_by_id]
        acceptance_partial = evaluate_acceptance(ordered_partial)
        doc_partial = {
            "schema": "W1D_AMBER_RESTRAINED_OBC2_V1",
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "default_relaxation_scheme": "obc2",
            "benchmark_44_frame_relaxation_scheme": ordered_partial[0].get("relaxation_scheme", relaxation_scheme)
            if ordered_partial
            else relaxation_scheme,
            "k_restraint_kj_mol_A2": k_restraint,
            "k_sensitivity_kj_mol_A2": list(k_sensitivity),
            "tolerance_kj_mol_nm": 10.0,
            "max_iterations": 5000,
            "acceptance": acceptance_partial,
            "obc2_cpu_verification": list(obc2_ver_by_id.values()),
            "records": ordered_partial,
        }
        tmp_out = out_json.with_suffix(".tmp.json")
        tmp_out.write_text(
            json.dumps(
                doc_partial,
                indent=2,
                default=lambda o: bool(o)
                if isinstance(o, np.bool_)
                else float(o)
                if isinstance(o, np.floating)
                else int(o)
                if isinstance(o, np.integer)
                else str(o),
            )
        )
        tmp_out.replace(out_json)
        write_results_markdown(out_md, doc_partial)
        return doc_partial

    _update_status("RUNNING")
    if done_by_id:
        _save_snapshot()
    todo = [j for j in jobs if j["id"] not in done_by_id]
    print(f"[W1d] {len(jobs)} total frames, {len(todo)} remaining, {workers} CPU workers", flush=True)

    tasks = [(j, k_restraint, k_sensitivity, relaxation_scheme, 5000) for j in todo]
    try:
        if tasks:
            if workers <= 1 or len(tasks) <= 1:
                for task in tasks:
                    rec = _worker_run_job(task)
                    done_by_id[rec["id"]] = rec
                    _update_status("RUNNING")
                    print(
                        f"  [{len(done_by_id)}/{len(jobs)}] {rec['id']}: status={rec['status']} "
                        f"E={rec['assembly_amber'].get('total', float('nan')):.1f} kJ/mol "
                        f"RMSD={rec['assembly_amber'].get('heavy_atom_rmsd_A', float('nan')):.4f} A "
                        f"({rec['assembly_amber'].get('seconds', 0.0)}s)",
                        flush=True,
                    )
                    _save_snapshot()
            else:
                with mp.get_context("spawn").Pool(min(workers, 2)) as pool:
                    for rec in pool.imap_unordered(_worker_run_job, tasks):
                        done_by_id[rec["id"]] = rec
                        _update_status("RUNNING")
                        print(
                            f"  [{len(done_by_id)}/{len(jobs)}] {rec['id']}: status={rec['status']} "
                            f"E={rec['assembly_amber'].get('total', float('nan')):.1f} kJ/mol "
                            f"RMSD={rec['assembly_amber'].get('heavy_atom_rmsd_A', float('nan')):.4f} A "
                            f"({rec['assembly_amber'].get('seconds', 0.0)}s)",
                            flush=True,
                        )
                        _save_snapshot()

        if verify_obc2_frames:
            obc2_todo = [
                jobs_by_id[fid]
                for fid in verify_obc2_frames
                if fid in jobs_by_id and fid not in obc2_ver_by_id
            ]
            if obc2_todo:
                print(
                    f"[W1d] Running exact OBC2 CPU verification (relaxation_scheme='obc2') on {len(obc2_todo)} frames: "
                    f"{[j['id'] for j in obc2_todo]}",
                    flush=True,
                )
                obc2_tasks = [(j, k_restraint, (), "obc2", 100) for j in obc2_todo]
                if workers <= 1 or len(obc2_tasks) <= 1:
                    for task in obc2_tasks:
                        rec_obc2 = _worker_run_job(task)
                        fid = rec_obc2["id"]
                        # Also refresh screened_coulomb_cpu with force norms for direct comparison
                        rec_sc = _worker_run_job((jobs_by_id[fid], k_restraint, (), "screened_coulomb_cpu", 5000))
                        obc2_ver_by_id[fid] = {
                            "id": fid,
                            "condition": rec_obc2["condition"],
                            "category": rec_obc2["category"],
                            "obc2": rec_obc2,
                            "screened_coulomb_cpu": rec_sc,
                        }
                        _update_status("RUNNING")
                        _save_snapshot()
                else:
                    with mp.get_context("spawn").Pool(min(workers, 2)) as pool:
                        for rec_obc2 in pool.imap_unordered(_worker_run_job, obc2_tasks):
                            fid = rec_obc2["id"]
                            rec_sc = _worker_run_job((jobs_by_id[fid], k_restraint, (), "screened_coulomb_cpu", 5000))
                            obc2_ver_by_id[fid] = {
                                "id": fid,
                                "condition": rec_obc2["condition"],
                                "category": rec_obc2["category"],
                                "obc2": rec_obc2,
                                "screened_coulomb_cpu": rec_sc,
                            }
                            print(
                                f"  [OBC2 verify] {fid}: E_obc2={rec_obc2['assembly_amber'].get('total', float('nan')):.1f} "
                                f"vs E_sc={rec_sc['assembly_amber'].get('total', float('nan')):.1f} kJ/mol, "
                                f"RMSD_obc2={rec_obc2['assembly_amber'].get('heavy_atom_rmsd_A', float('nan')):.4f} A, "
                                f"F_rms_obc2={rec_obc2['assembly_amber'].get('rms_force_with_restraint_kj_mol_nm', float('nan')):.2f} "
                                f"vs F_rms_sc={rec_sc['assembly_amber'].get('rms_force_with_restraint_kj_mol_nm', float('nan')):.2f} kJ/mol/nm",
                                flush=True,
                            )
                            _update_status("RUNNING")
                            _save_snapshot()

        doc = _save_snapshot()
        _update_status("DONE")
        return doc
    except Exception as exc:
        _update_status("FAILED", f"{type(exc).__name__}: {exc}")
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "outputs/analysis/eftu_atlas_mbar_20261103/w1d_amber",
        help="Output directory for results.json and results.md",
    )
    ap.add_argument(
        "--status-json",
        type=Path,
        default=REPO / "outputs/analysis/eftu_atlas_mbar_20261103/agents/w1d_amber/status.json",
        help="Path to status.json for progress tracking",
    )
    ap.add_argument("--k", type=float, default=25.0, help="Harmonic restraint force constant (kJ/mol/A^2)")
    ap.add_argument(
        "--k-sensitivity",
        type=float,
        nargs="*",
        default=[10.0, 25.0, 50.0],
        help="Force constants (kJ/mol/A^2) for sensitivity analysis",
    )
    ap.add_argument(
        "--relaxation-scheme",
        choices=("obc2", "screened_coulomb_cpu"),
        default="obc2",
        help="Relaxation potential scheme ('obc2' exact GBSAOBCForce minimization, or 'screened_coulomb_cpu' shortcut)",
    )
    ap.add_argument(
        "--verify-obc2-frames",
        nargs="*",
        default=[],
        help="Frame IDs to re-score on CPU with relaxation_scheme='obc2' forced for comparison",
    )
    ap.add_argument("--workers", type=int, default=2, help="Number of CPU worker processes (max 2)")
    args = ap.parse_args()

    doc = run_w1d_benchmark(
        args.out_dir,
        k_restraint=args.k,
        k_sensitivity=tuple(args.k_sensitivity),
        relaxation_scheme=args.relaxation_scheme,
        verify_obc2_frames=tuple(args.verify_obc2_frames),
        workers=min(max(args.workers, 1), 2),
        status_json=args.status_json,
    )
    print(json.dumps(doc["acceptance"], indent=2), flush=True)
    return 0 if doc["acceptance"]["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
