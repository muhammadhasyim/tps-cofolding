#!/usr/bin/env python
"""Is a basin structure a physical minimum? Geometry checks and implicit-solvent minimisation of dumped structures.

Runs in the standalone OpenMM environment of ``amber_energy.py`` (``/scratch/mh7373/envs/amber_ff``), reusing its
topology, hydrogen and ligand (GAFF 2.11, AM1-BCC) machinery. For each structure (heavy atoms as the model made them):

raw checks     protein heavy-atom pairs closer than 2.2 A that are more than three bonds apart (disulfide SG-SG
               excluded), protein-ligand pairs closer than 2.2 A, Ramachandran outliers of non-Gly non-Pro residues
               (phi/psi where the MolProbity-derived reference density shipped with MDAnalysis is below 1, i.e.
               outside the allowed region), cis peptides before non-Pro residues (|omega| < 30 deg), D-amino acids
               (sign of the CA improper N-C-CB), ligand atom pairs more than three bonds apart closer than 2.2 A, and
               ligand stereocentres whose CIP label differs from the CCD molecule.
minimisation   amber14 (protein) + GAFF 2.11 (ligand) with an OBC2 generalized Born solvent (mbondi2 radii, epsilon
               78.5, ACE surface term), hydrogens first relaxed with the heavy atoms fixed, then the heavy atoms
               minimised under harmonic restraints to the model's positions of 10 and then 0.1 kcal/mol/A^2.
energies       (kJ/mol, restraints left out) before and after; at the minimum the protein's energy alone, the
               protein-ligand interaction (complex - protein - ligand, each with its own solvent), and the ligand's
               strain: its energy in the pose minus the lowest of RDKit conformers minimised on their own in the same
               force field and solvent.

    python scripts/energetics/basin_physics.py jobs.json out.json [--platform CUDA]

``jobs.json``: ``[{"id", "npz", "row", "cif", ...}, ...]``; extra keys are carried into the output.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import openmm as mm  # noqa: E402
from openmm import app, unit  # noqa: E402

from scripts.progress_report import amber_energy as ae  # noqa: E402

KJ = unit.kilojoule_per_mole
RAMA = REPO / "outputs/analysis/energetics/physics/rama_ref_data.npy"
CLASH_A = 2.2
K_STRONG = 10.0 * 418.4  # 10 kcal/mol/A^2 in kJ/mol/nm^2
K_WEAK = 0.1 * 418.4
N_CONF = 30
#: mbondi2 radii (A) and Amber's GB screening factors by element; hydrogen on nitrogen is 1.3 A
RADIUS = {"H": 1.2, "C": 1.7, "N": 1.55, "O": 1.5, "S": 1.8, "P": 1.85, "F": 1.5, "Cl": 1.7, "Br": 1.85, "I": 1.98}
SCREEN = {"H": 0.85, "C": 0.72, "N": 0.79, "O": 0.85, "F": 0.88, "P": 0.86, "S": 0.96}
G_RESTRAINT = 7
G_GB = 6


# ----------------------------------------------------------------------------- raw geometry
def _dihedral(p0, p1, p2, p3) -> np.ndarray:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    x = (v * w).sum(-1)
    y = (np.cross(b1n, v) * w).sum(-1)
    return np.degrees(np.arctan2(y, x))


@lru_cache(maxsize=1)
def _rama() -> np.ndarray:
    return np.load(RAMA)  # [psi bin][phi bin], 4-degree bins from -180


def protein_checks(top: app.Topology, xyz: np.ndarray) -> dict:
    """Clashes, Ramachandran outliers, cis peptides and D-residues of the protein (heavy atoms, A)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path
    from scipy.spatial import cKDTree

    atoms = list(top.atoms())
    prot = np.array([a.index for a in atoms if a.residue.name in ae.PROTEIN and a.element.symbol != "H"])
    pos = {int(a): i for i, a in enumerate(prot)}
    rows, cols = [], []
    for a, b in top.bonds():
        if a.index in pos and b.index in pos:
            rows += [pos[a.index], pos[b.index]]
            cols += [pos[b.index], pos[a.index]]
    g = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(prot), len(prot)))
    p = xyz[prot]
    pairs = cKDTree(p).query_pairs(CLASH_A, output_type="ndarray")
    n_clash = 0
    worst = []
    if len(pairs):
        d = shortest_path(g, unweighted=True, indices=np.unique(pairs[:, 0]))
        row = {k: i for i, k in enumerate(np.unique(pairs[:, 0]))}
        for i, j in pairs:
            if d[row[i], j] <= 3:
                continue
            ai, aj = atoms[prot[i]], atoms[prot[j]]
            if ai.name == "SG" and aj.name == "SG":
                continue
            n_clash += 1
            worst.append((float(np.linalg.norm(p[i] - p[j])), f"{ai.residue.name}{ai.residue.id}:{ai.name}-{aj.residue.name}{aj.residue.id}:{aj.name}"))
    res = [r for r in top.residues() if r.name in ae.PROTEIN]
    bb = []
    for r in res:
        nm = {a.name: a.index for a in r.atoms()}
        bb.append(nm)
    rama_out, cis, d_res, n_rama = [], [], [], 0
    ref = _rama()
    for k, r in enumerate(res):
        nm = bb[k]
        if not {"N", "CA", "C"} <= set(nm):
            continue
        if "CB" in nm:
            # L-amino acids: (N - CA) x (C - CA) . (CB - CA) is positive
            v = np.dot(np.cross(xyz[nm["N"]] - xyz[nm["CA"]], xyz[nm["C"]] - xyz[nm["CA"]]), xyz[nm["CB"]] - xyz[nm["CA"]])
            if v < 0:
                d_res.append(f"{r.name}{r.id}")
        prev = bb[k - 1] if k > 0 and res[k - 1].chain is r.chain else None
        nxt = bb[k + 1] if k + 1 < len(res) and res[k + 1].chain is r.chain else None
        if prev and "C" in prev and nxt and "N" in nxt and r.name not in ("GLY", "PRO"):
            phi = _dihedral(xyz[prev["C"]], xyz[nm["N"]], xyz[nm["CA"]], xyz[nm["C"]])
            psi = _dihedral(xyz[nm["N"]], xyz[nm["CA"]], xyz[nm["C"]], xyz[nxt["N"]])
            n_rama += 1
            if ref[min(int((psi + 180) // 4), 89), min(int((phi + 180) // 4), 89)] < 1:
                rama_out.append(f"{r.name}{r.id}")
        if nxt and "N" in nxt and "CA" in nxt and res[k + 1].name != "PRO":
            om = _dihedral(xyz[nm["CA"]], xyz[nm["C"]], xyz[nxt["N"]], xyz[nxt["CA"]])
            if abs(om) < 30:
                cis.append(f"{r.name}{r.id}")
    return {"n_res": len(res), "clashes": n_clash, "worst_clashes": sorted(worst)[:5], "n_rama": n_rama,
            "rama_outliers": rama_out, "cis_nonpro": cis, "d_residues": d_res}


def ligand_checks(top: app.Topology, xyz: np.ndarray, lig: np.ndarray, prot: np.ndarray, resname: str) -> dict:
    """Protein-ligand clashes, intramolecular clashes and stereocentres of the ligand (CCD chemistry)."""
    import pickle

    from rdkit import Chem

    with open(ae.CCD_MOLS / f"{resname}.pkl", "rb") as fh:
        ccd = Chem.RemoveHs(pickle.load(fh))
    atoms = [a for a in top.atoms() if a.residue.name == resname and a.element.symbol != "H"]
    by_name = {a.name: a.index for a in atoms}
    names = [a.GetProp("name") for a in ccd.GetAtoms()]
    idx = np.array([by_name[n] for n in names])
    d = np.linalg.norm(xyz[lig][:, None, :] - xyz[prot][None, :, :], axis=2)
    topo = Chem.GetDistanceMatrix(ccd)
    dl = np.linalg.norm(xyz[idx][:, None, :] - xyz[idx][None, :, :], axis=2)
    intra = int(((topo > 3) & (dl < CLASH_A)).sum() // 2)
    # stereocentres: CIP labels of the pose (from 3D) against those of the CCD definition (its chiral tags)
    m0 = Chem.Mol(ccd)
    Chem.AssignStereochemistry(m0, cleanIt=True, force=True)
    ref = {a.GetIdx(): a.GetProp("_CIPCode") for a in m0.GetAtoms() if a.HasProp("_CIPCode")}
    m1 = Chem.Mol(ccd)
    conf = Chem.Conformer(m1.GetNumAtoms())
    for i, c in enumerate(xyz[idx]):
        conf.SetAtomPosition(i, [float(v) for v in c])
    m1.RemoveAllConformers()
    m1.AddConformer(conf)
    Chem.AssignStereochemistryFrom3D(m1)
    pose = {a.GetIdx(): a.GetProp("_CIPCode") for a in m1.GetAtoms() if a.HasProp("_CIPCode")}
    flipped = [names[i] for i in ref if pose.get(i) != ref[i]]
    return {"lig_min_dist": float(d.min()), "lig_clashes": int((d < CLASH_A).sum()), "lig_intra_clashes": intra,
            "lig_stereo_flipped": flipped, "lig_n_stereo": len(ref)}


# ----------------------------------------------------------------------------- implicit solvent
def add_gb(system: mm.System, top: app.Topology) -> None:
    """OBC2 generalized Born with mbondi2 radii, on the charges of the system's NonbondedForce."""
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    gb = mm.GBSAOBCForce()
    gb.setSolventDielectric(78.5)
    gb.setSoluteDielectric(1.0)
    gb.setNonbondedMethod(mm.GBSAOBCForce.NoCutoff)
    bonded_to = {}
    for a, b in top.bonds():
        bonded_to.setdefault(a.index, []).append(b)
        bonded_to.setdefault(b.index, []).append(a)
    for a in top.atoms():
        el = a.element.symbol
        r = RADIUS.get(el, 1.5)
        if el == "H" and any(n.element.symbol == "N" for n in bonded_to.get(a.index, [])):
            r = 1.3
        q = nb.getParticleParameters(a.index)[0]
        gb.addParticle(q, r * 0.1, SCREEN.get(el, 0.8))
    gb.setForceGroup(G_GB)
    system.addForce(gb)


def _energy(ctx: mm.Context, groups: set[int]) -> float:
    return ctx.getState(getEnergy=True, groups=groups).getPotentialEnergy().value_in_unit(KJ)


PHYS = {0, 1, 2, 3, 4, 5, G_GB}


@lru_cache(maxsize=4)
def ligand_reference(smiles: str, resname: str, platform: str) -> dict:
    """Lowest energy of the free ligand in the same force field and solvent, over RDKit conformers."""
    from openff.toolkit import Molecule

    off = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
    from openff.units import unit as offu

    off.generate_conformers(n_conformers=N_CONF, rms_cutoff=0.25 * offu.angstrom)
    gen = ae._generator([off])
    top = off.to_topology().to_openmm()
    system = gen.create_system(top, molecules=[off])
    add_gb(system, top)
    plat, props = ae._platform(platform)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), plat, props)
    es = []
    for c in off.conformers:
        ctx.setPositions(np.asarray(c.m_as("nanometer")) * unit.nanometer)
        mm.LocalEnergyMinimizer.minimize(ctx, 1.0, 5000)
        es.append(_energy(ctx, PHYS))
    return {"u_min": float(min(es)), "n_conf": len(es)}


def subsystem_energy(model: app.Modeller, pos: np.ndarray, keep: np.ndarray, offs, platform: str,
                     relax: bool = False) -> float | tuple[float, float]:
    """Energy (with its own solvent) of the atoms ``keep`` of the complex: the protein alone or the ligand alone;
    with ``relax`` also the energy after minimising it from there."""
    sub = app.Modeller(model.topology, pos * unit.nanometer)
    drop = [a for a in sub.topology.atoms() if not keep[a.index]]
    sub.delete(drop)
    if offs:
        system = ae._generator(offs).create_system(sub.topology, molecules=offs)
    else:
        system = ae._ff().createSystem(sub.topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)
    add_gb(system, sub.topology)
    plat, props = ae._platform(platform)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), plat, props)
    ctx.setPositions(sub.positions)
    u = _energy(ctx, set(range(32)))
    if not relax:
        return u
    mm.LocalEnergyMinimizer.minimize(ctx, 1.0, 5000)
    return u, _energy(ctx, set(range(32)))


def minimise(job: dict, platform: str) -> dict:
    coords = np.load(job["npz"], allow_pickle=False)["coords"][int(job["row"])]
    top0, prot, lig, resnames = ae._template(job["cif"])
    xyz = np.asarray(coords, dtype=np.float64)[: top0.getNumAtoms()]
    out = protein_checks(top0, xyz)
    lig_name = str(resnames[lig[0]]) if lig.size else None
    if lig_name:
        out.update(ligand_checks(top0, xyz, lig, prot, lig_name))
    s = ae._relaxed(job["cif"], coords, True, lig_name, platform)
    model, system = s["model"], s["system"]
    if lig.size and not s["lig_in_ff"]:
        raise RuntimeError(f"ligand not in the force field: {s['lig_error']}")
    for a in model.topology.atoms():
        system.setParticleMass(a.index, a.element.mass)
    add_gb(system, model.topology)
    heavy = s["heavy"]
    ref = s["ctx"].getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    rest = mm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    rest.addGlobalParameter("k", K_STRONG)
    for name in ("x0", "y0", "z0"):
        rest.addPerParticleParameter(name)
    for i in heavy:
        rest.addParticle(int(i), [float(v) for v in ref[i]])
    rest.setForceGroup(G_RESTRAINT)
    system.addForce(rest)
    plat, props = ae._platform(platform)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), plat, props)
    ctx.setPositions(ref * unit.nanometer)
    u0 = _energy(ctx, PHYS)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 2000)
    p1 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    u1 = _energy(ctx, PHYS)
    ctx.setParameter("k", K_WEAK)
    mm.LocalEnergyMinimizer.minimize(ctx, 5.0, 4000)
    p2 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    u2 = _energy(ctx, PHYS)
    rmsd = lambda a: float(np.sqrt((((a[heavy] - ref[heavy]) * 10.0) ** 2).sum(1).mean()))  # noqa: E731
    out["terms_min"] = {name: _energy(ctx, {g}) for name, g in
                        (("bond", 1), ("angle", 2), ("torsion", 3), ("nonbonded", 4), ("other", 5), ("gb", G_GB))}
    out.update({"u_start": u0, "u_strong": u1, "u_min": u2, "rmsd_strong_A": rmsd(p1), "rmsd_min_A": rmsd(p2),
                "gb": _energy(ctx, {G_GB}), "n_atoms": model.topology.getNumAtoms()})
    # the minimised structure's own checks (clashes left after minimisation)
    hv = np.array([a.element.symbol != "H" for a in model.topology.atoms()])
    out["clashes_after"] = protein_checks(model.topology, p2 * 10.0)["clashes"]
    if lig.size:
        n_prot = s["n_prot_atoms"]
        keep_p = np.arange(model.topology.getNumAtoms()) < n_prot
        mols = ae._ligands(top0, xyz, lig_name)
        offs = [m[0] for m in mols]
        u_p = subsystem_energy(model, p2, keep_p, [], platform)
        u_l, u_local = subsystem_energy(model, p2, ~keep_p, offs, platform, relax=True)
        out["u_protein"] = u_p
        out["u_ligand_pose"] = u_l
        out["interaction"] = u2 - u_p - u_l
        lr = ligand_reference(offs[-1].to_smiles(), lig_name, platform)
        # strain against the lowest free-ligand energy found: conformers, or the pose relaxed on its own
        out["ligand_u_free_min"] = min(lr["u_min"], u_local)
        out["ligand_strain"] = u_l - out["ligand_u_free_min"]
        out["ligand_strain_local"] = u_l - u_local
    else:
        out["u_protein"] = u2
    del hv
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--platform", default="CPU", choices=["CPU", "CUDA"])
    ap.add_argument("--only", nargs="*", help="targets to run (id prefix)")
    args = ap.parse_args()
    jobs = json.loads(args.jobs.read_text())
    if args.only:
        jobs = [j for j in jobs if j["id"].split("|")[0] in args.only]
    done = {r["id"]: r for r in json.loads(args.out.read_text())} if args.out.is_file() else {}
    todo = [j for j in jobs if j["id"] not in done or not done[j["id"]].get("ok")]
    print(f"{len(jobs)} structures, {len(todo)} to run on {args.platform}", flush=True)
    t0 = time.time()
    for k, j in enumerate(todo, 1):
        t1 = time.time()
        try:
            res = {**j, **minimise(j, args.platform), "ok": True}
        except Exception as exc:  # noqa: BLE001 - one structure must not stop the batch
            res = {**j, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
        res["seconds"] = round(time.time() - t1, 1)
        done[j["id"]] = res
        if k % 5 == 0 or k == len(todo) or not res["ok"]:
            args.out.write_text(json.dumps(list(done.values())))
            print(f"  {k}/{len(todo)} {j['id']} ok={res['ok']} {res.get('error', '')} "
                  f"rmsd {res.get('rmsd_min_A', float('nan')):.2f} dU {res.get('u_min', 0) - res.get('u_start', 0):.0f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    args.out.write_text(json.dumps(list(done.values())))


if __name__ == "__main__":
    main()
