#!/usr/bin/env python
"""AMBER ff14SB energy terms of dumped model structures.

Runs in the standalone environment ``/scratch/mh7373/envs/amber_ff`` (OpenMM, openmmforcefields,
AmberTools), kept outside the project's pixi workspace so that installing it cannot disturb the
environments the running jobs use:

    /scratch/mh7373/envs/amber_ff/.pixi/envs/default/bin/python scripts/progress_report/amber_energy.py jobs.json out.json --procs N


The structure dumps hold heavy atoms only. For each structure the protein gets a
C-terminal OXT and hydrogens (OpenMM ``Modeller``), the hydrogens are relaxed
with every heavy atom fixed (so the model's geometry is scored, not a relaxed
one), and the energy is split into bond, angle, torsion, Lennard-Jones and
Coulomb terms in vacuum. A ligand is parameterised with GAFF 2.11 and AM1-BCC
charges (openmmforcefields; chemistry from the Boltz CCD molecule of its residue
name) and scored for its interaction with the protein and its own strain. Without
openmmforcefields, or for a ligand it cannot build, the ligand is left out of the
force field and only its contact distances are reported.

``jobs.json``: ``[{"id": ..., "npz": path, "row": i, "cif": template.cif}, ...]``; ``cif`` is any
structure of the same system (it gives the topology), ``npz``/``row`` the coordinates (Å).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit

PROTEIN = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
KJ = unit.kilojoule_per_mole
#: A heavy-atom pair between protein and ligand closer than this is a clash (shortest H-bonds are about 2.5 Å).
LIGAND_CLASH_A = 2.2
#: Lennard-Jones energy of one atom above this (kJ/mol) marks it as clashing.
ATOM_LJ_CLASH_KJ = 20.0


def _add_oxt(top: app.Topology, pos: np.ndarray) -> tuple[app.Topology, np.ndarray]:
    """Add the terminal OXT the dumps omit, in the plane of CA, C, O."""
    new = app.Topology()
    out: list[np.ndarray] = []
    amap = {}
    for chain in top.chains():
        residues = list(chain.residues())
        nc = new.addChain(chain.id)
        for r in residues:
            nr = new.addResidue(r.name, nc, r.id)
            names = {a.name: a for a in r.atoms()}
            for a in r.atoms():
                amap[a] = new.addAtom(a.name, a.element, nr)
                out.append(pos[a.index])
            if r is residues[-1] and "OXT" not in names and {"CA", "C", "O"} <= set(names):
                ca, c, o = (pos[names[k].index] for k in ("CA", "C", "O"))
                # reflect O through the CA-C axis: the second carboxylate oxygen
                axis = (c - ca) / np.linalg.norm(c - ca)
                v = o - c
                oxt = c + 2 * np.dot(v, axis) * axis - v
                new.addBond(amap[names["C"]], new.addAtom("OXT", app.element.oxygen, nr))
                out.append(oxt)
    for b in top.bonds():
        if b[0] in amap and b[1] in amap:
            new.addBond(amap[b[0]], amap[b[1]])
    return new, np.array(out)


@lru_cache(maxsize=4)
def _template(cif: str):
    """Topology of the system, protein heavy-atom rows and ligand heavy-atom rows in dump order."""
    pdbx = app.PDBxFile(cif)
    atoms = list(pdbx.topology.atoms())
    prot = np.array([a.index for a in atoms if a.residue.name in PROTEIN])
    lig = np.array([a.index for a in atoms if a.residue.name not in PROTEIN and a.element is not None and a.element.symbol != "H"], dtype=int)
    names = np.array([a.residue.name for a in atoms])
    return pdbx.topology, prot, lig, names


LIGAND_FF = "gaff-2.11"
CCD_MOLS = Path.home() / ".boltz" / "mols"
GEN_CACHE = Path(__file__).resolve().parents[2] / "outputs/analysis/basin_structures/ligand_ff_cache.json"
_FF = None
_GEN: dict[str, object] = {}


def _ligands(top: app.Topology, xyz: np.ndarray, scored: str | None = None):
    """OpenFF molecules of every ligand residue, the scored one (``scored``, default the last) at the end."""
    res = [r for r in top.residues() if r.name not in PROTEIN]
    if not res:
        raise ValueError("no ligand residue")
    if scored is not None:
        res = [r for r in res if r.name != scored] + [r for r in res if r.name == scored]
    return [_ligand(r, xyz) for r in res]


def _ligand(residue, xyz: np.ndarray):
    """OpenFF molecule of one ligand residue with the dump's heavy-atom coordinates and added hydrogens."""
    import pickle

    from openff.toolkit import Molecule
    from rdkit import Chem

    res = [residue]
    atoms = [a for a in res[0].atoms() if a.element.symbol != "H"]
    with open(CCD_MOLS / f"{res[0].name}.pkl", "rb") as fh:
        mol = Chem.RemoveHs(pickle.load(fh))
    by_name = {a.name: a.index for a in atoms}
    names = [a.GetProp("name") for a in mol.GetAtoms()]
    if set(names) != set(by_name):
        raise ValueError(f"{res[0].name}: dump atoms {sorted(set(by_name) ^ set(names))} do not match the CCD molecule")
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, nm in enumerate(names):
        conf.SetAtomPosition(i, [float(v) for v in xyz[by_name[nm]]])
    mol.RemoveAllConformers()
    mol.AddConformer(conf)
    molh = Chem.AddHs(mol, addCoords=True)
    Chem.AssignStereochemistryFrom3D(molh)
    off = Molecule.from_rdkit(molh, allow_undefined_stereo=True, hydrogens_are_explicit=True)
    off.name = res[0].name
    return off, np.array(molh.GetConformer().GetPositions()) * 0.1


def _generator(offs):
    from openmmforcefields.generators import SystemGenerator

    key = "|".join(o.to_smiles() for o in offs)
    if key not in _GEN:
        GEN_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _GEN[key] = SystemGenerator(
            forcefields=["amber14-all.xml"], small_molecule_forcefield=LIGAND_FF, molecules=list(offs), cache=str(GEN_CACHE),
            forcefield_kwargs={"constraints": None, "rigidWater": False},
            nonperiodic_forcefield_kwargs={"nonbondedMethod": app.NoCutoff},
        )
    return _GEN[key]


def _ff() -> app.ForceField:
    global _FF
    if _FF is None:
        _FF = app.ForceField("amber14-all.xml")
    return _FF


def _platform(name: str):
    """OpenMM platform and its properties: one CPU thread, or one GPU in mixed precision."""
    if name == "CUDA":
        return mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"}
    return mm.Platform.getPlatformByName("CPU"), {"Threads": "1"}


def _relaxed(cif: str, coords: np.ndarray, with_ligand: bool, scored_ligand: str | None, platform: str) -> dict:
    """The structure with hydrogens added and relaxed (every heavy atom fixed), in an OpenMM context."""
    top, prot, lig, resnames = _template(cif)
    if scored_ligand is not None:
        lig = lig[resnames[lig] == scored_ligand]
    n = top.getNumAtoms()
    xyz = np.asarray(coords, dtype=np.float64)[:n]
    model = app.Modeller(top, (xyz * 0.1) * unit.nanometer)
    model.delete([a for a in model.topology.atoms() if a.residue.name not in PROTEIN])
    ptop, ppos = _add_oxt(model.topology, np.array(model.positions.value_in_unit(unit.nanometer)))
    model = app.Modeller(ptop, ppos * unit.nanometer)
    # Honour the requested platform during hydrogen placement too. OpenMM's
    # default would otherwise select a GPU even for a CPU scoring worker.
    plat, props = _platform(platform)
    model.addHydrogens(_ff(), platform=plat)
    lig_in_ff = False
    lig_error = None
    n_prot_atoms = None
    if lig.size and with_ligand:
        try:
            mols = _ligands(top, xyz, scored_ligand)
            for off, lpos in mols:
                # everything before the scored ligand (protein and any other ligand) is its environment
                n_prot_atoms = model.topology.getNumAtoms()
                model.add(off.to_topology().to_openmm(), lpos * unit.nanometer)
            system = _generator([m[0] for m in mols]).create_system(model.topology, molecules=[m[0] for m in mols])
            lig_in_ff = True
        except Exception as exc:  # noqa: BLE001 - fall back to the protein-only score
            lig_error = f"{type(exc).__name__}: {exc}"[:200]
            model = app.Modeller(ptop, ppos * unit.nanometer)
            model.addHydrogens(_ff(), platform=plat)
    if not lig_in_ff:
        system = _ff().createSystem(model.topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)
    groups = {"HarmonicBondForce": 1, "HarmonicAngleForce": 2, "PeriodicTorsionForce": 3, "NonbondedForce": 4, "CMMotionRemover": 0}
    nb = None
    for f in system.getForces():
        f.setForceGroup(groups.get(type(f).__name__, 5))
        if isinstance(f, mm.NonbondedForce):
            nb = f
    heavy = [a.index for a in model.topology.atoms() if a.element.symbol != "H"]
    for i in heavy:  # massless particles stay where the model put them
        system.setParticleMass(i, 0.0)
    integ = mm.VerletIntegrator(0.001)
    ctx = mm.Context(system, integ, plat, props)
    start = np.array(model.positions.value_in_unit(unit.nanometer))
    is_h = np.array([a.element.symbol == "H" for a in model.topology.atoms()])
    rng = np.random.default_rng(0)
    for attempt in range(4):
        # A hydrogen placed on top of another atom makes the first gradient infinite; nudge the hydrogens and retry.
        pos0 = start + (rng.normal(0.0, 0.01 * attempt, start.shape) * is_h[:, None] if attempt else 0.0)
        ctx.setPositions(pos0 * unit.nanometer)
        try:
            mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 300)
            if np.isfinite(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)):
                break
        except mm.OpenMMException:
            if attempt == 3:
                raise
    return {"prot": prot, "lig": lig, "xyz": xyz, "model": model, "system": system, "nb": nb, "ctx": ctx,
            "integ": integ, "heavy": np.array(heavy), "n_prot_atoms": n_prot_atoms, "lig_in_ff": lig_in_ff,
            "lig_error": lig_error}


def score(cif: str, coords: np.ndarray, with_ligand: bool = True, scored_ligand: str | None = None,
          platform: str = "CPU") -> dict:
    """Energy terms (kJ/mol) and clash measures of one structure; ``coords`` in Å in the dump's atom order.

    ``platform``: "CPU" (one thread, the default) or "CUDA" (mixed precision; the hydrogen relaxation and the energy
    terms run on the GPU, the pair analysis stays on the host)."""
    s = _relaxed(cif, coords, with_ligand, scored_ligand, platform)
    prot, lig, xyz, model, system, nb, ctx = (s[k] for k in ("prot", "lig", "xyz", "model", "system", "nb", "ctx"))
    n_prot_atoms, lig_in_ff, lig_error = s["n_prot_atoms"], s["lig_in_ff"], s["lig_error"]
    e = {k: ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(KJ) for k, g in
         (("bond", 1), ("angle", 2), ("torsion", 3), ("nonbonded", 4))}
    pos_min = ctx.getState(getPositions=True).getPositions(asNumpy=True)

    charge = np.array([nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(nb.getNumParticles())])
    # Lennard-Jones alone: the same system with every charge removed; per-atom LJ from the force-free pair sum.
    for i in range(nb.getNumParticles()):
        q, s, eps = nb.getParticleParameters(i)
        nb.setParticleParameters(i, 0.0, s, eps)
    for i in range(nb.getNumExceptions()):
        a, b, qq, s, eps = nb.getExceptionParameters(i)
        nb.setExceptionParameters(i, a, b, 0.0, s, eps)
    nb.updateParametersInContext(ctx)
    e["lj"] = ctx.getState(getEnergy=True, groups={4}).getPotentialEnergy().value_in_unit(KJ)
    e["coulomb"] = e["nonbonded"] - e["lj"]

    # Per-residue LJ: pair energies between heavy atoms more than three bonds apart (excluded and 1-4 pairs left out).
    p = np.array(pos_min.value_in_unit(unit.nanometer))
    sig = np.array([nb.getParticleParameters(i)[1].value_in_unit(unit.nanometer) for i in range(nb.getNumParticles())])
    eps = np.array([nb.getParticleParameters(i)[2].value_in_unit(KJ) for i in range(nb.getNumParticles())])
    excl = {(min(a, b), max(a, b)) for a, b, *_ in (nb.getExceptionParameters(i) for i in range(nb.getNumExceptions()))}
    from scipy.spatial import cKDTree

    pairs = cKDTree(p).query_pairs(0.45, output_type="ndarray")
    keep = np.array([(int(a), int(b)) not in excl for a, b in pairs], dtype=bool)
    pairs = pairs[keep]
    r = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1)
    s6 = (0.5 * (sig[pairs[:, 0]] + sig[pairs[:, 1]]) / r) ** 6
    elj = 4 * np.sqrt(eps[pairs[:, 0]] * eps[pairs[:, 1]]) * (s6 * s6 - s6)
    per_atom = np.zeros(len(p))
    np.add.at(per_atom, pairs[:, 0], 0.5 * elj)
    np.add.at(per_atom, pairs[:, 1], 0.5 * elj)
    res_of = np.array([a.residue.index for a in model.topology.atoms()])
    n_res = model.topology.getNumResidues()
    per_res = np.zeros(n_res)
    np.add.at(per_res, res_of, per_atom)
    residues = list(model.topology.residues())
    is_prot_res = np.array([r.name in PROTEIN for r in residues])
    n_res = int(is_prot_res.sum())
    worst = [int(i) for i in np.argsort(np.where(is_prot_res, per_res, -np.inf))[::-1][:5]]
    out = {
        **{k: float(v) for k, v in e.items()},
        "n_res": n_res,
        "lj_repulsive": float(elj[elj > 0].sum()),
        "n_clash_atoms": int((per_atom > ATOM_LJ_CLASH_KJ).sum()),
        "worst_residues": [[f"{residues[i].name}{residues[i].id}", float(per_res[i])] for i in worst if per_res[i] > 0],
    }
    out["ligand_in_ff"] = lig_in_ff
    if lig_error:
        out["ligand_error"] = lig_error
    if lig_in_ff:
        # protein-ligand interaction over all pairs (kJ/mol) and the ligand's own bond + angle strain
        li = np.arange(n_prot_atoms, len(p))
        pi = np.arange(n_prot_atoms)
        rr = np.linalg.norm(p[li][:, None, :] - p[pi][None, :, :], axis=2)
        s6 = (0.5 * (sig[li][:, None] + sig[pi][None, :]) / rr) ** 6
        out["lig_lj"] = float((4 * np.sqrt(eps[li][:, None] * eps[pi][None, :]) * (s6 * s6 - s6)).sum())
        out["lig_coulomb"] = float((138.935456 * charge[li][:, None] * charge[pi][None, :] / rr).sum())
        strain = 0.0
        for f in system.getForces():
            if isinstance(f, mm.HarmonicBondForce):
                for k in range(f.getNumBonds()):
                    a, b, r0, kk = f.getBondParameters(k)
                    if a >= n_prot_atoms and b >= n_prot_atoms:
                        d0 = np.linalg.norm(p[a] - p[b]) - r0.value_in_unit(unit.nanometer)
                        strain += 0.5 * kk.value_in_unit(KJ / unit.nanometer**2) * d0 * d0
            elif isinstance(f, mm.HarmonicAngleForce):
                for k in range(f.getNumAngles()):
                    a, b, c, t0, kk = f.getAngleParameters(k)
                    if min(a, b, c) >= n_prot_atoms:
                        u, v = p[a] - p[b], p[c] - p[b]
                        th = np.arccos(np.clip(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))
                        strain += 0.5 * kk.value_in_unit(KJ / unit.radian**2) * (th - t0.value_in_unit(unit.radian)) ** 2
        out["lig_strain"] = float(strain)
    if lig.size:
        d = np.linalg.norm(xyz[lig][:, None, :] - xyz[prot][None, :, :], axis=2)
        out["lig_min_dist"] = float(d.min())
        out["lig_clashes"] = int((d < LIGAND_CLASH_A).sum())
        out["lig_contacts_4A"] = int((d.min(axis=0) < 4.0).sum())
    return out


def tconf(cif: str, coords: np.ndarray, with_ligand: bool = True, scored_ligand: str | None = None,
          platform: str = "CUDA", probes: int = 4, step_A: float = 0.01, seed: int = 0) -> dict:
    """Ingredients of the configurational temperature on the hydrogen-relaxed surface of the heavy atoms.

    U(x) = min over the hydrogens of the all-atom energy, at fixed heavy atoms x. Its gradient is the heavy-atom
    force at the relaxed hydrogens (envelope theorem), and v.Hv along a Rademacher probe v comes from central
    differences of that force at x +- h v, re-relaxing the hydrogens from the relaxed positions at each displaced x.
    Returns |grad U|^2 in (kJ/mol/nm)^2 and the Hutchinson mean of v.Hv in kJ/mol/nm^2 over ``probes`` probes, so
    kT_conf = <|grad U|^2> / <lap U> in kJ/mol."""
    s = _relaxed(cif, coords, with_ligand, scored_ligand, platform)
    ctx, heavy = s["ctx"], s["heavy"]
    groups = {"bond": 1, "angle": 2, "torsion": 3, "nonbonded": 4}

    def forces(group: int | None = None) -> np.ndarray:
        st_ = ctx.getState(getForces=True) if group is None else ctx.getState(getForces=True, groups={group})
        return st_.getForces(asNumpy=True).value_in_unit(KJ / unit.nanometer)[heavy]

    def relax() -> None:
        mm.LocalEnergyMinimizer.minimize(ctx, 0.1, 2000)

    relax()
    pos0 = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    f0 = forces()
    h = step_A * 0.1
    rng = np.random.default_rng(seed)
    vhv = []
    vhv_g = {g: [] for g in groups}
    for _ in range(probes):
        v = rng.choice([-1.0, 1.0], size=f0.shape)
        fpm, fpm_g = [], []
        for sign in (1.0, -1.0):
            pos = pos0.copy()
            pos[heavy] += sign * h * v
            ctx.setPositions(pos * unit.nanometer)
            relax()
            fpm.append(forces())
            fpm_g.append({g: forces(i) for g, i in groups.items()})
        # H v = -(F(x + h v) - F(x - h v)) / (2 h)
        vhv.append(float(-(v * (fpm[0] - fpm[1])).sum() / (2.0 * h)))
        # the same difference of each force group's own force: its share of v.Hv (the shares add up to the total)
        for g in groups:
            vhv_g[g].append(float(-(v * (fpm_g[0][g] - fpm_g[1][g])).sum() / (2.0 * h)))
    return {"force_sq": float((f0 * f0).sum()), "laplacian": float(np.mean(vhv)), "laplacian_probes": vhv,
            "laplacian_by_group": {g: float(np.mean(x)) for g, x in vhv_g.items()},
            "n_heavy": int(heavy.size), "ligand_in_ff": s["lig_in_ff"], "step_A": step_A}


def _one(job: dict) -> dict:
    t0 = time.time()
    try:
        coords = np.load(job["npz"], allow_pickle=False)["coords"][int(job["row"])]
        res = score(job["cif"], coords, scored_ligand=job.get("ligand"))
        res["ok"] = True
    except Exception as exc:  # noqa: BLE001 - one unscoreable structure must not stop the batch
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    res["id"] = job["id"]
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--procs", type=int, default=1)
    args = ap.parse_args()
    jobs = json.loads(args.jobs.read_text())
    done = {r["id"]: r for r in json.loads(args.out.read_text())} if args.out.is_file() else {}
    todo = [j for j in jobs if j["id"] not in done or not done[j["id"]].get("ok")]
    print(f"{len(jobs)} structures, {len(todo)} to score, {args.procs} processes", flush=True)
    t0 = time.time()
    # One structure per system first, serially: it writes the ligand's charges to the cache the workers then read.
    first = {}
    for j in todo:
        first.setdefault(j["id"].split("|")[0], j)
    for j in first.values():
        res = _one(j)
        done[res["id"]] = res
        print(f"  warm-up {res['id']}: ok={res.get('ok')} ligand_in_ff={res.get('ligand_in_ff')} {res.get('ligand_error') or res.get('error') or ''} ({res['seconds']}s)", flush=True)
    todo = [j for j in todo if j["id"] not in done or not done[j["id"]].get("ok")]
    with mp.get_context("fork").Pool(args.procs) as pool:
        for k, res in enumerate(pool.imap_unordered(_one, todo), 1):
            done[res["id"]] = res
            if k % 20 == 0 or k == len(todo):
                args.out.write_text(json.dumps(list(done.values())))
                print(f"  {k}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    args.out.write_text(json.dumps(list(done.values())))
    bad = [r for r in done.values() if not r.get("ok")]
    print(f"done: {len(done) - len(bad)} scored, {len(bad)} failed" + (f"; first error: {bad[0]['error']}" if bad else ""))


if __name__ == "__main__":
    sys.exit(main())
