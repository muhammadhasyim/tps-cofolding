#!/usr/bin/env python
"""Implicit-solvent MD from a dumped model structure (energetics part 4, preliminary).

Runs in the standalone OpenMM environment (``/scratch/mh7373/envs/amber_ff``, see ``amber_energy.py``):

    /scratch/mh7373/envs/amber_ff/.pixi/envs/default/bin/python scripts/energetics/md_run.py NAME [NAME ...] \\
        --ns 20 --minutes 200 --platform CUDA

System: AMBER ff14SB for the protein (hydrogens and the C-terminal OXT added to the model's heavy atoms) and GAFF 2.11
with AM1-BCC charges for a ligand (the charges cached by ``amber_energy.py``), in OBC2 implicit solvent with mbondi2
radii (Amber igb=5), no cutoff, hydrogen bonds constrained, hydrogen mass 3 amu, Langevin 300 K, 4 fs.
Protocol: minimise; heat 100 -> 300 K over 150 ps with heavy-atom restraints (1000 kJ/mol/nm^2); release them
over 100 ps; production for ``--ns`` or until ``--minutes`` of wall time have passed. Frames every 20 ps. Writes
``outputs/analysis/energetics/md/traj/NAME.npz`` (heavy atoms in Å, all atoms too when the system has a ligand, so
MM/GBSA can be computed) and rewrites it every nanosecond, so a killed job keeps what it ran.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/progress_report"))
import amber_energy as ae  # noqa: E402

OUT = REPO / "outputs/analysis/energetics/md"
STEP_FS = 4.0
FRAME_PS = 20.0
#: mbondi2 radii (nm) and OBC screening factors by element (Amber's defaults for igb=5)
RADIUS = {"H": 0.12, "C": 0.17, "N": 0.155, "O": 0.15, "S": 0.18, "P": 0.185, "F": 0.15, "Cl": 0.17, "Br": 0.185,
          "I": 0.198}
SCREEN = {"H": 0.85, "C": 0.72, "N": 0.79, "O": 0.85, "S": 0.96, "P": 0.86, "F": 0.88}


def add_obc2(system: mm.System, top: app.Topology) -> None:
    """OBC2 implicit solvent with mbondi2 radii on every atom (protein and ligand alike)."""
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    gb = mm.GBSAOBCForce()
    gb.setNonbondedMethod(mm.GBSAOBCForce.NoCutoff)
    gb.setSolventDielectric(78.5)
    gb.setSoluteDielectric(1.0)
    bonded_to = {a.index: [] for a in top.atoms()}
    for a, b in top.bonds():
        bonded_to[a.index].append(b)
        bonded_to[b.index].append(a)
    for a in top.atoms():
        el = a.element.symbol
        r = RADIUS.get(el, 0.15)
        if el == "H" and bonded_to[a.index] and bonded_to[a.index][0].element.symbol == "N":
            r = 0.13  # mbondi2: hydrogens on nitrogen
        q = nb.getParticleParameters(a.index)[0]
        gb.addParticle(q, r, SCREEN.get(el, 0.8))
    system.addForce(gb)


def build(start: dict) -> dict:
    """Topology, positions (nm) and system of one start; ``lig`` are the ligand's atom indices (empty without one)."""
    top, prot, lig, resnames = ae._template(start["cif"])
    xyz = np.load(start["npz"])["coords"][int(start["row"])].astype(np.float64)[: top.getNumAtoms()]
    model = app.Modeller(top, (xyz * 0.1) * unit.nanometer)
    model.delete([a for a in model.topology.atoms() if a.residue.name not in ae.PROTEIN])
    ptop, ppos = ae._add_oxt(model.topology, np.array(model.positions.value_in_unit(unit.nanometer)))
    model = app.Modeller(ptop, ppos * unit.nanometer)
    model.addHydrogens(ae._ff(), pH=7.0)
    n_prot = model.topology.getNumAtoms()
    kw = {"constraints": app.HBonds, "hydrogenMass": 3.0 * unit.amu, "rigidWater": True}
    if lig.size:
        mols = ae._ligands(top, xyz)
        for off, lpos in mols:
            model.add(off.to_topology().to_openmm(), lpos * unit.nanometer)
        from openmmforcefields.generators import SystemGenerator

        gen = SystemGenerator(forcefields=["amber14-all.xml"], small_molecule_forcefield=ae.LIGAND_FF,
                              molecules=[m[0] for m in mols], cache=str(ae.GEN_CACHE), forcefield_kwargs=kw,
                              nonperiodic_forcefield_kwargs={"nonbondedMethod": app.NoCutoff})
        system = gen.create_system(model.topology, molecules=[m[0] for m in mols])
    else:
        system = ae._ff().createSystem(model.topology, nonbondedMethod=app.NoCutoff, **kw)
    add_obc2(system, model.topology)
    pos = np.array(model.positions.value_in_unit(unit.nanometer))
    return {"top": model.topology, "pos": pos, "system": system, "lig": np.arange(n_prot, len(pos)) if lig.size else
            np.array([], dtype=int), "n_prot": n_prot}


def atom_table(top: app.Topology) -> list[list]:
    return [[a.residue.chain.id, int(a.residue.id), a.residue.name, a.name, a.element.symbol] for a in top.atoms()]


def run(start: dict, ns: float, minutes: float, platform: str, seed: int) -> dict:
    t_wall = time.time()
    B = build(start)
    top, system = B["top"], B["system"]
    heavy = np.array([a.index for a in top.atoms() if a.element.symbol != "H"])
    # heavy-atom restraints for heating, scaled by a global parameter so they can be released
    rest = mm.CustomExternalForce("k_rest*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    rest.addGlobalParameter("k_rest", 1000.0)
    for p in ("x0", "y0", "z0"):
        rest.addPerParticleParameter(p)
    for i in heavy:
        rest.addParticle(int(i), B["pos"][i].tolist())
    system.addForce(rest)
    integ = mm.LangevinMiddleIntegrator(100 * unit.kelvin, 1.0 / unit.picosecond, STEP_FS * unit.femtosecond)
    integ.setRandomNumberSeed(seed)
    plat = mm.Platform.getPlatformByName(platform)
    props = {"Precision": "mixed"} if platform == "CUDA" else {"Threads": "1"}
    sim = app.Simulation(top, system, integ, plat, props)
    sim.context.setPositions(B["pos"] * unit.nanometer)
    sim.minimizeEnergy(tolerance=10.0, maxIterations=2000)
    e_min = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(ae.KJ)
    nstep = lambda ps: int(round(ps * 1000.0 / STEP_FS))  # noqa: E731
    sim.context.setVelocitiesToTemperature(100 * unit.kelvin, seed)
    for T in (100, 200, 300):
        integ.setTemperature(T * unit.kelvin)
        sim.step(nstep(50))
    for k in np.linspace(1000.0, 0.0, 6)[1:]:
        sim.context.setParameter("k_rest", float(k))
        sim.step(nstep(20))
    has_lig = B["lig"].size > 0
    frames, frames_all, times, epot = [], [], [], []
    per_frame = nstep(FRAME_PS)
    out = OUT / "traj" / f"{start['name']}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_frames = int(round(ns * 1000.0 / FRAME_PS))

    def save(final: bool) -> None:
        np.savez_compressed(
            out, xyz=np.array(frames, dtype=np.float32), xyz_all=np.array(frames_all, dtype=np.float32) if has_lig else
            np.zeros((0,)), time_ns=np.array(times), epot=np.array(epot), heavy=heavy, lig=B["lig"],
            n_prot=B["n_prot"], atoms=np.array(json.dumps(atom_table(top))), start=np.array(json.dumps(start)),
            e_min=e_min, platform=platform, final=final,
            ns_per_day=(len(times) * FRAME_PS / 1000.0) / max(time.time() - t0, 1e-9) * 86400.0)

    for f in range(n_frames):
        sim.step(per_frame)
        st = sim.context.getState(getPositions=True, getEnergy=True)
        p = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        frames.append(p[heavy])
        if has_lig:
            frames_all.append(p)
        times.append((f + 1) * FRAME_PS / 1000.0)
        epot.append(st.getPotentialEnergy().value_in_unit(ae.KJ))
        if (f + 1) % int(1000.0 / FRAME_PS) == 0:
            save(False)
        if time.time() - t_wall > minutes * 60.0:
            break
    save(True)
    rate = times[-1] / max(time.time() - t0, 1e-9) * 86400.0 if times else 0.0
    return {"name": start["name"], "ns": times[-1] if times else 0.0, "ns_per_day": rate, "atoms": top.getNumAtoms()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--ns", type=float, default=20.0)
    ap.add_argument("--minutes", type=float, default=200.0, help="wall-time budget per start, setup included")
    ap.add_argument("--platform", default="CUDA")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    starts = {s["name"]: s for s in json.loads((OUT / "starts.json").read_text())}
    for n in args.names:
        t = time.time()
        res = run(starts[n], args.ns, args.minutes, args.platform, args.seed)
        print(json.dumps(res), f"({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
