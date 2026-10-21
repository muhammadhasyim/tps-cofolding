#!/usr/bin/env python
"""Project the Src kinase Folding@home MSM (Shukla, Meng, Roux & Pande 2014) onto our Src CVs.

The MSM package (``MSM_2000states_csrc.tar.gz``, Stanford Digital Repository purl cm993jk8755, CC BY-SA 3.0)
holds the 2,000 cluster generators (``Gens.lh5``: all protein atoms of the kinase domain, chicken numbering) and
the equilibrium populations of the 1,769 states kept after trimming (``Data_l5/Populations.dat``, with
``Data_l5/Mapping.dat`` sending generator i to its state or -1). Each generator is mapped onto our Boltz-2 Src
input by sequence, then scored with the campaign's two CVs, ``rmsd_to_dfg_in`` and ``rmsd_to_dfg_out``: Cα RMSD to
the 2SRC-like and 1Y57-like references over the measured residues after a Kabsch fit on the align residues, both
restricted to residues the kinase-domain MSM contains. Each generator carries its state's population, so the
weighted histogram is a first, generator-level estimate of the MD free energy on our plane (a frame-level
estimate needs the trajectories).

    PYTHONPATH=src:. python scripts/md_reference/src_msm_projection.py
"""
from __future__ import annotations

import difflib
import json
from pathlib import Path

import numpy as np
import tables
import yaml

REPO = Path(__file__).resolve().parents[2]
MSM = Path("/scratch/mh7373/tps-cofolding/cache/md_reference/src_shukla2014/msm")
CAMPAIGN = REPO / "data/campaigns/studies/ablation_5x11/oneopes_kinase_dfg_opes_metad.yaml"
TOPO = REPO / "cache/boltz_prep/pilot/boltz_prep_src_dfg/processed/structures/src_dfg.npz"
OUT = REPO / "outputs/analysis/md_reference/src"
AA = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
      "HID": "H", "HIE": "H", "HIP": "H", "HSD": "H", "HSE": "H", "HSP": "H", "ILE": "I", "LEU": "L", "LYS": "K",
      "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "PTR": "Y",
      "NLE": "L", "ACE": "", "NME": "", "NH2": ""}


def kabsch_rmsd(mob: np.ndarray, ref: np.ndarray, fit: np.ndarray, meas: np.ndarray) -> float:
    pc, qc = mob[fit].mean(0), ref[fit].mean(0)
    u, _s, vt = np.linalg.svd((mob[fit] - pc).T @ (ref[fit] - qc))
    d = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    r = vt.T @ d @ u.T
    x = (mob - pc) @ r.T + qc
    return float(np.sqrt(((x[meas] - ref[meas]) ** 2).sum(1).mean()))


def ranges(spec) -> set[int]:
    return {r for lo, hi in spec for r in range(int(lo), int(hi) + 1)}


def main() -> None:
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.physics.cv.live_atoms import LiveAtomTable

    cfg = yaml.safe_load(CAMPAIGN.read_text())
    states = cfg["study"]["reference_states"] if "study" in cfg else cfg["reference_states"]
    t = LiveAtomTable.from_boltz_structure(load_topo(TOPO)[0])
    n = int(t.n_live)
    resseq = np.array([int(t.resseq[k]) for k in range(n)])
    name = np.array([str(t.atom_name[k]).upper() for k in range(n)])
    ca_ours = {int(resseq[k]): k for k in range(n) if name[k] == "CA"}
    seq_ours = yaml.safe_load((REPO / "data/boltz_yamls/pilot/src_dfg.yaml").read_text())["sequences"][0]["protein"]["sequence"]

    with tables.open_file(str(MSM / "Gens.lh5")) as f:
        xyz = np.asarray(f.root.XYZList[:], dtype=np.float64) * 0.01  # lossy lh5: integer pm (nm x 1000) -> Å
        rid = np.asarray(f.root.ResidueID[:])
        rnm = [x.decode() if isinstance(x, bytes) else str(x) for x in f.root.ResidueNames[:]]
        anm = [x.decode() if isinstance(x, bytes) else str(x) for x in f.root.AtomNames[:]]
    ca_g = [i for i, a in enumerate(anm) if a.strip() == "CA"]
    g_res = [int(rid[i]) for i in ca_g]
    seq_g = "".join(AA.get(rnm[i].strip(), "X") for i in ca_g)
    sm = difflib.SequenceMatcher(None, seq_ours, seq_g, autojunk=False)
    ours_to_g: dict[int, int] = {}
    for a, b, size in sm.get_matching_blocks():
        for j in range(size):
            ours_to_g[a + j + 1] = b + j  # our resseq is 1-based along the input sequence
    ident = sum(s for _, _, s in sm.get_matching_blocks())
    pops = np.loadtxt(MSM / "Data_l5/Populations.dat")
    mapping = np.loadtxt(MSM / "Data_l5/Mapping.dat").astype(int)
    w = np.where(mapping >= 0, pops[np.clip(mapping, 0, None)], 0.0)
    print(f"Gens {xyz.shape}, MSM residues {g_res[0]}..{g_res[-1]} ({len(seq_g)}); matched {ident} of our "
          f"{len(seq_ours)} residues; populations sum {pops.sum():.4f}, generators kept {(mapping >= 0).sum()}")

    out: dict = {"weight": w}
    report: dict = {"matched_residues": ident, "n_generators": int(len(w)), "states": {}}
    for key, st in states.items():
        z = np.load(REPO / st["native_x1_npz"])
        ref_all = z["x1"][0].astype(np.float64)
        fit_r = sorted(r for r in ranges(st["align_residues"]) if r in ours_to_g and r in ca_ours)
        meas_r = sorted(r for r in ranges(st["measure_residues"]) if r in ours_to_g and r in ca_ours)
        ref = np.array([ref_all[ca_ours[r]] for r in fit_r + meas_r])
        gi = [ca_g[ours_to_g[r]] for r in fit_r + meas_r]
        fit = np.arange(len(fit_r))
        meas = np.arange(len(fit_r), len(fit_r) + len(meas_r))
        cv = np.array([kabsch_rmsd(g[gi], ref, fit, meas) for g in xyz])
        out[f"rmsd_to_{key}_A"] = cv
        report["states"][key] = {"pdb": str(z["pdb_id"]), "fit_residues": len(fit_r), "measured_residues": len(meas_r),
                                 "measure_spec": st["measure_residues"], "weighted_mean_A": float((w * cv).sum() / w.sum()),
                                 "range_A": [float(cv.min()), float(cv.max())]}
        print(key, report["states"][key])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "shukla2014_msm_gens_cvs.npz", **out)
    (OUT / "shukla2014_msm_gens_cvs.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
