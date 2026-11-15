"""How close the independent ensemble of each EF-Tu input is to the crystal of its state (15 Nov 2026).

    PYTHONPATH=src:. .pixi/envs/default/bin/python -m scripts.paper.eftu_accuracy
For every dumped i.i.d. structure of an input (``outputs/eftu_switch_af3/<input>/iid``, replica 0) and the crystal of
that biochemical state, on C-alpha atoms resolved in the crystal:
    fold of domain I (without switch I), II and III   each domain superposed on itself
    switch I                                          residues 45-61 after superposing domain I
    domain arrangement                                domain I after superposing domains II-III
and the pose of the nucleotide (hard minimum over its symmetry, ``xtal_rmsd/<input>__iid.npz``), of the tRNA
(phosphorus atoms after superposing the protein on 1TTT) and of aurodox (after superposing its site on 1HA3).
Crystals: GppNHp 1EXM, ternary complex 1TTT, GDP 1TUI, GDP with aurodox 1HA3; the nucleotide-free protein has no
crystal and is set against 1EXM. Writes outputs/analysis/eftu_expanded_20261101/accuracy_iid.json (10%, median, 90%).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CELLS = REPO / "outputs/eftu_switch_af3"
EX = REPO / "outputs/analysis/eftu_expanded_20261101"
PILOT = REPO / "cache/bm_targets/pilot"
N_PROT = 3127
DOM = {"domain I": [r for r in range(1, 211) if not 40 <= r <= 61], "domain II": list(range(211, 311)), "domain III": list(range(311, 404))}
INPUTS = [("eftu_apo", "nucleotide-free", "1EXM", None), ("eftu_gnp", "GppNHp", "1EXM", "gnp"),
          ("eftu_ternary", "ternary complex", "1TTT", "ternary"), ("eftu_gdp", "GDP", "1TUI", "gdp"),
          ("eftu_aurodox", "GDP, aurodox", "1HA3", "aurodox")]


def kabsch_rmsd(X: np.ndarray, R: np.ndarray, fit: np.ndarray, meas: np.ndarray) -> np.ndarray:
    """RMSD over ``meas`` of every structure X[k] to R after superposing ``fit`` (indices into the residue axis)."""
    cx, cr = X[:, fit].mean(1, keepdims=True), R[fit].mean(0)
    H = np.einsum("kni,nj->kij", X[:, fit] - cx, R[fit] - cr)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    U[:, :, -1] *= d[:, None]
    rot = U @ Vt
    moved = np.einsum("kni,kij->knj", X[:, meas] - cx, rot) + cr
    return np.sqrt(((moved - R[meas]) ** 2).sum(-1).mean(-1))


def crystal_ca(pdb: str, ca_atom: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """C-alpha coordinates of the crystal by residue (403, 3) and which are resolved."""
    if pdb == "1TTT":
        z = np.load(REPO / "cache/xtal_refs/eftu_switch/eftu_ternary_trna_1TTT.npz", allow_pickle=True)
        pos = {int(i): k for k, i in enumerate(z["align_idx"])}
        ref = np.array([z["align_ref"][pos[int(i)]] if int(i) in pos else np.zeros(3) for i in ca_atom])
        return ref, np.array([int(i) in pos for i in ca_atom])
    f = {"1EXM": "cryptic_apo_native_x1", "1TUI": "cryptic_gdp_form_native_x1", "1HA3": "cryptic_holo_native_x1"}[pdb]
    z = np.load(PILOT / f"{f}.npz", allow_pickle=True)
    x, m = z["x1"][0], z["atom_mask"][0]
    ok = (m > 0.5) & (np.linalg.norm(x, axis=1) >= 1.0)
    return x[ca_atom], ok[ca_atom]


def main() -> None:
    from scripts.paper.string_drag.systems import read_cif

    out = {}
    for cell, label, pdb, tag in INPUTS:
        files = sorted(glob.glob(str(CELLS / cell / "iid/checkpoints/step_*/structures/all_walkers.npz")))
        X = np.concatenate([np.load(f)["coords"][np.load(f)["replica_idx"] == 0] for f in files]).astype(float)
        atoms, _ = read_cif(sorted(glob.glob(str(CELLS / cell / "iid/checkpoints/step_*/structures/r000_w*.cif")))[0])
        ca_atom = np.array([i for i, a in enumerate(atoms[:N_PROT]) if a[2] == "CA"])
        assert len(ca_atom) == 403
        C = X[:, ca_atom]  # (structures, 403, 3)
        ref, ok = crystal_ca(pdb, ca_atom)
        idx = lambda residues: np.array([r - 1 for r in residues if ok[r - 1]])  # noqa: E731
        res = {}
        for name, rr in DOM.items():
            res[f"fold of {name}"] = kabsch_rmsd(C, ref, idx(rr), idx(rr))
        res["switch I"] = kabsch_rmsd(C, ref, idx(range(1, 211)), idx(range(45, 62)))
        res["domain arrangement"] = kabsch_rmsd(C, ref, idx(range(211, 404)), idx(range(1, 211)))
        if tag is not None:
            res["nucleotide pose"] = np.load(EX / "xtal_rmsd" / f"{tag}__iid.npz")["new_core_min"]
        if cell == "eftu_ternary":
            z = np.load(REPO / "cache/xtal_refs/eftu_switch/eftu_ternary_trna_1TTT.npz", allow_pickle=True)
            both = np.concatenate([z["align_idx"], z["trna_idx"]])
            R = np.concatenate([z["align_ref"], z["trna_ref"]])
            na = len(z["align_idx"])
            res["tRNA pose"] = kabsch_rmsd(X[:, both], R, np.arange(na), np.arange(na, len(both)))
        if cell == "eftu_aurodox":
            import torch

            from scripts.paper.string_drag.sys_eftu_lig import eftu_aurodox

            S = eftu_aurodox(1)
            n = len(S["atoms"])
            res["aurodox pose"] = np.array([float(S["cv"](x[:n])[0][1]) for x in X])
            del torch
        q = lambda v: [round(float(t), 3) for t in np.percentile(v[np.isfinite(v)], [10, 50, 90])]  # noqa: E731
        out[cell] = {"label": label, "crystal": pdb, "own_crystal": tag is not None, "n_structures": int(len(X)),
                     "n_ca_resolved": int(ok.sum()), "metrics": {k: q(v) for k, v in res.items()}}
        if cell == "eftu_aurodox":
            v = res["aurodox pose"]
            out[cell]["aurodox_within_2A"] = round(float((v <= 2.0).mean()), 4)
        print(cell, label, pdb, len(X), {k: out[cell]["metrics"][k][1] for k in out[cell]["metrics"]}, flush=True)
    (EX / "accuracy_iid.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
