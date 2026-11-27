"""A third coordinate for chignolin (10 Nov 2026): the distance between the Tyr2 and Trp9 ring centroids of every stored
sample, from the coordinates in the cells' terminal ensembles, with the weights the paper's landscapes use.

The two CVs of Figure 4A (Asp3 N-Gly7 O, Asp3 N-Thr8 O) project state 2 (rings packed) and the misfolded hairpin of MD
(rings on opposite faces) onto neighbouring positions; the ring distance separates them. Only four CVs are stored per
sample, so the coordinates are read from ``tps_terminal_ensemble.npz`` of each cell (cold tier, restored to node-local
disk by ``fetch`` below; 5.3 GB) and matched row for row to the cell caches of the landscape analysis
(``landscape_states/cells/chignolin__<method>.npz``: CVs, log-weights, round, walker). The terminal ensembles of the
i.i.d. and OPES cells end at round 9,750, the caches at 10,000, so the last 250 rounds have no coordinates.

    HF_HOME=/scratch/mh7373/.huggingface /scratch/mh7373/tools/hf-storage/bin/python \
        scripts/paper/chignolin_states/ring_coordinate.py fetch /state/partition1/mh7373-chignolin-ring-20261110
    PYTHONPATH=src:. nice pixi run python scripts/paper/chignolin_states/ring_coordinate.py features \
        /state/partition1/mh7373-chignolin-ring-20261110

Output: ``outputs/analysis/chignolin_ring_20261110/samples_<method>.npz`` (one row per stored sample).
"""
import glob
import json
import shutil
import sys
import tarfile
import collections
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs/analysis/chignolin_ring_20261110"
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
HUB = "muhammadhasyim/tps-cofolding-additionals"
RING = {2: ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"], 9: ["CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"]}
RAD = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
CHUNK = 20000


def fetch(root: Path) -> None:
    from huggingface_hub import hf_hub_download

    for m in METHODS:
        f = f"outputs/ablation_5x11_af3/chignolin/{m}/tps_terminal_ensemble.npz"
        if not (root / f).is_file():
            hf_hub_download(repo_id=HUB, filename=f, repo_type="dataset", local_dir=root)
        print("terminal ensemble", m, round((root / f).stat().st_size / 1e9, 2), "GB", flush=True)
    cells = root / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    packs = collections.defaultdict(list)
    for f in sorted(glob.glob(str(REPO / "outputs/analysis/landscape_states/cells/chignolin__*.npz.hf-archive.json"))):
        j = json.load(open(f))
        dst = cells / Path(f).name.replace(".hf-archive.json", "")
        if not dst.is_file():
            packs[(j["repo_id"], j["revision"], j["remote_path"])].append((j["local_member"], dst))
    for (repo, rev, remote), members in packs.items():  # tar-shard packs: the members needed, then the pack is deleted
        p = Path(hf_hub_download(repo_id=repo, filename=remote, repo_type="dataset", revision=rev, local_dir=root / "packs"))
        with tarfile.open(p) as tar:
            for member, dst in members:
                with tar.extractfile(member) as s, dst.open("wb") as o:
                    shutil.copyfileobj(s, o)
                print("cell cache", dst.name, dst.stat().st_size // 10**6, "MB", flush=True)
        p.unlink()
    shutil.rmtree(root / "packs", ignore_errors=True)


def template() -> list[tuple[int, str, str]]:
    """(residue number, atom name, element) in the atom order of the terminal coordinates (the order of a dumped mmCIF)."""
    import gemmi

    f = sorted(glob.glob(str(REPO / "outputs/ablation_5x11_af3/chignolin/iid/checkpoints/step_*/structures/r000_w000.cif")))[0]
    return [(r.seqid.num, a.name, a.element.name) for r in gemmi.read_structure(f)[0][0] for a in r]


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - (b0 * b1n).sum(1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(1, keepdims=True) * b1n
    return np.degrees(np.arctan2((np.cross(b1n, v) * w).sum(1), (v * w).sum(1)))


def features(root: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    atoms = template()
    n_at = len(atoms)
    ix = {(r, n): i for i, (r, n, _e) in enumerate(atoms)}
    res = np.array([a[0] for a in atoms])
    el = np.array([a[2] for a in atoms])
    rad = np.array([RAD[e] for e in el], dtype=np.float32)
    polar = np.isin(el, ["N", "O"])
    # steric clashes: pairs of heavy atoms in residues two or more apart, at least one a carbon, overlapping by 0.4 A
    ii, jj = np.nonzero(((res[:, None] - res[None]) >= 2) & ~(polar[:, None] & polar[None]))
    lim = (rad[ii] + rad[jj] - 0.4).astype(np.float32)
    ty = [ix[(2, n)] for n in RING[2]]
    tr = [ix[(9, n)] for n in RING[9]]
    for m in METHODS:
        z = np.load(root / f"outputs/ablation_5x11_af3/chignolin/{m}/tps_terminal_ensemble.npz", allow_pickle=True)
        X = z["coords"][:, :n_at]
        cv = z["sample_cvs"]
        names = [str(n) for n in z["cv_names"]]
        n = len(X)
        out = {k: np.empty(n, dtype=np.float32) for k in ("N3_O7", "N3_O8", "ring_dist", "O1_N9", "phi6", "phi7", "psi7", "same_side", "e2e_ca")}
        out["n_clash"] = np.empty(n, dtype=np.int16)
        for a in range(0, n, CHUNK):
            x = X[a:a + CHUNK].astype(np.float32)
            at = lambda r, name: x[:, ix[(r, name)]]
            d = lambda p, q: np.linalg.norm(p - q, axis=1)
            s = slice(a, a + len(x))
            out["N3_O7"][s], out["N3_O8"][s], out["O1_N9"][s] = d(at(3, "N"), at(7, "O")), d(at(3, "N"), at(8, "O")), d(at(1, "O"), at(9, "N"))
            out["ring_dist"][s] = d(x[:, ty].mean(1), x[:, tr].mean(1))
            out["phi6"][s] = dihedral(at(5, "C"), at(6, "N"), at(6, "CA"), at(6, "C"))
            out["phi7"][s] = dihedral(at(6, "C"), at(7, "N"), at(7, "CA"), at(7, "C"))
            out["psi7"][s] = dihedral(at(7, "N"), at(7, "CA"), at(7, "C"), at(8, "N"))
            nrm = np.cross(at(3, "CA") - at(2, "CA"), at(9, "CA") - at(2, "CA"))
            side = ((at(2, "CB") - at(2, "CA")) * nrm).sum(1) * ((at(9, "CB") - at(9, "CA")) * nrm).sum(1)
            out["same_side"][s] = (side > 0).astype(np.float32)
            out["e2e_ca"][s] = d(at(1, "CA"), at(10, "CA"))
            out["n_clash"][s] = (np.linalg.norm(x[:, ii] - x[:, jj], axis=2) < lim).sum(1)
        # the stored CVs are these two distances: the check of the atom order
        err = max(float(np.abs(out["N3_O7"] - cv[:, names.index("d_asp3n_gly7o")]).max()),
                  float(np.abs(out["N3_O8"] - cv[:, names.index("d_asp3n_thr8o")]).max()))
        assert err < 2e-3, (m, err)
        # rows of the cell cache (the samples and weights of the landscapes): one block of consecutive rounds
        c = np.load(root / "cells" / f"chignolin__{m}.npz", allow_pickle=False)
        step = np.round(z["sample_times"]).astype(np.int32)
        n_w = int((step == step[0]).sum())
        off = (int(c["step"].min()) - 1) * n_w
        k = min(len(c["lw"]), n - off)
        assert np.array_equal(c["step"][:k], step[off:off + k]) and np.abs(c["cv"][:k] - cv[off:off + k]).max() < 1e-4, m
        lw = np.full(n, np.nan)
        lw[off:off + k] = c["lw"][:k]
        np.savez(OUT / f"samples_{m}.npz", step=step, walker=np.tile(np.arange(n_w, dtype=np.int16), n // n_w), lw=lw,
                 cv=cv, cv_names=np.array(names), estimator=str(c["estimator"]), **out)
        print(f"{m}: {n} samples, {n_w} walkers, rounds {step.min()}-{step.max()}, CV check {err:.1e} A, weights on {k} rows "
              f"(cache has {len(c['lw'])}; {len(c['lw']) - k} rows without coordinates), ring distance {np.percentile(out['ring_dist'], [1, 50, 99]).round(2)}",
              flush=True)


if __name__ == "__main__":
    {"fetch": fetch, "features": features}[sys.argv[1]](Path(sys.argv[2]))
