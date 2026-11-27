"""Structural features of chignolin: of the structures a run dumped, and of every stored sample.

``hairpin_features`` reads one dumped structure and returns the quantities by which the simulation literature
tells the native from the misfolded hairpin: backbone hydrogen-bond distances, the dihedrals of the turn, the
arrangement of the Tyr2 and Trp9 side chains, compactness, and stereochemical checks (peptide omega, C-alpha
chirality, closest non-bonded contact). ``ensemble_features`` computes the smaller set that serves as further
coordinates for every sample of a terminal ensemble at once, and ``sample_table`` joins it with the weights of
the landscape's cell file.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis.settings import ContactSettings
from tps_cofolding.analysis.structure_features import (
    chain_handedness,
    clash_pairs,
    count_clashes,
    dihedral,
    min_contact,
    same_face,
)
from tps_cofolding_paper.chignolin_misfold.tables import N_RESIDUES, PLANE, RINGS

__all__ = ["calpha", "ensemble_features", "hairpin_features", "sample_table"]

#: rows of an ensemble handled at once
CHUNK = 20000


def calpha(path: str | Path) -> np.ndarray:
    """C-alpha coordinates of the first chain of a structure file."""
    import gemmi

    return np.array([[a.pos.x, a.pos.y, a.pos.z] for r in gemmi.read_structure(str(path))[0][0] for a in r
                     if a.name == "CA"])


def hairpin_features(path: str | Path) -> dict[str, Any] | None:
    """The features of one dumped structure (``None`` when it does not hold ten residues).

    Distances are in angstrom and angles in degrees. ``same_side`` is 1 when the Tyr2 and Trp9 side chains point
    to the same face of the plane through the strands, ``n_D`` counts residues with the handedness of a D amino
    acid, ``n_cis`` peptide bonds nearer cis than trans. ``ca`` holds the C-alpha coordinates.
    """
    import gemmi

    R = list(gemmi.read_structure(str(path))[0][0])
    if len(R) != N_RESIDUES:
        return None

    def at(i: int, name: str) -> np.ndarray | None:
        a = R[i].find_atom(name, "*")
        return None if a is None else np.array([a.pos.x, a.pos.y, a.pos.z])

    def d(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    def dih(*p: np.ndarray) -> float:
        return float(dihedral(*p))

    n = N_RESIDUES
    N = [at(i, "N") for i in range(n)]
    CA = np.array([at(i, "CA") for i in range(n)])
    C = [at(i, "C") for i in range(n)]
    O = [at(i, "O") for i in range(n)]
    out: dict[str, Any] = {"N3_O8": d(N[2], O[7]), "N3_O7": d(N[2], O[6]), "O1_N10": d(O[0], N[9]), "O1_N9": d(O[0], N[8]),
                           "O3_N6": d(O[2], N[5]), "O3_N7": d(O[2], N[6]), "O3_N8": d(O[2], N[7])}
    og6, og8 = at(5, "OG1"), at(7, "OG1")
    out["OG6_OG8"] = d(og6, og8) if og6 is not None and og8 is not None else np.nan
    for i in range(2, 8):
        out[f"phi{i + 1}"] = dih(C[i - 1], N[i], CA[i], C[i])
        out[f"psi{i + 1}"] = dih(N[i], CA[i], C[i], N[i + 1])
    omega = [dih(CA[i], C[i], N[i + 1], CA[i + 1]) for i in range(n - 1)]
    out["omega_max_dev"] = max(abs(abs(w) - 180) for w in omega)
    out["n_cis"] = sum(abs(w) < 90 for w in omega)
    chir = [float(chain_handedness(N[i], CA[i], C[i], cb)) for i in range(n) for cb in [at(i, "CB")] if cb is not None]
    out["n_D"] = int(sum(c < 0 for c in chir))
    (tyr, tyr_ring), (trp, trp_ring) = sorted(RINGS.items())
    ty = np.mean([at(tyr - 1, a) for a in tyr_ring], axis=0)
    tr = np.mean([at(trp - 1, a) for a in trp_ring], axis=0)
    out["ring_dist"] = d(ty, tr)
    # side of the hairpin: the CA->CB direction of Tyr2 and of Trp9 along the normal of the plane through the strands
    nrm = np.cross(CA[tyr] - CA[tyr - 1], CA[trp - 1] - CA[tyr - 1])
    nrm /= np.linalg.norm(nrm)
    out["same_side"] = float(np.sign((at(tyr - 1, "CB") - CA[tyr - 1]) @ nrm) == np.sign((at(trp - 1, "CB") - CA[trp - 1]) @ nrm))
    out["e2e_ca"] = d(CA[0], CA[n - 1])
    out["rg_ca"] = float(np.sqrt(((CA - CA.mean(0)) ** 2).sum(1).mean()))
    heavy = [(i, np.array([a.pos.x, a.pos.y, a.pos.z])) for i, r in enumerate(R) for a in r if a.element.name != "H"]
    out["min_contact"] = min_contact(np.array([h[1] for h in heavy]), [h[0] for h in heavy])
    out["ca"] = CA
    return out


def ensemble_features(
    coords: np.ndarray,
    atoms: Sequence[tuple[int, str, str]],
    contacts: ContactSettings = ContactSettings(),
) -> dict[str, np.ndarray]:
    """Further coordinates of every structure of an ensemble.

    ``coords`` is ``(n, padded atoms, 3)`` and ``atoms`` the ``(residue number, atom name, element)`` of the
    real atoms in the order of the coordinates. Returned in single precision: the two backbone distances of the
    plane (``N3_O7``, ``N3_O8``), the distance between the centroids of the Tyr2 and Trp9 rings (``ring_dist``),
    Gly1 O - Trp9 N (``O1_N9``), three dihedrals of the turn, whether the two side chains share a face
    (``same_side``), the end-to-end C-alpha distance and the number of steric clashes (``n_clash``).
    """
    n_at = len(atoms)
    ix = {(r, name): i for i, (r, name, _e) in enumerate(atoms)}
    pairs = clash_pairs([a[0] for a in atoms], [a[2] for a in atoms], contacts)
    (tyr, tyr_ring), (trp, trp_ring) = sorted(RINGS.items())
    ty = [ix[(tyr, a)] for a in tyr_ring]
    tr = [ix[(trp, a)] for a in trp_ring]
    X = coords[:, :n_at]
    n = len(X)
    out = {k: np.empty(n, dtype=np.float32) for k in ("N3_O7", "N3_O8", "ring_dist", "O1_N9", "phi6", "phi7", "psi7",
                                                     "same_side", "e2e_ca")}
    out["n_clash"] = np.empty(n, dtype=np.int16)
    for a in range(0, n, CHUNK):
        x = X[a:a + CHUNK].astype(np.float32)
        s = slice(a, a + len(x))

        def at(r: int, name: str, x: np.ndarray = x) -> np.ndarray:
            return x[:, ix[(r, name)]]

        def d(p: np.ndarray, q: np.ndarray) -> np.ndarray:
            return np.linalg.norm(p - q, axis=1)

        out["N3_O7"][s], out["N3_O8"][s], out["O1_N9"][s] = d(at(3, "N"), at(7, "O")), d(at(3, "N"), at(8, "O")), d(at(1, "O"), at(9, "N"))
        out["ring_dist"][s] = d(x[:, ty].mean(1), x[:, tr].mean(1))
        out["phi6"][s] = dihedral(at(5, "C"), at(6, "N"), at(6, "CA"), at(6, "C"))
        out["phi7"][s] = dihedral(at(6, "C"), at(7, "N"), at(7, "CA"), at(7, "C"))
        out["psi7"][s] = dihedral(at(7, "N"), at(7, "CA"), at(7, "C"), at(8, "N"))
        out["same_side"][s] = same_face(x, (ix[(tyr, "CA")], ix[(tyr + 1, "CA")], ix[(trp, "CA")]),
                                        (ix[(tyr, "CA")], ix[(tyr, "CB")]), (ix[(trp, "CA")], ix[(trp, "CB")])).astype(np.float32)
        out["e2e_ca"][s] = d(at(1, "CA"), at(N_RESIDUES, "CA"))
        out["n_clash"][s] = count_clashes(x, pairs)
    return out


def sample_table(
    features: dict[str, np.ndarray],
    cv: np.ndarray,
    names: Sequence[str],
    times: np.ndarray,
    cell: Any,
) -> dict[str, Any]:
    """The features of every stored sample joined with the weights of the landscape's cell file.

    ``cv``, ``names`` and ``times`` are the stored collective variables and rounds of the terminal ensemble, and
    ``cell`` the opened cell file of the same run (its samples after burn-in, with log-weights). The cell file
    is one block of consecutive rounds of the ensemble; rows of the ensemble outside it get a log-weight of
    ``nan``. Two checks guard the atom order and the row order: the two backbone distances computed from the
    coordinates are the stored collective variables, and the rounds and variables of the block are those of the
    cell file. The arrays returned are those of ``samples_<method>.npz``.
    """
    n = len(cv)
    names = [str(x) for x in names]
    err = max(float(np.abs(features["N3_O7"] - cv[:, names.index(PLANE[0])]).max()),
              float(np.abs(features["N3_O8"] - cv[:, names.index(PLANE[1])]).max()))
    if not err < 2e-3:
        raise ValueError(f"the distances of the coordinates differ from the stored variables by {err:.2e} angstrom")
    step = np.round(times).astype(np.int32)
    n_w = int((step == step[0]).sum())
    off = (int(cell["step"].min()) - 1) * n_w
    k = min(len(cell["lw"]), n - off)
    if not (np.array_equal(cell["step"][:k], step[off:off + k]) and np.abs(cell["cv"][:k] - cv[off:off + k]).max() < 1e-4):
        raise ValueError("the rows of the cell file are not a block of consecutive rounds of the ensemble")
    lw = np.full(n, np.nan)
    lw[off:off + k] = cell["lw"][:k]
    return {"step": step, "walker": np.tile(np.arange(n_w, dtype=np.int16), n // n_w), "lw": lw, "cv": cv,
            "cv_names": np.array(names), "estimator": str(cell["estimator"]), **features}
