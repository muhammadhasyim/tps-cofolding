"""Made-up inputs for the tests of the comparison with reference and deposited structures.

One small protein: 36 residues with one atom each (its C-alpha) and four padding rows, a rigid core (residues 1 to
20) and a mobile part (21 to 36). Two references: the first resolves every residue, the second lacks two residues
and has the mobile part turned about an axis through the core. The ensemble is the first reference with noise;
part of it has the mobile part moved toward the second reference. :func:`build` returns everything the port and the
original functions need, from one seed, so that the tool that writes the references and the tests agree on the
inputs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_RES, N_PAD = 36, 4
CORE, MEASURED = [(1, 20)], [(21, 36)]
STATES = ("REFA", "REFB")
LABELS = ("all", "lab1", "lab2")
PAIR = ("lab1", "lab2")
EXCLUDED = {"REFA": (36,)}
N_BLOCKS, CHUNK = 4, 32
SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPI"
#: deposited chains of the case: name -> (first residue, last residue, turn of the mobile part in units of the
#: turn of the second reference, noise in angstrom, substitutions)
CHAINS = {"1AAA_A": (1, 36, 0.0, 0.05, 0), "1BBB_A": (1, 36, 1.0, 0.05, 2), "1CCC_A": (3, 34, 0.5, 0.1, 4),
          "1DDD_A": (1, 18, 0.0, 0.05, 0), "1EEE_B": (12, 36, 1.0, 0.2, 1)}
ELEMENTS = {"mobile": [(21, 36)], "tip": [(30, 36)]}


@dataclass
class Case:
    ca: dict            # residue number -> column
    atom_index: dict    # (chain, residue number, atom name) -> column
    xyz: dict           # reference name -> (atoms, 3)
    mask: dict          # reference name -> (atoms,)
    X: np.ndarray       # (n, atoms, 3) single precision, as a run stores it
    weights: np.ndarray
    rounds: np.ndarray
    masks: list         # one mask per label
    chains: dict        # name -> (sequence, C-alpha positions)


def _turn(x: np.ndarray, angle: float) -> np.ndarray:
    """The mobile part of ``x`` turned by ``angle`` about the z axis through residue 20."""
    out = x.copy()
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    out[20:N_RES] = (x[20:N_RES] - x[19]) @ R.T + x[19]
    return out


def build(seed: int = 7, n_rounds: int = 8, walkers: int = 12) -> Case:
    rng = np.random.default_rng(seed)
    t = np.arange(N_RES)
    helix = np.column_stack([2.3 * np.cos(1.745 * t), 2.3 * np.sin(1.745 * t), 1.5 * t])
    a = np.zeros((N_RES + N_PAD, 3))
    a[:N_RES] = helix + rng.normal(scale=0.3, size=helix.shape)
    b = _turn(a, 0.9)
    b[:N_RES] += rng.normal(scale=0.05, size=(N_RES, 3))
    b = b @ np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]]).T + np.array([3.0, -2.0, 5.0])
    mask_a = np.zeros(N_RES + N_PAD, bool)
    mask_a[:N_RES] = True
    mask_b = mask_a.copy()
    mask_b[[4, 27]] = False
    n = n_rounds * walkers
    moved = rng.random(n) < 0.3
    X = np.zeros((n, N_RES + N_PAD, 3))
    for i in range(n):
        x = _turn(a, 0.9 * rng.uniform(0.6, 1.0)) if moved[i] else a.copy()
        x[:N_RES] += rng.normal(scale=0.25, size=(N_RES, 3)) * np.linspace(0.5, 1.5, N_RES)[:, None]
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.sign(np.linalg.det(q))
        X[i] = x @ q.T + rng.normal(scale=4.0, size=3)
        X[i, N_RES:] = 0.0
    weights = np.exp(rng.normal(scale=0.7, size=n))
    rounds = np.repeat(np.arange(1, n_rounds + 1), walkers)
    ca = {r: r - 1 for r in range(1, N_RES + 1)}
    chains = {}
    for name, (first, last, turn, noise, subs) in CHAINS.items():
        x = _turn(a, 0.9 * turn)[first - 1:last] + rng.normal(scale=noise, size=(last - first + 1, 3))
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.sign(np.linalg.det(q))
        seq = list(SEQUENCE[first - 1:last])
        for k in rng.choice(len(seq), subs, replace=False):
            seq[k] = "W"
        chains[name] = ("".join(seq), x @ q.T + rng.normal(scale=10.0, size=3))
    return Case(ca=ca, atom_index={("A", r, "CA"): i for r, i in ca.items()}, xyz={"REFA": a, "REFB": b},
                mask={"REFA": mask_a, "REFB": mask_b}, X=X.astype(np.float32), weights=weights, rounds=rounds,
                masks=[np.ones(n, bool), ~moved, moved], chains=chains)
