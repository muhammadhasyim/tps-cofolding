"""How one part of a structure moves against another between two structures, and how far an ensemble lies from a
reference after superposition.

Between two structures (for instance the representative structures of two states):

* both are superposed on a *fixed* part (:func:`superpose`);
* the *moving* part is then carried from the first structure onto the second by its best-fit rotation and
  translation (:func:`best_fit`). The angle of that rotation is the turn of the part
  (:func:`rotation_angle`, ``theta = arccos((tr R - 1) / 2)``), its axis and the point of the axis nearest the
  part give the hinge (:func:`screw_axis`), and the RMSD that remains after the fit says how rigid the motion
  is (:func:`rigid_turn`);
* for a small molecule the same fit gives the shift of its centroid, its turn and its internal change, the RMSD
  that remains after the fit (:func:`body_motion`).

For an ensemble against one reference, :func:`rmsd_to_reference` gives for every structure the RMSD over one set
of atoms after superposing another; :func:`mean_structure` the mean positions and the root-mean-square
fluctuation of a set of structures superposed on a reference.

All coordinates are arrays in angstrom; which atoms are fixed, moving, superposed or measured is the caller's
choice, given as matching rows of the arrays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "BodyMotion",
    "RigidTurn",
    "best_fit",
    "body_motion",
    "mean_structure",
    "rigid_turn",
    "rmsd_to_reference",
    "rotation_angle",
    "screw_axis",
    "superpose",
]


def best_fit(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The proper rotation ``R`` and translation ``t`` with ``P @ R.T + t`` closest to ``Q`` (least squares)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def rotation_angle(R: np.ndarray) -> float:
    """The angle of a rotation in degrees, from its trace."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def screw_axis(R: np.ndarray, t: np.ndarray, near: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Angle in degrees, unit axis (right-handed for that angle) and the point of the axis nearest ``near`` of
    the motion ``x -> x @ R.T + t``."""
    ang = rotation_angle(R)
    a = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float)
    norm_a = float(np.linalg.norm(a))
    if norm_a < 1e-12:
        if ang > 90.0:
            vals, vecs = np.linalg.eigh(0.5 * (R + R.T))
            a = vecs[:, int(np.argmax(vals))].astype(float)
            a /= float(np.linalg.norm(a))
        else:
            t_norm = float(np.linalg.norm(t))
            a = (np.asarray(t, dtype=float) / t_norm) if t_norm > 1e-12 else np.array([0.0, 0.0, 1.0])
            return ang, a, np.asarray(near, dtype=float).copy()
    else:
        a /= norm_a
    c = np.linalg.lstsq(np.eye(3) - R, t - (t @ a) * a, rcond=None)[0]
    return ang, a, c + ((near - c) @ a) * a


def superpose(X: np.ndarray, fixed: np.ndarray, onto: np.ndarray) -> np.ndarray:
    """``X`` moved by the best fit of its rows ``fixed`` (an array of coordinates of the same structure) onto
    ``onto``."""
    R, t = best_fit(fixed, onto)
    return X @ R.T + t


@dataclass(frozen=True)
class RigidTurn:
    """The turn of a part between two structures in the frame of a fixed part.

    Attributes
    ----------
    angle :
        The angle of the best-fit rotation, in degrees.
    axis, point :
        Unit vector of the axis and the point of the axis nearest the centroid of the part in the first
        structure.
    residual :
        RMSD of the part that remains after the fit: small when the part moves as one rigid body.
    rms, largest :
        Root-mean-square and largest displacement of the atoms of the part.
    """

    angle: float
    axis: np.ndarray
    point: np.ndarray
    residual: float
    rms: float
    largest: float


def rigid_turn(P0: np.ndarray, P1: np.ndarray) -> RigidTurn:
    """The turn that carries the part ``P0`` onto ``P1``; both are given in the frame of the fixed part."""
    R, t = best_fit(P0, P1)
    angle, axis, point = screw_axis(R, t, P0.mean(0))
    d = np.linalg.norm(P1 - P0, axis=1)
    return RigidTurn(angle=angle, axis=axis, point=point,
                     residual=float(np.sqrt((((P0 @ R.T + t) - P1) ** 2).sum(1).mean())),
                     rms=float(np.sqrt((d ** 2).mean())), largest=float(d.max()))


@dataclass(frozen=True)
class BodyMotion:
    """The motion of a small body between two structures in the frame of a fixed part.

    Attributes
    ----------
    shift :
        Distance between its two centroids.
    turn :
        Angle of its best-fit rotation, in degrees.
    internal :
        RMSD that remains after that fit: the change of its own shape.
    rmsd :
        RMSD of its atoms without a fit.
    """

    shift: float
    turn: float
    internal: float
    rmsd: float


def body_motion(A: np.ndarray, B: np.ndarray) -> BodyMotion:
    """The motion that carries the atoms ``A`` onto ``B``; both are given in the frame of the fixed part."""
    R, t = best_fit(A, B)
    return BodyMotion(shift=float(np.linalg.norm(B.mean(0) - A.mean(0))), turn=rotation_angle(R),
                      internal=float(np.sqrt((((A @ R.T + t) - B) ** 2).sum(1).mean())),
                      rmsd=float(np.sqrt(((B - A) ** 2).sum(1).mean())))


def rmsd_to_reference(X: np.ndarray, reference: np.ndarray, fit: np.ndarray, measure: np.ndarray) -> np.ndarray:
    """RMSD over the atoms ``measure`` of every structure ``X[k]`` to ``reference`` after superposing the atoms
    ``fit`` (both are index arrays into the atom axis; proper rotations only)."""
    cx, cr = X[:, fit].mean(1, keepdims=True), reference[fit].mean(0)
    H = np.einsum("kni,nj->kij", X[:, fit] - cx, reference[fit] - cr)
    U, _s, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    U[:, :, -1] *= d[:, None]
    moved = np.einsum("kni,kij->knj", X[:, measure] - cx, U @ Vt) + cr
    return np.sqrt(((moved - reference[measure]) ** 2).sum(-1).mean(-1))


def mean_structure(X: np.ndarray, reference: np.ndarray, fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean positions and root-mean-square fluctuation of the atoms of ``X`` (``(n, atoms, 3)``) after every
    structure was superposed on ``reference`` over the atoms ``fit``."""
    Y = np.array([superpose(x, x[fit], reference[fit]) for x in X])
    mu = Y.mean(0)
    return mu, np.sqrt(np.mean(np.sum((Y - mu) ** 2, axis=2), axis=0))
