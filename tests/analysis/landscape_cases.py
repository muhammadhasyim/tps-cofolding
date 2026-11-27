"""Inputs and helpers shared by the landscape tests and the script that writes their reference values.

* :func:`synthetic_cells` makes the cells of a made-up target with three methods from a seed, with no file read:
  independent draws from a mixture of three Gaussians and two "biased" cells drawn from broader proposals and
  reweighted exactly, one of them with a deliberate error of its weights in a region the independent draws cover,
  and a fourth well that only the biased cells reach.
* :func:`same_document` compares two product documents, :func:`canonical_digest` hashes one, and
  :func:`surface_digest` reduces a surface to what the reference files store (masks and labels in full, a coarse
  subsample and the sums of the float arrays, and their hashes).
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

SYNTHETIC_TARGET = "synthetic"
SYNTHETIC_PLANE = ("u", "v")
#: every STRIDE-th bin of both axes is stored of the float arrays of a surface
STRIDE = 6

#: weight, centre and width of the wells of the model density (the last one is out of reach of independent draws)
WELLS = ((0.70, (2.0, 2.0), 0.45), (0.25, (5.0, 2.6), 0.55), (0.05, (3.4, 5.2), 0.50), (2e-9, (8.2, 6.0), 0.45))


def _normal(rng: np.random.Generator, n: int) -> np.ndarray:
    """Standard normals by Box-Muller from the uniform stream (independent of how the generator draws normals)."""
    u1, u2 = 1.0 - rng.random(n), rng.random(n)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def _log_density(xy: np.ndarray, weights, widths) -> np.ndarray:
    terms = []
    for (_a, mu, _s), a, s in zip(WELLS, weights, widths):
        r2 = (xy[:, 0] - mu[0]) ** 2 + (xy[:, 1] - mu[1]) ** 2
        terms.append(np.log(a) - r2 / (2.0 * s * s) - np.log(2.0 * np.pi * s * s))
    t = np.array(terms)
    m = t.max(0)
    return m + np.log(np.exp(t - m).sum(0))


def _draw(rng: np.random.Generator, n: int, weights, widths) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    k = np.searchsorted(np.cumsum(w / w.sum()), rng.random(n))
    k = np.minimum(k, len(WELLS) - 1)
    mu = np.array([WELLS[i][1] for i in range(len(WELLS))])[k]
    s = np.asarray(widths, dtype=float)[k]
    return mu + s[:, None] * np.column_stack([_normal(rng, n), _normal(rng, n)])


def synthetic_arrays(seed: int = 11, n_iid: int = 60000, n_biased: int = 36000, walkers: int = 60) -> dict[str, dict[str, Any]]:
    """Per method: positions (single precision, as cell files store them), log-weights and rounds."""
    rng = np.random.default_rng(seed)
    p_w = [w for w, _mu, _s in WELLS]
    p_s = [s for _w, _mu, s in WELLS]
    out: dict[str, dict[str, Any]] = {}
    xy = _draw(rng, n_iid, p_w, p_s).astype(np.float32)
    out["iid"] = {"xy": xy, "lw": np.zeros(n_iid), "round": np.arange(n_iid) // 148, "estimator": "uniform"}
    proposals = {"opes_metad": ([0.3, 0.3, 0.2, 0.2], [1.35 * s for s in p_s]),
                 "opes_explore": ([0.25, 0.25, 0.25, 0.25], [1.6 * s for s in p_s])}
    for method, (q_w, q_s) in proposals.items():
        xy = _draw(rng, n_biased, q_w, q_s).astype(np.float32)
        x64 = xy.astype(np.float64)
        lw = _log_density(x64, p_w, p_s) - _log_density(x64, q_w, q_s)
        if method == "opes_explore":  # a wrong bias on the slope of the second well, where independent draws are
            wrong = (np.abs(x64[:, 0] - 5.9) < 0.5) & (np.abs(x64[:, 1] - 3.3) < 0.5)
            lw = lw + 4.0 * wrong
        out[method] = {"xy": xy, "lw": lw, "round": np.arange(n_biased) // walkers, "estimator": "snis"}
    return out


def synthetic_cells(**kwargs):
    """The cells of the made-up target on their plane, in the order of their file names."""
    from tps_cofolding.analysis import plane_cell

    arrays = synthetic_arrays(**kwargs)
    return [plane_cell(m, a["xy"], a["lw"], a["round"], estimator=a["estimator"], cv_x=SYNTHETIC_PLANE[0],
                       cv_y=SYNTHETIC_PLANE[1]) for m, a in sorted(arrays.items(), key=lambda kv: f"{kv[0]}.npz")]


# ------------------------------------------------------------------------------------------- comparisons
def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def same_document(a: Any, b: Any, rtol: float = 0.0, path: str = "", out: list[str] | None = None) -> list[str]:
    """Where two documents differ (empty: nowhere).

    Dictionaries must have the same keys and lists the same length; strings, booleans and ``None`` must be equal;
    numbers are compared as numbers (1 equals 1.0, ``nan`` equals ``nan``), exactly, or within ``rtol`` relative
    when it is positive.
    """
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in the {'first' if k in a else 'second'}")
            else:
                same_document(a[k], b[k], rtol, f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: {len(a)} against {len(b)} entries")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                same_document(x, y, rtol, f"{path}[{i}]", out)
    elif _number(a) and _number(b):
        x, y = float(a), float(b)
        if not (x == y or (math.isnan(x) and math.isnan(y)) or (rtol > 0 and abs(x - y) <= rtol * max(abs(x), abs(y)))):
            out.append(f"{path}: {a!r} against {b!r}")
    elif type(a) is not type(b) or a != b:
        out.append(f"{path}: {a!r} against {b!r}")
    return out


def _floats(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _floats(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_floats(x) for x in v]
    if _number(v):
        return float(v)
    return v


def canonical_digest(document: Any) -> str:
    """SHA-256 of a document with sorted keys and every number written as a float."""
    return hashlib.sha256(json.dumps(_floats(document), sort_keys=True).encode()).hexdigest()


def array_digest(a: np.ndarray) -> str:
    """SHA-256 of an array's values (C order) with its shape and type."""
    a = np.ascontiguousarray(a)
    return hashlib.sha256(f"{a.dtype.str}{a.shape}".encode() + a.tobytes()).hexdigest()


def surface_digest(arrays: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """What a reference keeps of a surface file: ``(arrays, scalars)``.

    Arrays: the masks ``sup`` and ``iid_ok`` packed bit by bit, the labels as small integers, the bin edges, and of
    every float array a subsample (every ``STRIDE``-th bin of both axes). Scalars: per float array the number of
    finite bins and their sum, and the hash of every array.
    """
    keep: dict[str, np.ndarray] = {}
    info: dict[str, Any] = {"sha256": {}, "finite": {}, "sum": {}}
    for k in sorted(arrays):
        a = np.asarray(arrays[k])
        info["sha256"][k] = array_digest(a)
        if k in ("sup", "iid_ok"):
            keep[k] = np.packbits(a.astype(bool))
        elif k == "labels":
            keep[k] = a.astype(np.int16)
        elif k in ("xe", "ye"):
            keep[k] = a
        else:
            keep[k] = a[::STRIDE, ::STRIDE]
            info["finite"][k] = int(np.isfinite(a).sum())
            info["sum"][k] = float(np.nansum(np.where(np.isfinite(a), a, np.nan)))
    return keep, info
