"""Model-side thermometers for tempered samplers.

For an ensemble ``pi ~ p^beta`` and any vector field ``B`` that decays at
infinity,

.. math::

    \\mathbb E_\\pi[B \\cdot s] = -\\frac{1}{\\beta}\\,
    \\mathbb E_\\pi[\\nabla \\cdot B], \\qquad s = \\nabla \\log p ,

so ``T = 1 / beta`` is the ratio ``-E[B . s] / E[div B]``. It is measured
against the model's own score, which is what makes it the model's
temperature: a physical potential or a structural order parameter can only
say how an ensemble looks from outside.

Each thermometer is a choice of ``B``:

===============  ============================  ================================
thermometer      ``B``                          reads
===============  ============================  ================================
virial           ``x - xbar``                   mean temperature of all modes
shell ratio      (ratio of ``|h v0|^2 / q``)    noise-shell temperature
Stein ratio      ``D(x, sigma_p)``              modes softer than ``sigma_p``
mode variance    (no score; PCA of base law)    each mode against its softness
===============  ============================  ================================

The virial and shell statistics are recorded by the samplers at every step;
the functions here only reduce them. The Stein ratio needs denoiser calls and
is meant for offline use on a subsample.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

__all__ = [
    "ShiftAudit",
    "SteinRatio",
    "applied_shift_audit",
    "bonded_pairs",
    "cumulative_quadratic_by_sigma",
    "implied_rung_count",
    "lddt_to_reference",
    "medoid_index",
    "mode_variance_ratio",
    "pair_distance_variance_ratio",
    "realized_drift_virial",
    "rungs_for_shift",
    "shell_temperature_map",
    "stein_ratio",
    "virial_temperature",
    "noise_scale_read",
    "relative_temperature_profile",
]

DenoiseFn = Callable[[torch.Tensor, float], torch.Tensor]


def virial_temperature(
    step_virial: torch.Tensor,
    step_noise_dof: torch.Tensor,
) -> torch.Tensor:
    """Absolute temperature ``virial / (dof - 3)`` at each step.

    The three translational degrees of freedom are removed by the sampler's
    centring, so ``3 n_real - 3`` coordinates move.
    """
    moving = step_noise_dof.to(dtype=torch.float64) - 3.0
    return step_virial.to(dtype=torch.float64) / moving.clamp(min=1.0)


def noise_scale_read(
    step_eps_quadratic: torch.Tensor,
    step_noise_dof: torch.Tensor,
    *,
    shift: float | torch.Tensor = 0.0,
    quadratic: torch.Tensor | None = None,
) -> torch.Tensor:
    """The injected noise scale ``c`` read back from the recorded ``(E, D, Q)`` per step.

    On every noisy step the realised innovation is ``r = c z + s d`` with
    ``z ~ N(0, h I)``, so ``E = |r|^2/h`` has expectation ``c^2 D + s^2 Q`` and
    ``c_hat = sqrt((E - s^2 Q) / D)``. It costs nothing (Algorithm 18 records
    ``E`` and ``D`` on every noisy step), needs no model, and is the bookkeeping
    check of a noise-knob rung: the base rung must read 1 within ``sqrt(2/D)``.
    """
    e = step_eps_quadratic.to(dtype=torch.float64)
    d = step_noise_dof.to(dtype=torch.float64)
    s2 = (shift.to(dtype=torch.float64) if isinstance(shift, torch.Tensor) else torch.tensor(float(shift))) ** 2
    q = torch.zeros_like(e) if quadratic is None else quadratic.to(dtype=torch.float64)
    out = torch.sqrt(((e - s2 * q) / d.clamp(min=1.0)).clamp(min=0.0))
    return torch.where(d > 0.0, out, torch.full_like(out, float("nan")))


def relative_temperature_profile(rung: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """Per-step ratio of a rung's statistic to the base rungs' mean, ``(R, L)`` over ``(B, L)``.

    Every Algorithm 18 thermometer is a relative reading: the native sampler
    is not at any single temperature, so a rung is described by how much it
    heats each step (or mode) over the base sampler.
    """
    top = rung.to(dtype=torch.float64)
    bottom = torch.nanmean(base.to(dtype=torch.float64), dim=0)
    return top / bottom


def shell_temperature_map(
    shell_quadratic: torch.Tensor,
    *,
    base_mask: torch.Tensor,
) -> torch.Tensor:
    """Noise-shell temperature of each rung at each step, relative to the base.

    Parameters
    ----------
    shell_quadratic :
        ``(R, L)`` rung-mean ``G_k``.
    base_mask :
        ``(R,)`` boolean, true on untempered rungs.

    Returns
    -------
    Tensor
        ``(R, L)``; rows of the base rungs average to 1.
    """
    shell = shell_quadratic.to(dtype=torch.float64)
    mask = base_mask.to(dtype=torch.bool)
    if not bool(mask.any()):
        raise ValueError("shell_temperature_map needs at least one base rung")
    base = torch.nanmean(shell[mask], dim=0)
    return shell / base.clamp(min=1e-300)


def realized_drift_virial(
    trajectory: torch.Tensor,
    step_eps: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    shift: float | torch.Tensor,
    gate: Sequence[float],
    noise_scale: float | torch.Tensor = 1.0,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Virial rebuilt from a stored stochastic-Heun path.

    A path written before the statistics were recorded still determines its
    drift: ``x_{k+1} - centre(x_k) - c eps_k = h (v_eff + s g_k v0)``. Reading
    ``v_eff`` as ``v0`` is accurate to the order of the step, so this is a
    fallback, not a replacement for the recorded statistic. It needs the
    identity augmentation of stochastic Heun; churn paths rotate each frame.

    Returns
    -------
    Tensor
        ``(L, B)`` estimates of ``-(x - xbar) . s``.
    """
    traj = trajectory.to(dtype=torch.float64)
    eps = step_eps.to(dtype=torch.float64)
    sig = sigmas.to(dtype=torch.float64, device=traj.device)
    n_steps, batch = int(eps.shape[0]), int(traj.shape[1])
    if atom_mask is None:
        mask = torch.ones(traj.shape[1:3], dtype=torch.float64, device=traj.device)
    else:
        mask = atom_mask.to(dtype=torch.float64, device=traj.device)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0).expand(batch, -1)
    mask_3 = mask.unsqueeze(-1)
    count = mask.sum(dim=-1, keepdim=True).clamp(min=1.0).unsqueeze(-1)

    def _per_walker(value: float | torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(value, dtype=torch.float64, device=traj.device).reshape(-1)
        return t.expand(batch) if int(t.numel()) == 1 else t

    shift_b = _per_walker(shift)
    noise_b = _per_walker(noise_scale)
    gate_t = torch.as_tensor(list(gate), dtype=torch.float64, device=traj.device)
    if int(gate_t.numel()) != n_steps:
        raise ValueError(f"gate has {int(gate_t.numel())} entries; path has {n_steps} steps")

    out = torch.empty((n_steps, batch), dtype=torch.float64, device=traj.device)
    for k in range(n_steps):
        x = traj[k] * mask_3
        centred = (x - x.sum(dim=1, keepdim=True) / count) * mask_3
        h = sig[k + 1] - sig[k]
        drift = (traj[k + 1] * mask_3 - centred - noise_b.view(-1, 1, 1) * eps[k] * mask_3)
        velocity = drift / (h * (1.0 + shift_b * gate_t[k])).view(-1, 1, 1)
        out[k] = (centred * velocity).sum(dim=(-2, -1)) / (2.0 * sig[k])
    return out


@dataclass(frozen=True)
class ShiftAudit:
    """Drift shift a set of paths was actually drawn with.

    ``shift`` is ``sum L / sum Q``; under a rung with shift ``s`` it is
    normal around ``s`` with standard error ``1 / sqrt(sum Q)``.
    """

    shift: float
    stderr: float
    n_paths: int


def applied_shift_audit(
    path_linear: torch.Tensor,
    path_quadratic: torch.Tensor,
) -> ShiftAudit:
    """Recover the applied shift from path-summed ``(L, Q)`` at fixed variance."""
    linear = path_linear.to(dtype=torch.float64).reshape(-1)
    quadratic = path_quadratic.to(dtype=torch.float64).reshape(-1)
    total = float(quadratic.sum())
    if total <= 0.0:
        raise ValueError("applied_shift_audit needs paths with a non-zero quadratic")
    return ShiftAudit(
        shift=float(linear.sum()) / total,
        stderr=1.0 / math.sqrt(total),
        n_paths=int(linear.numel()),
    )


def cumulative_quadratic_by_sigma(
    step_quadratic: Sequence[float] | torch.Tensor,
    sigmas: Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """Fraction of the ladder cost spent down to each step's noise level."""
    values = torch.as_tensor(step_quadratic, dtype=torch.float64).reshape(-1)
    n_sigmas = int(torch.as_tensor(sigmas).numel())
    if int(values.numel()) != n_sigmas - 1:
        raise ValueError(
            f"{int(values.numel())} step values for {n_sigmas} sigmas; "
            "expected one per transition",
        )
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("cumulative_quadratic_by_sigma needs a positive total")
    return torch.cumsum(values, dim=0) / total


def implied_rung_count(
    quadratic: float,
    *,
    beta_hot: float,
    target_kl: float = 1.0,
    shift_per_unit: float = 0.5,
) -> int:
    """Rungs needed from 1 down to ``beta_hot`` at ``target_kl`` nats per rung.

    Adjacent rungs a knob-distance ``delta`` apart differ in shift by
    ``shift_per_unit * delta`` and in KL by ``0.5 (shift_per_unit delta)^2 Q``.
    A thermal drift rung has ``shift_per_unit = 1/2``; a legacy score rung 1.
    """
    if shift_per_unit <= 0.0:
        raise ValueError(f"shift_per_unit must be positive; got {shift_per_unit}")
    return rungs_for_shift(
        quadratic,
        shift=float(shift_per_unit) * (1.0 - float(beta_hot)),
        target_kl=target_kl,
    )


def rungs_for_shift(quadratic: float, *, shift: float, target_kl: float = 1.0) -> int:
    """Rungs needed to reach drift shift ``shift`` at ``target_kl`` nats per rung.

    Neighbours whose shifts differ by ``ds`` differ in KL by ``0.5 ds^2 Q``,
    whatever the direction the shift multiplies; ``quadratic`` is the path
    quadratic ``Q`` of that direction.
    """
    if quadratic <= 0.0:
        raise ValueError(f"quadratic must be positive; got {quadratic}")
    if target_kl <= 0.0:
        raise ValueError(f"target_kl must be positive; got {target_kl}")
    span = abs(float(shift))
    if span <= 0.0:
        return 1
    spacing = math.sqrt(2.0 * float(target_kl) / float(quadratic))
    return 1 + math.ceil(span / spacing - 1e-12)


@dataclass(frozen=True)
class SteinRatio:
    """Stein-ratio thermometer at one probe noise level.

    Attributes
    ----------
    ratio :
        ``-<D . s> / <div D>``. With ``w = a / (a + sigma_p^2)`` per mode it
        reads ``1 + sum w^2 (T - 1) / sum w``: the temperature of the modes
        softer than the probe.
    numerator, divergence :
        The two ensemble means; ``divergence`` counts the resolved modes.
    purity :
        ``tr J^2 / tr J``, 1 when every counted mode is fully resolved.
    """

    ratio: float
    numerator: float
    divergence: float
    purity: float
    n_samples: int


def _centre(x: torch.Tensor, mask_3: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    return (x - (x * mask_3).sum(dim=1, keepdim=True) / count) * mask_3


def stein_ratio(
    denoise: DenoiseFn,
    terminals: torch.Tensor,
    sigma_probe: float,
    *,
    n_probes: int = 2,
    fd_rel: float = 0.05,
    atom_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> SteinRatio:
    """Stein-ratio thermometer on probe-noised terminal structures.

    Each terminal is noised to ``sigma_probe`` and centred the way the sampler
    centres a state, the denoiser is called there, and the divergence of the
    denoiser is estimated with centred Rademacher probes and a central
    difference of step ``fd_rel * sigma_probe``. That is ``1 + 2 n_probes``
    denoiser calls per batch.

    Parameters
    ----------
    denoise :
        ``(x, sigma) -> D``, the sampler's denoiser.
    terminals :
        ``(n, N, 3)`` terminal structures of one rung.
    sigma_probe :
        Probe noise level, in coordinate units.
    """
    sigma = float(sigma_probe)
    if sigma <= 0.0:
        raise ValueError(f"sigma_probe must be positive; got {sigma_probe}")
    if int(n_probes) < 1:
        raise ValueError(f"n_probes must be >= 1; got {n_probes}")
    x = terminals
    batch = int(x.shape[0])
    if atom_mask is None:
        mask = torch.ones(x.shape[:2], dtype=x.dtype, device=x.device)
    else:
        mask = atom_mask.to(dtype=x.dtype, device=x.device)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0).expand(batch, -1)
    mask_3 = mask.unsqueeze(-1)
    count = mask.sum(dim=-1, keepdim=True).clamp(min=1.0).unsqueeze(-1)

    def _randn() -> torch.Tensor:
        return torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device)

    noised = _centre(x + sigma * _randn(), mask_3, count)
    denoised = _centre(denoise(noised, sigma), mask_3, count)
    score = (denoised - noised) / (sigma * sigma)
    numerator = -(denoised * score).sum(dim=(-2, -1)).to(dtype=torch.float64)

    step = float(fd_rel) * sigma
    trace = torch.zeros(batch, dtype=torch.float64, device=x.device)
    trace_sq = torch.zeros(batch, dtype=torch.float64, device=x.device)
    for _ in range(int(n_probes)):
        signs = (_randn() >= 0).to(dtype=x.dtype) * 2.0 - 1.0
        probe = _centre(signs, mask_3, count)
        plus = _centre(denoise(noised + step * probe, sigma), mask_3, count)
        minus = _centre(denoise(noised - step * probe, sigma), mask_3, count)
        jv = (plus - minus).to(dtype=torch.float64) / (2.0 * step)
        trace += (probe.to(dtype=torch.float64) * jv).sum(dim=(-2, -1))
        trace_sq += (jv * jv).sum(dim=(-2, -1))
    trace /= float(n_probes)
    trace_sq /= float(n_probes)

    divergence = float(trace.mean())
    mean_numerator = float(numerator.mean())
    return SteinRatio(
        ratio=mean_numerator / divergence if divergence != 0.0 else float("nan"),
        numerator=mean_numerator,
        divergence=divergence,
        purity=float(trace_sq.mean()) / divergence if divergence != 0.0 else float("nan"),
        n_samples=batch,
    )


def _kabsch_align(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Rotate each centred frame of ``x`` onto the centred ``reference``."""
    cov = torch.einsum("bni,nj->bij", x, reference)
    u, _s, vh = torch.linalg.svd(cov)
    det = torch.linalg.det(u @ vh)
    fix = torch.ones_like(_s)
    fix[:, -1] = torch.sign(det)
    rotation = u @ torch.diag_embed(fix) @ vh
    return torch.einsum("bni,bij->bnj", x, rotation)


def mode_variance_ratio(
    base: torch.Tensor,
    hot: torch.Tensor,
    *,
    n_modes: int,
    align: bool = True,
    align_rounds: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Variance of a hot ensemble along the base ensemble's modes.

    The base ensemble's principal modes are the model's own soft directions,
    and their variances ``a_i`` are the softness each mode is resolved at. A
    hot rung with a noise floor ``sigma_lo`` should read ``1 / beta`` for
    ``a_i >> sigma_lo^2`` and 1 for ``a_i << sigma_lo^2``.

    Parameters
    ----------
    base, hot :
        ``(n, N, 3)`` terminal structures of the base rung and of one hot rung,
        ideally from one conformational basin.
    n_modes :
        Number of leading modes to report.
    align :
        Superpose every frame on the base mean structure first.

    Returns
    -------
    softness, ratio :
        ``(n_modes,)`` base variances, in squared coordinate units, and the
        hot-over-base variance ratio along each mode.

    Notes
    -----
    The modes are found on one half of the base ensemble and their variances
    measured on the other. Measuring both on the same structures would pick
    the directions along which that sample happens to be widest and overstate
    the softness, which biases the ratio low; the bias is of order
    ``sqrt(dim / n)`` wherever the spectrum is nearly degenerate.
    """
    base64 = base.to(dtype=torch.float64)
    hot64 = hot.to(dtype=torch.float64)
    base64 = base64 - base64.mean(dim=1, keepdim=True)
    hot64 = hot64 - hot64.mean(dim=1, keepdim=True)
    if align:
        reference = base64[0]
        for _ in range(int(align_rounds)):
            base64 = _kabsch_align(base64, reference)
            reference = base64.mean(dim=0)
            reference = reference - reference.mean(dim=0, keepdim=True)
        hot64 = _kabsch_align(hot64, reference)
    n_base = int(base64.shape[0])
    if n_base < 4:
        raise ValueError("mode_variance_ratio needs at least four base structures")
    flat = base64.reshape(n_base, -1)
    fit, held_out = flat[0::2], flat[1::2]
    fit = fit - fit.mean(dim=0, keepdim=True)
    k = min(int(n_modes), int(fit.shape[0]) - 1, int(fit.shape[1]))
    _u, _s, vh = torch.linalg.svd(fit, full_matrices=False)
    modes = vh[:k]

    def _variance_along_modes(structures: torch.Tensor) -> torch.Tensor:
        dev = structures - structures.mean(dim=0, keepdim=True)
        return (dev @ modes.T).var(dim=0, unbiased=True)

    softness = _variance_along_modes(held_out)
    hot_variance = _variance_along_modes(hot64.reshape(int(hot64.shape[0]), -1))
    return softness, hot_variance / softness.clamp(min=1e-300)


def _pair_distances(structures: torch.Tensor) -> torch.Tensor:
    x = structures.to(dtype=torch.float64)
    return torch.cdist(x, x)


def lddt_to_reference(
    structures: torch.Tensor,
    reference: torch.Tensor,
    *,
    inclusion_radius: float = 15.0,
    thresholds: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    chunk: int = 64,
) -> torch.Tensor:
    """Superposition-free lDDT of each structure against ``reference``.

    Parameters
    ----------
    structures :
        ``(n, N, 3)`` coordinates.
    reference :
        ``(N, 3)`` coordinates of the same atoms.
    inclusion_radius :
        Reference pairs closer than this are scored, in coordinate units.
    thresholds :
        Distance-difference tolerances averaged over, in coordinate units.

    Returns
    -------
    torch.Tensor
        ``(n,)`` scores in ``[0, 1]``; NaN when no pair is inside the radius.
    """
    ref = reference.to(dtype=torch.float64)
    d_ref = torch.cdist(ref[None], ref[None])[0]
    n_atoms = int(ref.shape[0])
    pairs = (d_ref < float(inclusion_radius)) & ~torch.eye(n_atoms, dtype=torch.bool)
    n_pairs = int(pairs.sum())
    out = torch.full((int(structures.shape[0]),), float("nan"), dtype=torch.float64)
    if n_pairs == 0:
        return out
    for start in range(0, int(structures.shape[0]), int(chunk)):
        block = _pair_distances(structures[start : start + int(chunk)])
        diff = (block - d_ref).abs()[:, pairs]
        kept = torch.stack([(diff < float(t)).double().mean(dim=1) for t in thresholds])
        out[start : start + int(chunk)] = kept.mean(dim=0)
    return out


def medoid_index(structures: torch.Tensor, *, chunk: int = 16) -> int:
    """Index of the structure with the smallest mean distance-matrix RMSD to the rest."""
    n = int(structures.shape[0])
    if n < 1:
        raise ValueError("medoid_index needs at least one structure")
    distances = torch.cat(
        [
            _pair_distances(structures[start : start + int(chunk)]).flatten(1)
            for start in range(0, n, int(chunk))
        ],
    )
    squared = (distances * distances).sum(dim=1)
    gram = distances @ distances.T
    drmsd_sq = (squared[:, None] + squared[None, :] - 2.0 * gram).clamp(min=0.0)
    return int(torch.argmin(drmsd_sq.sqrt().mean(dim=1)))


#: A listed pair whose base variance exceeds the median pair's by this factor is
#: a contact, not a bond, and is left out of the pair-distance reading.
SPURIOUS_PAIR = 10.0


def bonded_pairs(
    reference: torch.Tensor,
    *,
    bond_cutoff: float = 1.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bonded and 1-3 atom pairs of ``reference``, from distances alone.

    Heavy atoms closer than ``bond_cutoff`` are taken as bonded; that catches
    every covalent bond between C, N, O, P and C-S, and no non-bonded contact.
    A 1-3 pair shares a bonded neighbour and is not itself bonded.

    Returns
    -------
    bonds, angles :
        ``(P, 2)`` and ``(Q, 2)`` index pairs, ``i < j``, sorted.
    """
    from scipy.spatial import cKDTree

    ref = reference.detach().to(dtype=torch.float64, device="cpu").numpy()
    found = cKDTree(ref).query_pairs(float(bond_cutoff), output_type="ndarray")
    bond_set = {(int(i), int(j)) for i, j in found.tolist()}
    neighbours: dict[int, list[int]] = {}
    for i, j in bond_set:
        neighbours.setdefault(i, []).append(j)
        neighbours.setdefault(j, []).append(i)
    angle_set: set[tuple[int, int]] = set()
    for bonded_to in neighbours.values():
        ordered = sorted(bonded_to)
        for k, a in enumerate(ordered):
            for b in ordered[k + 1 :]:
                if (a, b) not in bond_set:
                    angle_set.add((a, b))

    def _as_pairs(pairs: set[tuple[int, int]]) -> torch.Tensor:
        return torch.tensor(sorted(pairs), dtype=torch.int64).reshape(-1, 2)

    return _as_pairs(bond_set), _as_pairs(angle_set)


def pair_distance_variance_ratio(
    base: torch.Tensor,
    hot: torch.Tensor,
    pairs: torch.Tensor,
) -> float:
    """Hot-over-base variance of the listed pair distances: the median over pairs.

    For bonds and 1-3 pairs this is the temperature of the stiffest modes a
    structure has, read without a force field. A pair that sits within the
    bond cutoff in the reference but is no bond (a contact of two flexible
    atoms) has a distance variance thousands of times a bond's and would set
    a summed ratio by itself; pairs whose base variance is more than
    ``SPURIOUS_PAIR`` times the median are left out, and the ratio is the
    median of the per-pair ratios.
    """
    if int(pairs.shape[0]) == 0:
        return float("nan")

    def _variance(structures: torch.Tensor) -> torch.Tensor:
        x = structures.to(dtype=torch.float64)
        length = (x[:, pairs[:, 0]] - x[:, pairs[:, 1]]).norm(dim=-1)
        return length.var(dim=0, unbiased=True)

    var_base = _variance(base)
    var_hot = _variance(hot)
    keep = var_base <= SPURIOUS_PAIR * var_base.median()
    keep &= var_base > 0.0
    if int(keep.sum()) == 0:
        return float("nan")
    return float((var_hot[keep] / var_base[keep]).median())
