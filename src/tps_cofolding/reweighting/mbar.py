"""Multi-state Bennett acceptance ratio (MBAR) solver over reduced potentials.

Paper: Eqs. (20)-(21) [eq:main-mbar]; SI Alg. S7 [alg:fes-state-reweight].

MBAR combines samples drawn from ``K`` coupled thermodynamic states into minimum-variance
estimates of each state's dimensionless free energy ``f_k`` and base-state reweighting
weights ``W_n``. Given ``K`` states
with ``N_k`` samples each and the reduced potential ``u_kn`` of sample ``n``
evaluated in state ``k``, the estimator equations are

.. math::

    \\hat f_k = -\\log \\sum_n
        \\frac{e^{-u_{kn}}}{\\sum_j N_j e^{\\hat f_j - u_{jn}}} .

Rather than iterate those to convergence, this module minimises the equivalent
convex potential of Tan (2004) and Shirts & Chodera (2008),

.. math::

    \\Phi(f) = \\sum_n \\log \\sum_k N_k e^{f_k - u_{kn}}
              - \\sum_k N_k f_k ,
    \\qquad
    \\frac{\\partial \\Phi}{\\partial f_k}
        = N_k \\Big( \\sum_n W_{nk} - 1 \\Big),
    \\qquad
    W_{nk} = \\frac{e^{f_k - u_{kn}}}{\\sum_j N_j e^{f_j - u_{jn}}} .

``Phi`` is a sum of log-sum-exp terms less a linear term, so it is convex and
its stationary point is exactly the estimator solution. Self-consistent
iteration converges linearly and can crawl when states overlap poorly;
quasi-Newton descent on ``Phi`` does not, so a few sweeps of the former warm
start the latter.

Two structural facts shape the interface.

**Gauge.** ``Phi`` is invariant under ``f -> f + a``, so the constants ``f_k`` are
determined only up to an additive constant. Everything here is gauge-fixed to
``f_0 = 0``.

**Per-sample offsets.** Shifting every state's potential for one sample by a
common amount, ``u_kn -> u_kn + c_n``, changes ``Phi`` by ``sum_n c_n`` and
leaves the minimiser untouched. Any term shared by all states -- the reference
path density, in the trajectory application -- therefore never has to be
computed.

**Unsampled states.** When ``N_k = 0`` the state contributes nothing to
``Phi``, whose gradient in that direction vanishes identically, so the
optimiser cannot place it. Such states are instead evaluated directly from the
estimator equation once the sampled block has converged, which reduces exactly
to Zwanzig exponential averaging when only one state was sampled.

**Uncertainties.** The asymptotic covariance of the constants ``f_k`` is the
Shirts--Chodera estimator (2008, Appendix D, Eqs. D4--D5), the form pymbar
calls ``svd-ew``: with ``W`` the ``(N, K)`` weight matrix above (each column
summing to one), ``N = diag(N_k)`` and ``W^T W = V S^2 V^T``,

.. math::

    \\Theta = V S \\, (I - S V^T N V S)^{+} \\, S V^T ,
    \\qquad
    \\delta^2(f_i - f_j) = \\Theta_{ii} + \\Theta_{jj} - 2 \\Theta_{ij} .

Only the Gram matrix ``W^T W`` enters, so states with ``N_k = 0`` can be added
as extra columns at no cost in ``N``: an expectation ``<A>`` is the ratio of
two such states (weights ``w_n`` and ``w_n A_n / <A>``), and a binned free
energy ``-log p_b`` is one more (weights ``w_n 1_b(x_n) / p_b``) whose Gram
entries are bin sums. The estimate assumes uncorrelated samples; correlated
Monte Carlo samples need their statistical inefficiency ``g`` folded in
(``statistical_inefficiency``), or subsampling, as pymbar's documentation
stresses.

References
----------
Shirts & Chodera, *J. Chem. Phys.* **129**, 124105 (2008) -- MBAR, its
asymptotic covariance (Appendix D) and the overlap matrix. Kong et al.,
*J. R. Statist. Soc. B* **65**, 585 (2003) -- the same covariance from the
likelihood view. Tan, *J. Comput. Graph. Statist.* **13**, 798 (2004) -- the
convex potential. Bennett, *J. Comput. Phys.* **22**, 245 (1976) -- the
two-state case. Zwanzig, *J. Chem. Phys.* **22**, 1420 (1954) -- the
single-state limit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp

__all__ = [
    "MBAR_BACKENDS",
    "MBARBinnedFreeEnergies",
    "MBARSolution",
    "mbar_binned_free_energies_from_weights",
    "mbar_free_energy_covariance",
    "mbar_free_energy_uncertainties",
    "mbar_log_weights",
    "mbar_overlap_matrix",
    "mbar_weight_matrix",
    "resolve_mbar_device",
    "solve_mbar_free_energies",
]

MBAR_BACKENDS = ("auto", "numpy", "torch")

#: Self-consistent sweeps used to warm start the optimiser. Enough to leave the
#: badly scaled region, few enough that their linear convergence never
#: dominates the cost.
_WARM_START_SWEEPS = 20


@dataclass(frozen=True)
class MBARSolution:
    """Converged constants ``f_k`` and the evidence that they converged.

    Attributes
    ----------
    free_energies :
        ``f_k`` in units of ``kT``, gauge-fixed to ``f_0 = 0``. Shape ``(K,)``.
    n_iterations :
        Warm-start sweeps plus quasi-Newton iterations.
    gradient_norm :
        ``max_k |partial Phi / partial f_k| / N``, i.e. the largest violation
        of ``sum_n W_nk = 1`` weighted by each state's sample share. Zero at the
        exact solution.
    converged :
        Whether ``gradient_norm`` met the requested tolerance.
    """

    free_energies: np.ndarray
    n_iterations: int
    gradient_norm: float
    converged: bool


def resolve_mbar_device(device: str | torch.device | None = "auto") -> torch.device:
    """Map ``auto`` / ``cpu`` / ``cuda`` to a Torch device."""
    if device is None or str(device).strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _resolve_mbar_backend(backend: str) -> str:
    """Return ``numpy`` or ``torch``; ``auto`` follows CUDA availability."""
    name = str(backend).strip().lower()
    if name not in MBAR_BACKENDS:
        raise ValueError(
            f"unknown MBAR backend {backend!r}; expected one of {MBAR_BACKENDS}",
        )
    if name == "auto":
        return "torch" if torch.cuda.is_available() else "numpy"
    return name


def _validate(u_kn: np.ndarray, n_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(u_kn, dtype=np.float64)
    counts = np.asarray(n_k, dtype=np.float64).reshape(-1)
    if u.ndim != 2:
        raise ValueError(f"u_kn must be 2-D (K, N); got shape {u.shape}")
    if counts.shape[0] != u.shape[0]:
        raise ValueError(
            f"n_k has {counts.shape[0]} entries but u_kn has {u.shape[0]} states",
        )
    if np.any(counts < 0.0):
        raise ValueError(f"n_k must be non-negative; got {counts.tolist()}")
    total = float(counts.sum())
    if total <= 0.0:
        raise ValueError("MBAR needs at least one sample across all states")
    if abs(total - u.shape[1]) > 1e-9:
        raise ValueError(
            f"n_k must sum to the number of samples: sum(n_k)={total} "
            f"but u_kn has {u.shape[1]} columns",
        )
    if not np.all(np.isfinite(u)):
        raise ValueError("u_kn must be finite; got NaN or infinity")
    return u, counts


def _log_mixture(u_kn: np.ndarray, log_n_k: np.ndarray, f_k: np.ndarray) -> np.ndarray:
    """``log sum_j N_j exp(f_j - u_jn)`` for every sample. Shape ``(N,)``."""
    return logsumexp(log_n_k[:, None] + f_k[:, None] - u_kn, axis=0)


def _estimator_sweep(
    u_kn: np.ndarray, log_n_k: np.ndarray, f_k: np.ndarray,
) -> np.ndarray:
    """One pass of the self-consistent equations, gauge-fixed to ``f_0 = 0``."""
    log_denominator = _log_mixture(u_kn, log_n_k, f_k)
    updated = -logsumexp(-u_kn - log_denominator[None, :], axis=1)
    return updated - updated[0]


def _log_mixture_torch(
    u_kn: torch.Tensor,
    log_n_k: torch.Tensor,
    f_k: torch.Tensor,
) -> torch.Tensor:
    """``log sum_j N_j exp(f_j - u_jn)`` on ``u_kn``'s device. Shape ``(N,)``."""
    return torch.logsumexp(log_n_k[:, None] + f_k[:, None] - u_kn, dim=0)


def _estimator_sweep_torch(
    u_kn: torch.Tensor,
    log_n_k: torch.Tensor,
    f_k: torch.Tensor,
) -> torch.Tensor:
    """Torch self-consistent sweep, gauge-fixed to ``f_0 = 0``."""
    log_denominator = _log_mixture_torch(u_kn, log_n_k, f_k)
    updated = -torch.logsumexp(-u_kn - log_denominator[None, :], dim=1)
    return updated - updated[0]


def _sampled_log_n_k(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log sample counts with ``-inf`` on unsampled states, plus the mask."""
    sampled = counts > 0.0
    with np.errstate(divide="ignore"):
        log_n_k = np.where(sampled, np.log(np.maximum(counts, 1.0)), -np.inf)
    return sampled, log_n_k


def _free_parameter_indices(sampled: np.ndarray) -> np.ndarray:
    """Sampled states other than the gauge ``f_0``."""
    free = np.flatnonzero(sampled)
    if free.size and free[0] == 0:
        free = free[1:]
    return free


def _solve_mbar_numpy(
    u: np.ndarray,
    counts: np.ndarray,
    *,
    tol: float,
    max_iter: int,
) -> MBARSolution:
    """NumPy / SciPy golden solver (Tan / Shirts–Chodera Φ)."""
    n_states = u.shape[0]
    total = float(counts.sum())
    sampled, log_n_k = _sampled_log_n_k(counts)
    f_k = np.zeros(n_states)
    for _ in range(_WARM_START_SWEEPS):
        f_k = np.where(sampled, _estimator_sweep(u, log_n_k, f_k), f_k)
    free = _free_parameter_indices(sampled)

    def _embed(theta: np.ndarray) -> np.ndarray:
        full = np.array(f_k, dtype=np.float64)
        full[free] = theta
        return full - full[0]

    def _objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        full = _embed(theta)
        log_denominator = _log_mixture(u, log_n_k, full)
        value = float(np.sum(log_denominator) - np.dot(counts, full))
        weights = np.exp(full[:, None] - u - log_denominator[None, :])
        gradient = counts * (weights.sum(axis=1) - 1.0)
        return value, gradient[free]

    n_iterations = _WARM_START_SWEEPS
    if free.size:
        result = minimize(
            _objective,
            f_k[free],
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": int(max_iter), "ftol": 1e-18, "gtol": 1e-14},
        )
        f_k = _embed(result.x)
        n_iterations += int(result.nit)
    f_k = _estimator_sweep(u, log_n_k, f_k)
    log_denominator = _log_mixture(u, log_n_k, f_k)
    weights = np.exp(f_k[:, None] - u - log_denominator[None, :])
    gradient_norm = float(np.max(np.abs(counts * (weights.sum(axis=1) - 1.0))) / total)
    return MBARSolution(
        free_energies=f_k,
        n_iterations=n_iterations,
        gradient_norm=gradient_norm,
        converged=bool(gradient_norm <= tol),
    )


def _solve_mbar_torch(
    u: np.ndarray,
    counts: np.ndarray,
    *,
    tol: float,
    max_iter: int,
    device: torch.device,
) -> MBARSolution:
    """Same Φ as NumPy; ``(K, N)`` logsumexp lives on ``device``."""
    n_states = u.shape[0]
    total = float(counts.sum())
    sampled, log_n_k = _sampled_log_n_k(counts)
    u_t = torch.as_tensor(u, dtype=torch.float64, device=device)
    counts_t = torch.as_tensor(counts, dtype=torch.float64, device=device)
    log_n_t = torch.as_tensor(log_n_k, dtype=torch.float64, device=device)
    sampled_t = torch.as_tensor(sampled, dtype=torch.bool, device=device)
    f_t = torch.zeros(n_states, dtype=torch.float64, device=device)
    for _ in range(_WARM_START_SWEEPS):
        swept = _estimator_sweep_torch(u_t, log_n_t, f_t)
        f_t = torch.where(sampled_t, swept, f_t)
    free = _free_parameter_indices(sampled)
    f_k = f_t.detach().cpu().numpy()

    def _embed(theta: np.ndarray) -> np.ndarray:
        full = np.array(f_k, dtype=np.float64)
        full[free] = theta
        return full - full[0]

    def _objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        full = _embed(theta)
        full_t = torch.as_tensor(full, dtype=torch.float64, device=device)
        log_denominator = _log_mixture_torch(u_t, log_n_t, full_t)
        value = float((log_denominator.sum() - torch.dot(counts_t, full_t)).item())
        weights = torch.exp(full_t[:, None] - u_t - log_denominator[None, :])
        gradient = counts_t * (weights.sum(dim=1) - 1.0)
        return value, gradient[free].detach().cpu().numpy()

    n_iterations = _WARM_START_SWEEPS
    if free.size:
        result = minimize(
            _objective,
            f_k[free],
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": int(max_iter), "ftol": 1e-18, "gtol": 1e-14},
        )
        f_k = _embed(result.x)
        n_iterations += int(result.nit)
    f_t = torch.as_tensor(f_k, dtype=torch.float64, device=device)
    f_t = _estimator_sweep_torch(u_t, log_n_t, f_t)
    f_k = f_t.detach().cpu().numpy()
    log_denominator = _log_mixture_torch(u_t, log_n_t, f_t)
    weights = torch.exp(f_t[:, None] - u_t - log_denominator[None, :])
    residual = counts_t * (weights.sum(dim=1) - 1.0)
    gradient_norm = float(residual.abs().max().item() / total)
    return MBARSolution(
        free_energies=f_k,
        n_iterations=n_iterations,
        gradient_norm=gradient_norm,
        converged=bool(gradient_norm <= tol),
    )


def solve_mbar_free_energies(
    u_kn: np.ndarray,
    n_k: np.ndarray,
    *,
    tol: float = 1e-11,
    max_iter: int = 1000,
    backend: str = "auto",
    device: str | torch.device | None = "auto",
) -> MBARSolution:
    """Solve the coupled MBAR equations for dimensionless state free energies ``f_k`` (``[K]``).

    Paper: Eq. (20) [eq:main-mbar]; SI Alg. S7 [alg:fes-state-reweight].

    Parameters
    ----------
    u_kn :
        Reduced potentials, shape ``(K, N)``: ``u_kn[k, n]`` is the energy of
        sample ``n`` in state ``k``, in units of ``kT`` (dimensionless). Only
        differences between states matter; a per-sample constant cancels.
    n_k :
        Number of samples drawn from each state, shape ``(K,)``. Must sum to
        ``N``. Samples are assumed laid out in state-block order, though the
        solver itself never uses that ordering. States with ``N_k = 0`` are
        permitted and are evaluated by exponential averaging.
    tol :
        Convergence threshold on ``gradient_norm``; see :class:`MBARSolution`.
    max_iter :
        Cap on quasi-Newton iterations.
    backend :
        ``auto`` (Torch when CUDA is available, else NumPy), ``numpy``, or
        ``torch``. NumPy is the golden solver.
    device :
        Torch device when ``backend`` is ``auto`` or ``torch``.

    Returns
    -------
    MBARSolution
        Log normalising constants in ``kT``, gauge-fixed to ``f_0 = 0``.

    Raises
    ------
    ValueError
        If the shapes disagree, ``n_k`` does not sum to ``N``, or ``u_kn``
        holds a non-finite entry.
    """
    u, counts = _validate(u_kn, n_k)
    if u.shape[0] == 1:
        return MBARSolution(np.zeros(1), n_iterations=0, gradient_norm=0.0, converged=True)
    name = _resolve_mbar_backend(backend)
    if name == "torch":
        return _solve_mbar_torch(
            u, counts, tol=tol, max_iter=max_iter, device=resolve_mbar_device(device),
        )
    return _solve_mbar_numpy(u, counts, tol=tol, max_iter=max_iter)


def mbar_log_weights(
    u_kn: np.ndarray,
    n_k: np.ndarray,
    f_k: np.ndarray,
    u_target_n: np.ndarray | None = None,
    *,
    normalize: bool = True,
    backend: str = "auto",
    device: str | torch.device | None = "auto",
) -> np.ndarray:
    """Compute per-sample MBAR log weights ``log W_n`` (``[N]``) for a target state.

    Paper: Eqs. (20)-(21) [eq:main-mbar]; SI Alg. S7 [alg:fes-state-reweight].

    .. math::

        \\log w_n = -u^{\\rm target}_n
                    - \\log \\sum_j N_j e^{f_j - u_{jn}} .

    Parameters
    ----------
    u_kn, n_k :
        As passed to :func:`solve_mbar_free_energies`.
    f_k :
        Converged constants ``f_k`` from that solve.
    u_target_n :
        Reduced potential of each sample under the target, shape ``(N,)``.
        Defaults to zero, the base state of a reweighting problem whose
        potentials were already shifted so the reference costs nothing.
    normalize :
        When True (default) the weights sum to one, which is what a histogram
        or expectation wants. When False they carry the target's partition
        function, so ``logsumexp`` of the result is ``-f_target``.
    backend, device :
        Same dispatch as :func:`solve_mbar_free_energies`.

    Returns
    -------
    numpy.ndarray
        ``log w_n``, shape ``(N,)``.
    """
    u, counts = _validate(u_kn, n_k)
    free_energies = np.asarray(f_k, dtype=np.float64).reshape(-1)
    if free_energies.shape[0] != u.shape[0]:
        raise ValueError(
            f"f_k has {free_energies.shape[0]} entries but u_kn has {u.shape[0]} states",
        )
    target = (
        np.zeros(u.shape[1])
        if u_target_n is None
        else np.asarray(u_target_n, dtype=np.float64).reshape(-1)
    )
    if target.shape[0] != u.shape[1]:
        raise ValueError(
            f"u_target_n has {target.shape[0]} entries but u_kn has {u.shape[1]} samples",
        )
    with np.errstate(divide="ignore"):
        log_n_k = np.where(counts > 0.0, np.log(np.maximum(counts, 1.0)), -np.inf)
    if _resolve_mbar_backend(backend) == "torch":
        torch_device = resolve_mbar_device(device)
        u_t = torch.as_tensor(u, dtype=torch.float64, device=torch_device)
        log_n_t = torch.as_tensor(log_n_k, dtype=torch.float64, device=torch_device)
        f_t = torch.as_tensor(free_energies, dtype=torch.float64, device=torch_device)
        target_t = torch.as_tensor(target, dtype=torch.float64, device=torch_device)
        log_w_t = -target_t - _log_mixture_torch(u_t, log_n_t, f_t)
        if normalize:
            log_w_t = log_w_t - torch.logsumexp(log_w_t, dim=0)
        return log_w_t.detach().cpu().numpy()
    log_w = -target - _log_mixture(u, log_n_k, free_energies)
    return log_w - logsumexp(log_w) if normalize else log_w


def mbar_overlap_matrix(
    u_kn: np.ndarray,
    n_k: np.ndarray,
    f_k: np.ndarray,
) -> np.ndarray:
    """State overlap ``O_ij = N_j sum_n W_ni W_nj``, rows summing to one.

    Entry ``O_ij`` is the share of state ``i``'s effective sample that the
    mixture assigns to state ``j``, so a near-diagonal matrix means the ladder
    has gaps and the constants ``f_k`` between the disconnected blocks rest on
    little data. Shirts & Chodera (2008) discuss the diagnostic; the practical
    reading is that adjacent replicas want ``O_{i,i+1}`` well above zero.

    Returns
    -------
    numpy.ndarray
        Shape ``(K, K)``.
    """
    u, counts = _validate(u_kn, n_k)
    free_energies = np.asarray(f_k, dtype=np.float64).reshape(-1)
    if free_energies.shape[0] != u.shape[0]:
        raise ValueError(
            f"f_k has {free_energies.shape[0]} entries but u_kn has {u.shape[0]} states",
        )
    with np.errstate(divide="ignore"):
        log_n_k = np.where(counts > 0.0, np.log(np.maximum(counts, 1.0)), -np.inf)
    log_denominator = _log_mixture(u, log_n_k, free_energies)
    weights = np.exp(free_energies[:, None] - u - log_denominator[None, :])
    return counts[None, :] * (weights @ weights.T)


# ----------------------------------------------------------------- uncertainties

#: Relative singular-value cutoff of the pseudo-inverse in the covariance,
#: pymbar's ``_pseudoinverse`` default.
_PINV_RCOND = 1e-10

#: Bins per batched covariance solve in :func:`mbar_binned_free_energies_from_weights`.
_BIN_CHUNK = 2048


def mbar_weight_matrix(
    u_kn: np.ndarray,
    n_k: np.ndarray,
    f_k: np.ndarray,
) -> np.ndarray:
    """``W_nk = e^{f_k - u_kn} / sum_j N_j e^{f_j - u_jn}``, shape ``(N, K)``.

    At the converged ``f_k`` every column sums to one, unsampled states
    included (their ``f_k`` is defined by exactly that normalisation). The
    matrix is invariant to the gauge ``f -> f + a``.
    """
    u, counts = _validate(u_kn, n_k)
    free_energies = np.asarray(f_k, dtype=np.float64).reshape(-1)
    if free_energies.shape[0] != u.shape[0]:
        raise ValueError(
            f"f_k has {free_energies.shape[0]} entries but u_kn has {u.shape[0]} states",
        )
    _, log_n_k = _sampled_log_n_k(counts)
    log_denominator = _log_mixture(u, log_n_k, free_energies)
    return np.exp(free_energies[:, None] - u - log_denominator[None, :]).T


def _theta_from_gram(gram: np.ndarray, n_k: np.ndarray, rcond: float) -> np.ndarray:
    """``V S (I - S V^T N V S)^+ S V^T`` from ``W^T W = V S^2 V^T``; stacks over leading axes."""
    g = 0.5 * (gram + np.swapaxes(gram, -1, -2))
    s2, v = np.linalg.eigh(g)
    vs = v * np.sqrt(np.clip(s2, 0.0, None))[..., None, :]
    counts = np.asarray(n_k, dtype=np.float64)
    inner = np.swapaxes(vs, -1, -2) @ (counts[..., :, None] * vs)
    a = np.eye(g.shape[-1]) - inner
    return vs @ np.linalg.pinv(a, rcond=rcond) @ np.swapaxes(vs, -1, -2)


def mbar_free_energy_covariance(
    u_kn: np.ndarray,
    n_k: np.ndarray,
    f_k: np.ndarray,
    *,
    rcond: float = _PINV_RCOND,
) -> np.ndarray:
    """``Theta`` of the converged constants ``f_k``, shape ``(K, K)``.

    Only differences are estimable: use ``Theta_ii + Theta_jj - 2 Theta_ij``
    (:func:`mbar_free_energy_uncertainties`), never a diagonal entry alone.
    """
    w = mbar_weight_matrix(u_kn, n_k, f_k)
    return _theta_from_gram(w.T @ w, np.asarray(n_k, dtype=np.float64).reshape(-1), float(rcond))


def mbar_free_energy_uncertainties(
    u_kn: np.ndarray,
    n_k: np.ndarray,
    f_k: np.ndarray,
    *,
    statistical_inefficiency: float = 1.0,
    rcond: float = _PINV_RCOND,
) -> np.ndarray:
    """Standard error of ``f_j - f_i`` for every pair, shape ``(K, K)``, in ``kT``.

    ``statistical_inefficiency`` (``g >= 1``) scales the variance for
    correlated samples; the default treats them as independent.
    """
    theta = mbar_free_energy_covariance(u_kn, n_k, f_k, rcond=rcond)
    diag = np.diagonal(theta)
    var = diag[:, None] + diag[None, :] - 2.0 * theta
    return np.sqrt(np.clip(float(statistical_inefficiency) * var, 0.0, None))


def _normalised(w_n: np.ndarray) -> np.ndarray:
    w = np.asarray(w_n, dtype=np.float64).reshape(-1)
    if np.any(w < 0.0) or not np.all(np.isfinite(w)):
        raise ValueError("target weights must be finite and non-negative")
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("target weights sum to zero")
    return w / total


@dataclass(frozen=True)
class MBARBinnedFreeEnergies:
    """A binned landscape and its asymptotic standard errors (``kT``).

    Attributes
    ----------
    p :
        Target-state probability of each bin, shape ``(n_bins,)``. Sums to the
        share of the weight that falls inside the bins.
    f, f_se :
        ``-log p_b`` and its standard error; NaN where the bin is empty.
    f_rel, f_rel_se :
        ``f_b - f_r`` relative to the reference bin ``r`` and its standard
        error (zero at ``r``), the quantity a profile shifted to its minimum
        shows. NaN when there is no reference.
    reference :
        Index of the reference bin, ``-1`` for none.
    counts :
        Samples per bin.
    """

    p: np.ndarray
    f: np.ndarray
    f_se: np.ndarray
    f_rel: np.ndarray
    f_rel_se: np.ndarray
    reference: int
    counts: np.ndarray


def mbar_binned_free_energies_from_weights(
    w_nk: np.ndarray,
    n_k: np.ndarray,
    w_n: np.ndarray,
    bin_n: np.ndarray,
    n_bins: int,
    *,
    reference: str | int | None = "max",
    statistical_inefficiency: float = 1.0,
    rcond: float = _PINV_RCOND,
) -> MBARBinnedFreeEnergies:
    """Binned ``F_b = -log p_b`` with Shirts--Chodera standard errors.

    Each bin is a zero-count state with weights ``w_n 1_b(x_n) / p_b``
    (pymbar's PMF construction). Its Gram entries against the sampled states
    and the target are bin sums, so the cost is ``O(N K)`` once plus a small
    ``(K + 3)``-square solve per bin; the covariance of a pair of zero-count
    states does not depend on which other zero-count states are present, so
    solving bin by bin equals solving all bins at once.

    Parameters
    ----------
    w_nk, n_k :
        :func:`mbar_weight_matrix` and the sample counts behind it.
    w_n :
        Target weights of every sample (any normalisation).
    bin_n :
        Bin of each sample, ``-1`` (or anything outside ``[0, n_bins)``) for a
        sample in no bin; such samples still count towards the normalisation.
    n_bins :
        Number of bins (flatten a 2-D grid first).
    reference :
        ``"max"`` (the most probable bin, i.e. the zero of a profile shifted to
        its minimum), a bin index, or ``None``.
    statistical_inefficiency :
        Variance multiplier ``g`` for correlated samples (default 1).
    """
    w_mat = np.asarray(w_nk, dtype=np.float64)
    counts = np.asarray(n_k, dtype=np.float64).reshape(-1)
    w = _normalised(w_n)
    bins = np.asarray(bin_n, dtype=np.int64).reshape(-1)
    nb = int(n_bins)
    if w_mat.ndim != 2 or w_mat.shape[1] != counts.shape[0]:
        raise ValueError(f"w_nk must be (N, K) with K = len(n_k); got {w_mat.shape}")
    if not (w_mat.shape[0] == w.shape[0] == bins.shape[0]):
        raise ValueError("w_nk, w_n and bin_n must describe the same samples")
    k = counts.shape[0]
    inside = (bins >= 0) & (bins < nb)
    bi, wi = bins[inside], w[inside]
    p = np.bincount(bi, weights=wi, minlength=nb)
    s2 = np.bincount(bi, weights=wi * wi, minlength=nb)
    n_in = np.bincount(bi, minlength=nb)
    cross = np.stack(
        [np.bincount(bi, weights=wi * w_mat[inside, j], minlength=nb) for j in range(k)], axis=1,
    )  # (nb, K): sum over the bin of w_n W_nk
    occupied = np.flatnonzero(p > 0.0)
    if reference is None or occupied.size == 0:
        ref = -1
    elif isinstance(reference, str):
        if reference != "max":
            raise ValueError(f"reference must be 'max', a bin index or None; got {reference!r}")
        ref = int(np.argmax(p))
    else:
        ref = int(reference)
        if not (0 <= ref < nb) or p[ref] <= 0.0:
            raise ValueError(f"reference bin {ref} is empty or out of range")

    f = np.full(nb, np.nan)
    f_se = np.full(nb, np.nan)
    f_rel = np.full(nb, np.nan)
    f_rel_se = np.full(nb, np.nan)
    if occupied.size:
        f[occupied] = -np.log(p[occupied])
        if ref >= 0:
            f_rel[occupied] = f[occupied] - f[ref]
        g_kk = w_mat.T @ w_mat
        g_kt = w_mat.T @ w
        g_tt = float(w @ w)
        t, b, r = k, k + 1, k + 2
        d = k + 3 if ref >= 0 else k + 2
        n_aug = np.concatenate([counts, np.zeros(d - k)])
        upper = np.triu_indices(d, 1)
        g_scale = float(statistical_inefficiency)
        for start in range(0, occupied.size, _BIN_CHUNK):
            sel = occupied[start:start + _BIN_CHUNK]
            gram = np.zeros((sel.size, d, d), dtype=np.float64)
            gram[:, :k, :k] = g_kk
            gram[:, :k, t] = g_kt
            gram[:, t, t] = g_tt
            gram[:, :k, b] = cross[sel] / p[sel, None]
            gram[:, t, b] = s2[sel] / p[sel]
            gram[:, b, b] = s2[sel] / p[sel] ** 2
            if ref >= 0:
                gram[:, :k, r] = cross[ref] / p[ref]
                gram[:, t, r] = s2[ref] / p[ref]
                gram[:, r, r] = s2[ref] / p[ref] ** 2
                gram[:, b, r] = np.where(sel == ref, s2[ref] / p[ref] ** 2, 0.0)
            gram[:, upper[1], upper[0]] = gram[:, upper[0], upper[1]]
            theta = _theta_from_gram(gram, n_aug, float(rcond))
            var_abs = theta[:, b, b] + theta[:, t, t] - 2.0 * theta[:, b, t]
            f_se[sel] = np.sqrt(np.clip(g_scale * var_abs, 0.0, None))
            if ref >= 0:
                var_rel = theta[:, b, b] + theta[:, r, r] - 2.0 * theta[:, b, r]
                var_rel = np.where(sel == ref, 0.0, var_rel)
                f_rel_se[sel] = np.sqrt(np.clip(g_scale * var_rel, 0.0, None))
    return MBARBinnedFreeEnergies(
        p=p, f=f, f_se=f_se, f_rel=f_rel, f_rel_se=f_rel_se, reference=ref, counts=n_in,
    )


