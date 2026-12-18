"""Finding the OPES kernel, the composite or the walls inside a wrapped bias; a bias evaluated at stored CVs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any
import torch
from typing import TYPE_CHECKING

from tps_cofolding.enhanced.base import CVValue, EnhancedSamplingBias
from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias, _as_bias_value_tensor

if TYPE_CHECKING:
    from tps_cofolding.enhanced.restraints import CompositeBias
import numpy as np


def _side_effect_free_evaluate(
    bias: EnhancedSamplingBias,
    cv: CVValue,
) -> float:
    """Evaluate bias at ``cv`` without depositing kernels or advancing PACE."""
    if hasattr(bias, "evaluate"):
        return float(bias.evaluate(cv))  # type: ignore[attr-defined]
    raise TypeError(f"bias {type(bias)!r} has no side-effect-free evaluate()")


def _unwrap_to_composite_bias(
    bias: EnhancedSamplingBias,
) -> "CompositeBias | None":
    from tps_cofolding.enhanced.restraints import CompositeBias

    current: EnhancedSamplingBias | None = bias
    for _ in range(8):
        if current is None:
            return None
        if isinstance(current, CompositeBias):
            return current
        if isinstance(current, ScaledExploreBias):
            current = current.inner
            continue
        break
    return None


def _has_static_funnel_walls(bias: EnhancedSamplingBias) -> bool:
    comp = _unwrap_to_composite_bias(bias)
    return comp is not None and bool(comp.walls)


def _is_composite_bias(bias: EnhancedSamplingBias) -> bool:
    return _has_static_funnel_walls(bias)


def _bias_uses_full_cv(bias: EnhancedSamplingBias) -> bool:
    """True when evaluate/update must see dump extras (walls or MultiCV aux)."""
    if _is_composite_bias(bias):
        return True
    from tps_cofolding.enhanced.base import SliceCVBias

    return isinstance(bias, SliceCVBias)


def _cv_for_shoot_bias(
    bias: EnhancedSamplingBias,
    cv: CVValue,
    *,
    leading_ndim: int | None,
) -> CVValue:
    """Return CV values passed to ``compute_acceptance_factor`` during shoots."""
    if _bias_uses_full_cv(bias):
        return cv
    return _leading_cv_for_bias(cv, leading_ndim=leading_ndim)


def active_cv_column_indices(
    d_cv: int,
    *,
    leading_ndim: int | None = None,
    biases: Sequence[EnhancedSamplingBias | None] = (),
    auxiliary_biases: Sequence[EnhancedSamplingBias] = (),
) -> list[int] | None:
    """Column indices of ``cv`` (``[R, D_cv]``) read by ``biases`` and ``auxiliary_biases``.

    Returns ``None`` when all ``d_cv`` columns must be checked (for instance, a
    custom bias object with unknown dimensionality when ``leading_ndim is None``).
    Passive ``collect_only`` diagnostic columns (``amaro_*``, ``boltz_confidence``,
    or unrequested SuCOS dump columns) intentionally return ``NaN`` outside
    ``collecting_samples()`` and must not force Metropolis rejection.
    """
    if d_cv <= 0:
        return []
    from tps_cofolding.enhanced.base import SliceCVBias
    from tps_cofolding.enhanced.composite.bias import CompositeOpesBias
    from tps_cofolding.enhanced.composite.expanded_ladder import TorchOPESExpandedScorePT
    from tps_cofolding.enhanced.restraints import CompositeBias

    cols: set[int] = set()
    if leading_ndim is not None:
        cols.update(range(min(d_cv, max(0, int(leading_ndim)))))

    non_none_primary = [b for b in biases if b is not None]
    if leading_ndim is None and not non_none_primary and not auxiliary_biases:
        return None

    def _add_bias_cols(bias: EnhancedSamplingBias) -> bool:
        cur: Any = bias
        for _ in range(8):
            if isinstance(cur, ScaledExploreBias):
                cur = cur.inner
                continue
            break
        if isinstance(cur, TorchOPESExpandedScorePT):
            return True
        if isinstance(cur, CompositeBias):
            cols.update(range(min(d_cv, max(0, int(cur.main_ndim)))))
            for wall in cur.walls:
                if 0 <= int(wall.cv_index) < d_cv:
                    cols.add(int(wall.cv_index))
            return True
        if isinstance(cur, CompositeOpesBias):
            cols.update(range(min(d_cv, max(0, int(cur.main_ndim)))))
            return True
        if isinstance(cur, SliceCVBias):
            if 0 <= int(cur.cv_index) < d_cv:
                cols.add(int(cur.cv_index))
            return True
        ndim = getattr(cur, "ndim", None)
        if isinstance(ndim, int) and ndim >= 0:
            cols.update(range(min(d_cv, ndim)))
            return True
        return leading_ndim is not None

    for b in non_none_primary:
        if not _add_bias_cols(b):
            return None
    for aux in auxiliary_biases:
        cur_aux: Any = aux
        for _ in range(8):
            if isinstance(cur_aux, ScaledExploreBias):
                cur_aux = cur_aux.inner
                continue
            break
        if isinstance(cur_aux, (SliceCVBias, CompositeBias, CompositeOpesBias, TorchOPESExpandedScorePT)):
            _add_bias_cols(aux)
        else:
            return None
    return sorted(cols)


def active_cv_finite_mask(
    cv: torch.Tensor,
    *,
    leading_ndim: int | None = None,
    biases: Sequence[EnhancedSamplingBias | None] = (),
    auxiliary_biases: Sequence[EnhancedSamplingBias] = (),
) -> torch.Tensor:
    """Per-row ``(R,)`` bool mask: True iff all active bias/wall/aux CV columns are finite."""
    cv_2d = cv.reshape(1, -1) if cv.ndim <= 1 else cv.reshape(int(cv.shape[0]), -1)
    r, d_cv = int(cv_2d.shape[0]), int(cv_2d.shape[1])
    if d_cv == 0:
        return torch.ones(r, dtype=torch.bool, device=cv.device)
    cols = active_cv_column_indices(
        d_cv,
        leading_ndim=leading_ndim,
        biases=biases,
        auxiliary_biases=auxiliary_biases,
    )
    if cols is None or len(cols) == d_cv:
        return torch.isfinite(cv_2d).all(dim=1)
    if not cols:
        return torch.ones(r, dtype=torch.bool, device=cv.device)
    idx = torch.tensor(cols, dtype=torch.long, device=cv_2d.device)
    return torch.isfinite(cv_2d.index_select(1, idx)).all(dim=1)


def _bias_energy(
    bias: EnhancedSamplingBias | None,
    cv: CVValue | None,
    *,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None = None,
    sums: Any | None = None,
) -> float:
    if bias is None or cv is None:
        return 0.0
    composite = as_composite_bias(bias)
    if composite is not None:
        from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias

        scale = float(bias.bias_scale) if isinstance(bias, ScaledExploreBias) else 1.0
        return scale * float(composite.evaluate(cv, sums=sums))
    expanded = as_expanded_score_pt_bias(bias)
    if expanded is not None:
        if sums is None:
            return 0.0
        from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias

        scale = float(bias.bias_scale) if isinstance(bias, ScaledExploreBias) else 1.0
        return scale * float(expanded.evaluate_from_sums(sums))
    if _has_static_funnel_walls(bias):
        return float(bias.evaluate(cv))  # type: ignore[attr-defined]
    if evaluate_fn is not None:
        return float(evaluate_fn(bias, cv))
    return _side_effect_free_evaluate(bias, cv)


def _leading_cv_for_bias(
    cv: CVValue,
    *,
    leading_ndim: int | None,
) -> CVValue:
    if leading_ndim is None:
        return cv
    n_lead = int(leading_ndim)
    if isinstance(cv, torch.Tensor):
        if cv.ndim >= 2:
            if int(cv.shape[-1]) <= n_lead:
                return cv
            return cv[..., :n_lead]
        flat = cv.detach().reshape(-1)
        if flat.numel() <= n_lead:
            return cv
        return flat[:n_lead]
    if isinstance(cv, (list, tuple)):
        if len(cv) <= n_lead:
            return cv
        return tuple(cv[:n_lead])
    return cv


def _bias_value_tensor(
    bias: EnhancedSamplingBias | None,
    cv: torch.Tensor,
    *,
    evaluate_fn: Callable[[EnhancedSamplingBias, CVValue], float] | None,
    leading_ndim: int | None,
) -> torch.Tensor:
    """Scalar or batched ``V(cv)`` as a tensor on ``cv.device``."""
    device = cv.device
    if bias is None:
        if cv.ndim >= 2:
            return torch.zeros(cv.shape[0], dtype=torch.float64, device=device)
        return torch.zeros((), dtype=torch.float64, device=device)
    bias_cv = cv if _bias_uses_full_cv(bias) else _leading_cv_for_bias(cv, leading_ndim=leading_ndim)
    if evaluate_fn is not None:
        if isinstance(bias_cv, torch.Tensor) and bias_cv.ndim >= 2 and bias_cv.shape[0] > 1:
            rows = [
                _as_bias_value_tensor(evaluate_fn(bias, bias_cv[i]), device=device)
                for i in range(int(bias_cv.shape[0]))
            ]
            return torch.stack(rows)
        return _as_bias_value_tensor(evaluate_fn(bias, bias_cv), device=device)
    ev_batch = getattr(bias, "evaluate_batch", None)
    if callable(ev_batch) and isinstance(bias_cv, torch.Tensor) and bias_cv.ndim >= 2:
        return ev_batch(bias_cv).to(dtype=torch.float64).reshape(-1)
    ev = getattr(bias, "evaluate", None)
    if ev is None:
        return torch.zeros((), dtype=torch.float64, device=device)
    if isinstance(bias_cv, torch.Tensor) and bias_cv.ndim >= 2 and bias_cv.shape[0] > 1:
        rows = [
            _as_bias_value_tensor(ev(bias_cv[i]), device=device)
            for i in range(int(bias_cv.shape[0]))
        ]
        return torch.stack(rows)
    return _as_bias_value_tensor(ev(bias_cv), device=device)


def _leading_cv_tensor(
    cv: CVValue,
    *,
    leading_ndim: int | None,
    device: torch.device | None = None,
) -> torch.Tensor:
    led = _leading_cv_for_bias(cv, leading_ndim=leading_ndim)
    if isinstance(led, torch.Tensor):
        t = led.reshape(-1).to(dtype=torch.float64)
    else:
        t = torch.as_tensor(led, dtype=torch.float64).reshape(-1)
    if device is not None:
        t = t.to(device=device)
    return t


def unwrap_main_bias(bias: EnhancedSamplingBias) -> EnhancedSamplingBias:
    """Return the primary bias when ``bias`` is a :class:`CompositeBias` wrapper."""
    from tps_cofolding.enhanced.restraints import CompositeBias

    if isinstance(bias, CompositeBias):
        return bias.main
    return bias


def as_composite_bias(bias: EnhancedSamplingBias | None):
    """Return :class:`CompositeOpesBias` when present."""
    if bias is None:
        return None
    from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias
    from tps_cofolding.enhanced.composite.bias import CompositeOpesBias

    inner = bias.inner if isinstance(bias, ScaledExploreBias) else bias
    if isinstance(inner, CompositeOpesBias):
        return inner
    return None


as_composite_oneopes_bias = as_composite_bias  # old name, kept for the tests


def as_composite_kernel_expanded_bias(bias: EnhancedSamplingBias | None):
    """Alias for :func:`as_composite_bias` (legacy name)."""
    return as_composite_bias(bias)


def as_expanded_score_pt_bias(bias: EnhancedSamplingBias | None):
    """Return inner :class:`TorchOPESExpandedScorePT` when present.

    Unwraps :class:`~tps_cofolding.enhanced.opes.scaled_explore.ScaledExploreBias`
    (bias_scale == 1.0 is the only supported value for this method, so the
    wrapper is a pass-through). :class:`CompositeOpesBias`
    uses :class:`TorchOPESExpanded` instead and is not unwrapped here.
    """
    if bias is None:
        return None
    # Lazy import: replica_exchange.py imports this module at top level, so a
    # top-level import here would cycle (mirrors the same pattern in loop.py's
    # tps_step for the same reason).
    from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias
    from tps_cofolding.enhanced.composite.expanded_ladder import TorchOPESExpandedScorePT

    inner = bias.inner if isinstance(bias, ScaledExploreBias) else bias
    if isinstance(inner, TorchOPESExpandedScorePT):
        return inner
    return None


def resolve_bias_method_engine(
    bias: EnhancedSamplingBias | None,
) -> tuple[str | None, str | None, dict[str, Any]]:
    """Return ``(method, engine, params)`` for a bias object."""
    if bias is None:
        return None, None, {}
    from tps_cofolding.enhanced.opes.bias import TorchOPESBias
    from tps_cofolding.enhanced.restraints import HarmonicUmbrellaBias

    inner = unwrap_main_bias(bias)
    if isinstance(inner, TorchOPESBias):
        method = "opes_explore" if inner.explore else "opes_metad"
        return method, "torch", {
            "biasfactor": inner.biasfactor,
            "barrier": inner.barrier,
            "deposition_mode": inner.deposition_mode,
        }
    if isinstance(inner, HarmonicUmbrellaBias):
        return "restraint", "torch", {"center": inner.center, "kappa": inner.kappa}
    method = getattr(inner, "method", None)
    engine = getattr(inner, "engine", None)
    return (str(method) if method is not None else None, str(engine) if engine else None, {})


def evaluate_bias_kbt(
    bias: EnhancedSamplingBias | None,
    cv: torch.Tensor | float,
    *,
    mc_step: int = 0,
) -> float:
    """Return dimensionless bias ``V(s)/kBT`` at ``cv`` (side-effect free)."""
    if bias is None:
        return 0.0
    from tps_cofolding.enhanced.opes.bias import TorchOPESBias
    from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias
    from tps_cofolding.enhanced.restraints import CompositeBias, HarmonicUmbrellaBias, _slice_cv_for_main

    if isinstance(bias, ScaledExploreBias):
        return evaluate_bias_kbt(bias.inner, cv, mc_step=mc_step)
    if isinstance(bias, CompositeBias):
        main_kbt = evaluate_bias_kbt(
            bias.main,
            _slice_cv_for_main(cv, bias.main_ndim),
            mc_step=mc_step,
        )
        wall_kbt = 0.0
        if bias.walls:
            kbt = float(bias.kbt)
            wall_kbt = float(bias.wall_energy_sum(cv)) / kbt
        return main_kbt + wall_kbt
    inner = unwrap_main_bias(bias)
    if isinstance(inner, TorchOPESBias):
        v = inner.evaluate(cv).reshape(()).item()
        return float(v) / float(inner.kbt)
    if isinstance(inner, HarmonicUmbrellaBias):
        phi = inner._scalar_cv(cv)  # noqa: SLF001
        return inner.bias_potential(phi) / inner.kbt
    if hasattr(inner, "evaluate"):
        v = inner.evaluate(cv)  # type: ignore[attr-defined]
        kbt = float(getattr(inner, "kbt", 1.0))
        return float(v.reshape(()).item()) / kbt if isinstance(v, torch.Tensor) else float(v) / kbt
    return 0.0


def evaluate_bias_kbt_batch(
    bias: EnhancedSamplingBias | None,
    cv: np.ndarray,
) -> np.ndarray:
    """Batched sibling of :func:`evaluate_bias_kbt`: ``V(s)/kBT`` for many ``s``.

    Reconstructing a group's history means evaluating one archived bias at every sample it might be causally
    relevant to, which is a large batch, not a scalar. Only
    :class:`~tps_cofolding.enhanced.opes.bias.TorchOPESBias` gets a
    genuinely batched fast path (via ``batch_evaluate``); every other bias
    type falls back to one :func:`evaluate_bias_kbt` call per row, which is
    correct but not the intended use for a hot loop.

    ``bias_scale`` on a wrapping :class:`ScaledExploreBias` is deliberately
    ignored here, exactly as :func:`evaluate_bias_kbt` ignores it: the
    recorded ``explore_bias_kbt`` on a sample is always the *unscaled* inner
    bias, with scale applied separately downstream (see
    ``bias_scale_by_replica`` in
    :func:`~tps_cofolding.reweighting.snis.reweight_log_weights_for_samples`),
    so a cross-evaluator must match that convention or ITRE's "own epoch
    equals recorded bias" identity breaks.
    """
    from tps_cofolding.enhanced.opes.bias import TorchOPESBias

    # replica_exchange imports this module, so ScaledExploreBias is imported
    # here rather than at module scope, matching evaluate_bias_kbt above.
    from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias

    cv_arr = np.asarray(cv, dtype=np.float64)
    if cv_arr.ndim == 1:
        cv_arr = cv_arr.reshape(-1, 1)
    n = cv_arr.shape[0]
    if bias is None:
        return np.zeros(n, dtype=np.float64)
    if isinstance(bias, ScaledExploreBias):
        return evaluate_bias_kbt_batch(bias.inner, cv_arr)
    from tps_cofolding.enhanced.restraints import CompositeBias

    inner = unwrap_main_bias(bias)
    if isinstance(inner, TorchOPESBias):
        # A bias only ever sees its own leading CVs (see
        # ``_leading_cv_for_bias`` in replica_exchange.py); a caller passing
        # the full recorded CV tuple, including trailing diagnostic columns
        # the bias never used, must not fail dimension matching.
        leading = cv_arr[:, : inner.ndim] if cv_arr.shape[1] > inner.ndim else cv_arr
        points = torch.as_tensor(leading, dtype=torch.float64, device=inner.device)
        values = inner.batch_evaluate(points)
        out = (values / float(inner.kbt)).detach().cpu().numpy().astype(np.float64)
        if isinstance(bias, CompositeBias) and bias.walls:
            pts_full = torch.as_tensor(cv_arr, dtype=torch.float64)
            for wall in bias.walls:
                if wall.cv_index < cv_arr.shape[1]:
                    w_val = wall.evaluate_batch(pts_full).detach().cpu().numpy().astype(np.float64)
                    out = out + w_val / float(wall.kbt)
        return out
    return np.asarray(
        [evaluate_bias_kbt(bias, cv_arr[i]) for i in range(n)],
        dtype=np.float64,
    )
