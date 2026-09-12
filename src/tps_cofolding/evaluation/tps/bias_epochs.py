"""Historical OPES biases, and whether they moved slowly enough to reuse.

Multi-state reweighting over bias epochs needs something the run does not
otherwise keep: the bias as it stood at each point in the run. The full kernel
state is checkpointed, but generation directories are rotated away by
``keep_last``, so by the end of a long run only the last dozen survive. This
module writes a small kernel-only snapshot per epoch outside the pruned tree
and reads it back.

Why epochs are a fiction, and when it is a harmless one
-------------------------------------------------------
Treating an adaptive run as a sequence of fixed biases is wrong in principle:
the bias never stopped moving, so no epoch's samples are equilibrium samples of
that epoch's Hamiltonian. The error is controlled by a tracking argument. Write
``epsilon_t`` for the distance between the sampler's law and the stationary law
of the instantaneous bias. One sweep contracts the old lag by the sampler's
relaxation factor ``rho`` and adds whatever the bias moved in the meantime,

.. math::

    \\epsilon_{t+1} \\le \\rho\\, \\epsilon_t + \\dot\\delta_t
    \\quad\\Longrightarrow\\quad
    \\epsilon \\lesssim \\frac{\\dot\\delta}{1 - \\rho}
              \\approx \\dot\\delta\\, \\tau_{\\rm int},

so the criterion is a *ratio of timescales*, not a property of the bias alone.
A bias that lurches is fine if the sampler relaxes faster still; a bias that
barely moves is not fine if the sampler never decorrelates. With ``delta_b``
the bias change across epoch ``b`` in units of ``kT`` and ``Delta t_b`` its
length in MC steps, the per-epoch estimate is

.. math::

    \\hat\\epsilon_b = \\delta_b \\, \\tau_{\\rm int} / \\Delta t_b ,
    \\qquad
    \\delta_b = \\beta \\sup_s \\lvert V_{b+1}(s) - V_b(s) \\rvert ,

the supremum taken over the occupied CVs rather than the whole grid, since
unvisited regions cannot contribute lag.

The preferred production setup avoids the question entirely: freeze deposition
and sample the static bias, which is a single epoch and exactly stationary.
Epoch MBAR is the data-efficient fallback for runs that adapted throughout, and
it should be reported with :func:`adiabaticity_report` alongside.

References
----------
Invernizzi & Parrinello, *J. Phys. Chem. Lett.* **11**, 2731 (2020) -- OPES and
its quasi-static limit. Sokal, *Monte Carlo Methods in Statistical Mechanics*
(1997) -- the automatic windowing used for ``tau_int``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    filter_replica_samples,
)
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.utils.atomic_json import atomic_write_json

__all__ = [
    "BIAS_EPOCH_DIRNAME",
    "BiasEpoch",
    "adiabaticity_report",
    "assign_sample_epochs",
    "discover_bias_epochs",
    "epoch_bias_kbt_fn",
    "epoch_reweight_inputs",
    "integrated_autocorrelation_time",
    "write_bias_epoch_snapshot",
]

#: Sits beside ``checkpoints/`` in the run root, so ``keep_last`` never sees it.
BIAS_EPOCH_DIRNAME = "bias_epochs"

_INDEX_FILENAME = "index.json"

#: Residual lag, in ``kT``, above which epoch states stop being trustworthy.
#: Half a ``kT`` is the scale at which a free-energy error starts to matter for
#: the barrier heights these runs are trying to resolve.
DEFAULT_ADIABATICITY_THRESHOLD = 0.5

#: Sokal's windowing constant: the sum is truncated at the first lag ``W`` with
#: ``W >= c tau(W)``, trading a little bias for a large variance reduction.
_SOKAL_C = 5.0


@dataclass(frozen=True)
class BiasEpoch:
    """One archived bias state.

    Attributes
    ----------
    index :
        Position in chronological order, which is the identifier every other
        function here uses. Not necessarily the discriminator in the filename.
    mc_step :
        MC step at which the snapshot was taken.
    path :
        JSON kernel state, readable by :meth:`TorchOPESBias.load_state`.
    """

    index: int
    mc_step: int
    path: Path


def write_bias_epoch_snapshot(
    bias: TorchOPESBias,
    root: Path | str,
    *,
    epoch_index: int,
    mc_step: int,
    bias_cv_names: Sequence[str] | None = None,
) -> Path:
    """Archive ``bias`` under ``root/bias_epochs`` and record its MC step.

    Kernels only, so the cost is negligible next to a generation checkpoint.
    Rewriting an existing ``epoch_index`` replaces it, which is what a resumed
    run replaying rounds needs.

    Returns
    -------
    pathlib.Path
        The state file that was written.
    """
    directory = Path(root) / BIAS_EPOCH_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"epoch_{int(epoch_index):06d}.json"
    bias.save_state(
        directory / filename,
        bias_cv_names=list(bias_cv_names) if bias_cv_names is not None else None,
    )

    index_path = directory / _INDEX_FILENAME
    entries = {
        int(item["epoch_index"]): item for item in _read_index(index_path)
    }
    entries[int(epoch_index)] = {
        "epoch_index": int(epoch_index),
        "mc_step": int(mc_step),
        "file": filename,
    }
    atomic_write_json(
        index_path,
        {"epochs": [entries[key] for key in sorted(entries)]},
    )
    return directory / filename


def _read_index(index_path: Path) -> list[dict[str, Any]]:
    if not index_path.is_file():
        return []
    import json

    payload = json.loads(index_path.read_text())
    return list(payload.get("epochs", []))


def discover_bias_epochs(root: Path | str) -> list[BiasEpoch]:
    """Return the archived epochs under ``root``, oldest first.

    ``BiasEpoch.index`` is assigned by chronological position, so it is stable
    against however the snapshots happened to be named.
    """
    directory = Path(root) / BIAS_EPOCH_DIRNAME
    entries = _read_index(directory / _INDEX_FILENAME)
    ordered = sorted(entries, key=lambda item: int(item["mc_step"]))
    return [
        BiasEpoch(
            index=position,
            mc_step=int(item["mc_step"]),
            path=directory / str(item["file"]),
        )
        for position, item in enumerate(ordered)
        if (directory / str(item["file"])).is_file()
    ]


def assign_sample_epochs(
    rows: Sequence[ReplicaCVSample | dict[str, Any]],
    epochs: Sequence[BiasEpoch],
) -> np.ndarray:
    """Label each sample with the bias it was actually run under.

    A snapshot taken at MC step ``T`` records the bias as of ``T``, so a sample
    belongs to the latest snapshot at or before its own step. Samples that
    predate the first snapshot are assigned to it; their bias is
    over-represented, which :func:`adiabaticity_report` will show up as drift
    if it matters.
    """
    samples = filter_replica_samples(list(rows))
    if not epochs:
        return np.zeros(len(samples), dtype=np.int64)
    boundaries = np.asarray([epoch.mc_step for epoch in epochs], dtype=np.int64)
    steps = np.asarray([row.mc_step for row in samples], dtype=np.int64)
    return np.clip(np.searchsorted(boundaries, steps, side="right") - 1, 0, None)


def _bias_cv_columns(points: torch.Tensor, bias: TorchOPESBias) -> torch.Tensor:
    """Restrict a dump-CV matrix to the leading columns the bias acts on.

    ``study.fes.dump_cvs`` routinely records more CVs than the bias biases --
    six on the Boltz cells against a two-dimensional bias -- and
    :func:`~tps_cofolding.evaluation.tps.oneopes_cv_dump.stored_replica0_cv_names`
    builds the stored vector as bias CVs first, then dump extras, then aux. So
    the bias CVs are always the leading ``bias.ndim`` columns, and handing the
    full width to ``batch_evaluate`` raises a shape error that the caller only
    logs, silently dropping epoch MBAR for the whole run.
    """
    ndim = int(bias.ndim)
    width = int(points.shape[-1])
    if width == ndim:
        return points
    if width < ndim:
        raise ValueError(
            f"epoch bias needs {ndim} CV column(s) but the sample vector has "
            f"only {width}; check study.fes.dump_cvs against the bias CVs",
        )
    return points[:, :ndim]


def epoch_bias_kbt_fn(
    epochs: Sequence[BiasEpoch],
    *,
    device: str = "cpu",
):
    """Return ``(epoch, cv[N, D]) -> beta V_epoch(cv)[N]``, loading lazily.

    The returned callable is the ``bias_kbt_fn`` that
    :func:`~tps_cofolding.evaluation.tps.mbar_states.build_reduced_potential_matrix`
    expects. Restored biases are cached, since MBAR asks every epoch for every
    sample.
    """
    by_index = {epoch.index: epoch for epoch in epochs}
    cache: dict[int, TorchOPESBias] = {}

    def bias_kbt(epoch: int, cv: np.ndarray) -> np.ndarray:
        key = int(epoch)
        if key not in by_index:
            raise KeyError(
                f"epoch {key} has no archived bias; have {sorted(by_index)}",
            )
        if key not in cache:
            cache[key] = TorchOPESBias.load_state(by_index[key].path, device=device)
        bias = cache[key]
        points = torch.as_tensor(np.asarray(cv, dtype=np.float64), dtype=torch.float64)
        if points.ndim == 1:
            points = points.reshape(-1, 1)
        points = _bias_cv_columns(points, bias)
        values = bias.batch_evaluate(points.to(bias.device))
        return (values / float(bias.kbt)).detach().cpu().numpy().astype(np.float64)

    return bias_kbt


def epoch_reweight_inputs(
    rows: Sequence[ReplicaCVSample | dict[str, Any]],
    root: Path | str,
    *,
    device: str = "cpu",
    threshold: float = DEFAULT_ADIABATICITY_THRESHOLD,
) -> dict[str, Any]:
    """Assemble the epoch arguments that the pooled FES writer takes.

    Spreads into
    :func:`~tps_cofolding.evaluation.tps.oneopes_fes.write_pooled_reweight_fes`.
    Returns an empty mapping when a run archived no snapshots, which leaves the
    estimator in its single-epoch freeze-then-static reading rather than
    failing.
    """
    epochs = discover_bias_epochs(root)
    if len(epochs) < 2:
        return {}
    return {
        "sample_epochs": assign_sample_epochs(rows, epochs),
        "bias_kbt_fn": epoch_bias_kbt_fn(epochs, device=device),
        "adiabaticity": adiabaticity_report(
            rows, epochs, threshold=threshold, device=device,
        ),
    }


def integrated_autocorrelation_time(series: Sequence[float] | np.ndarray) -> float:
    """``tau_int = 1 + 2 sum_t rho_t`` with Sokal's automatic windowing.

    In units of samples. Returns 1 for a series with no variance (nothing to
    decorrelate) and NaN when the series is too short to estimate anything.
    """
    x = np.asarray(series, dtype=np.float64).reshape(-1)
    n = x.size
    if n < 4:
        return float("nan")
    centred = x - x.mean()
    variance = float(np.dot(centred, centred)) / n
    if variance <= 0.0 or not math.isfinite(variance):
        return 1.0

    # Autocovariance by FFT: O(n log n) rather than O(n^2), which matters
    # because this runs over every replica of a long production trace.
    padded = int(2 ** math.ceil(math.log2(2 * n)))
    spectrum = np.fft.rfft(centred, n=padded)
    autocov = np.fft.irfft(spectrum * np.conjugate(spectrum), n=padded)[:n]
    autocov /= n * variance

    tau = 1.0
    for window in range(1, n):
        tau += 2.0 * float(autocov[window])
        if window >= _SOKAL_C * tau:
            break
    return float(max(tau, 1.0))


def _sampling_stride(rows: Sequence[ReplicaCVSample]) -> float:
    """Median MC steps between consecutive samples of one replica."""
    steps = np.asarray(sorted(row.mc_step for row in rows), dtype=np.float64)
    if steps.size < 2:
        return 1.0
    gaps = np.diff(steps)
    gaps = gaps[gaps > 0.0]
    return float(np.median(gaps)) if gaps.size else 1.0


def _worst_autocorrelation_steps(samples: Sequence[ReplicaCVSample]) -> float:
    """Slowest per-replica CV autocorrelation time, in MC steps.

    Worst case rather than typical: one badly stuck rung is enough to invalidate
    the epoch approximation for the pooled estimate.
    """
    by_replica: dict[int, list[ReplicaCVSample]] = {}
    for row in samples:
        by_replica.setdefault(int(row.replica_idx), []).append(row)

    worst = 0.0
    for rows in by_replica.values():
        ordered = sorted(rows, key=lambda row: row.mc_step)
        cv = np.asarray([row.cv[0] for row in ordered], dtype=np.float64)
        tau_samples = integrated_autocorrelation_time(cv)
        if not math.isfinite(tau_samples):
            continue
        worst = max(worst, tau_samples * _sampling_stride(ordered))
    return worst if worst > 0.0 else 1.0


def adiabaticity_report(
    rows: Sequence[ReplicaCVSample | dict[str, Any]],
    epochs: Sequence[BiasEpoch],
    *,
    threshold: float = DEFAULT_ADIABATICITY_THRESHOLD,
    device: str = "cpu",
) -> dict[str, Any]:
    """Estimate the lag incurred by treating each bias epoch as static.

    Parameters
    ----------
    rows :
        Samples whose CVs define the occupied region and the sampler timescale.
    epochs :
        Archived biases from :func:`discover_bias_epochs`.
    threshold :
        Largest tolerable ``epsilon``, in ``kT``.
    device :
        Torch device for the restored biases.

    Returns
    -------
    dict
        JSON-ready, with ``delta_kbt`` and ``epsilon_kbt`` per epoch boundary,
        their maxima, the sampler's ``tau_int`` in MC steps, and the
        ``adiabatic_ok`` verdict. A single epoch is exactly static and reports
        no drift.
    """
    samples = filter_replica_samples(list(rows))
    base: dict[str, Any] = {
        "n_epochs": len(epochs),
        "threshold": float(threshold),
        "delta_kbt": [],
        "epsilon_kbt": [],
        "delta_max": 0.0,
        "epsilon_max": 0.0,
        "tau_int": float("nan"),
        "adiabatic_ok": True,
    }
    if len(epochs) < 2 or not samples:
        return base

    cv = np.asarray([row.cv for row in samples], dtype=np.float64)
    if cv.ndim == 1:
        cv = cv.reshape(-1, 1)
    bias_kbt = epoch_bias_kbt_fn(epochs, device=device)
    potentials = [bias_kbt(epoch.index, cv) for epoch in epochs]

    tau_int = _worst_autocorrelation_steps(samples)
    deltas: list[float] = []
    epsilons: list[float] = []
    for left, right in zip(epochs, epochs[1:]):
        delta = float(np.max(np.abs(potentials[right.index] - potentials[left.index])))
        span = max(float(right.mc_step - left.mc_step), 1.0)
        deltas.append(delta)
        epsilons.append(delta * tau_int / span)

    epsilon_max = float(max(epsilons)) if epsilons else 0.0
    base.update(
        {
            "delta_kbt": deltas,
            "epsilon_kbt": epsilons,
            "delta_max": float(max(deltas)) if deltas else 0.0,
            "epsilon_max": epsilon_max,
            "tau_int": float(tau_int),
            "adiabatic_ok": bool(epsilon_max <= float(threshold)),
        },
    )
    return base
