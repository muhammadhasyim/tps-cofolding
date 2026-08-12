"""Resume hook: YAML ``update_until`` must override checkpoint bias state."""

from __future__ import annotations

import torch

from tps_cofolding.evaluation.tps.replica_exchange import ScaledExploreBias
from tps_cofolding.evaluation.tps.studies.oneopes import apply_yaml_update_until_on_resume
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def _shared_stack(*, update_until: int | None = None) -> list[ScaledExploreBias]:
    inner = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        barrier=5.0,
        biasfactor=5.0,
        explore=True,
        fixed_sigma=torch.tensor([0.05]),
        pace=1,
        update_until=update_until,
        compression_threshold=0.0,
        device="cpu",
        dtype=torch.float64,
    )
    return [ScaledExploreBias(inner, bias_scale=s) for s in (1.0, 1.3)]


def test_resume_applies_yaml_update_until_and_freezes_at_phase_a_end() -> None:
    """Phase A checkpoint with ``update_until=None`` must freeze at YAML step."""
    explore_biases = _shared_stack(update_until=None)
    inner = explore_biases[0].inner
    assert inner.update_until is None

    # Simulate deposits through Phase A (50k) with never-freeze checkpoint state.
    for step, x in enumerate(range(1, 51), start=1):
        inner.update(torch.tensor([float(x)], dtype=torch.float64), mc_step=step)
    n_at_50 = int(inner.n_kernels)

    apply_yaml_update_until_on_resume(
        explore_biases,
        update_until=50,
        completed_round=50,
    )
    assert inner.update_until == 50

    inner.update(torch.tensor([100.0], dtype=torch.float64), mc_step=51)
    assert int(inner.n_kernels) == n_at_50


def test_resume_patch_deduplicates_shared_inner() -> None:
    explore_biases = _shared_stack(update_until=None)
    inner = explore_biases[0].inner
    apply_yaml_update_until_on_resume(
        explore_biases,
        update_until=50_000,
        completed_round=50_000,
    )
    assert inner.update_until == 50_000
    assert explore_biases[1].inner.update_until == 50_000
