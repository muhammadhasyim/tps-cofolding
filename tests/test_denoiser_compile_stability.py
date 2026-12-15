"""One OneOPES round presents several batch sizes; the denoiser must stay compiled.

The shoot runs the full ladder in one launch, each regrow runs a pair, and an
exchange terminal reshoot can run something else again. Under a static compile
every distinct size is a fresh Dynamo capture, and enough of them exhaust
``cache_size_limit`` and silently drop the denoiser to eager for the rest of the
run. Hinting the batch dimension dynamic collapses all of them onto one compile.
"""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

# The batch sizes one round actually presents: the ladder, then regrow pairs.
ROUND_BATCH_SIZES = (58, 58, 2, 58, 4, 58, 6, 58, 8, 58, 10, 58, 12, 58)

# pCN suffix at B=R, then staggered regrow chunks (MEK1: R=139, pair_batch=24).
PCN_REGROW_ROUND_BATCH_SIZES = (139, 48, 48, 42)


class _Stub:
    """Just enough of a core to exercise the real hint method."""

    def __init__(self, *, compile_dynamic_batch: bool) -> None:
        self.compile_dynamic_batch = compile_dynamic_batch

    hint = BoltzSamplerCore._hint_dynamic_batch


def _dynamic_dims(tensor: torch.Tensor) -> set[int]:
    """Dims Dynamo has been asked to treat as dynamic, however it records them.

    ``mark_dynamic`` and ``maybe_mark_dynamic`` write to different attributes,
    and which one holds the hint has moved between torch releases.
    """
    dims: set[int] = set()
    for attr in ("_dynamo_dynamic_indices", "_dynamo_weak_dynamic_indices"):
        dims |= set(getattr(tensor, attr, None) or ())
    return dims


def test_hint_is_a_no_op_when_disabled() -> None:
    x = torch.randn(4, 3, 3)
    _Stub(compile_dynamic_batch=False).hint(x)
    assert _dynamic_dims(x) == set()


def test_hint_marks_the_leading_dim_of_every_tensor() -> None:
    x = torch.randn(4, 3, 3)
    sigma = torch.randn(4)
    _Stub(compile_dynamic_batch=True).hint(x, sigma)
    assert _dynamic_dims(x) == {0}
    assert _dynamic_dims(sigma) == {0}


def test_hint_skips_scalars() -> None:
    scalar = torch.tensor(1.0)
    _Stub(compile_dynamic_batch=True).hint(scalar)
    assert _dynamic_dims(scalar) == set()


def _compiles_for(batch_sizes, *, hint: bool) -> int:
    """Successful Dynamo captures while replaying *batch_sizes* through a module."""
    from torch._dynamo.utils import counters

    class Denoiser(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(3, 3)

        def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            return self.lin(x) * sigma.view(-1, 1, 1)

    torch._dynamo.reset()
    counters.clear()
    stub = _Stub(compile_dynamic_batch=hint)
    # Eager backend still runs Dynamo and records frame captures. Inductor
    # C++ codegen is a different machine: this env's include path is mixed
    # across pixi prefixes and cannot compile cpp_prefix.h.
    compiled = torch.compile(Denoiser(), backend="eager")
    with torch.inference_mode():
        for b in batch_sizes:
            x = torch.randn(b, 8, 3)
            sigma = torch.full((b,), 0.5)
            stub.hint(x, sigma)
            compiled(x, sigma)
    return int(counters.get("frames", {}).get("ok", 0))


@pytest.mark.slow
def test_dynamic_hint_collapses_pcn_regrow_round_onto_one_compile() -> None:
    static = _compiles_for(PCN_REGROW_ROUND_BATCH_SIZES, hint=False)
    dynamic = _compiles_for(PCN_REGROW_ROUND_BATCH_SIZES, hint=True)
    assert static > 1, "expected a static compile to recapture on each new batch size"
    assert dynamic == 1


def test_pcn_regrow_pad_uses_bounded_buckets_not_always_max() -> None:
    core = BoltzSamplerCore.__new__(BoltzSamplerCore)
    core.compile_batch_pad = 139
    core._compile_batch_buckets = BoltzSamplerCore._build_compile_batch_buckets(139, 4)
    padded_sizes: set[int] = set()
    for batch_size in PCN_REGROW_ROUND_BATCH_SIZES:
        x = torch.randn(batch_size, 4, 3)
        _, _, padded = BoltzSamplerCore._maybe_pad_denoiser_batch(
            core, x, 0.5, batch_size,
        )
        padded_sizes.add(padded)
        assert padded >= batch_size
        assert padded <= 139
    assert len(padded_sizes) <= 4


def test_pad_148_batch_1_does_not_pad_to_full_ladder() -> None:
    """Regression: serial init seeding at batch=1 must not pay batch-148 rollout cost."""
    core = BoltzSamplerCore.__new__(BoltzSamplerCore)
    core.compile_batch_pad = 148
    core._compile_batch_buckets = BoltzSamplerCore._build_compile_batch_buckets(148, 4)
    x = torch.randn(1, 4, 3)
    _, _, padded = BoltzSamplerCore._maybe_pad_denoiser_batch(core, x, 0.5, 1)
    assert padded < 148
    assert padded >= 1


def test_compile_batch_bucket_count_stays_under_cache_limit() -> None:
    buckets = BoltzSamplerCore._build_compile_batch_buckets(148, 4)
    assert len(buckets) <= 8


def test_compile_batch_buckets_linear_spacing_and_of3p_parity() -> None:
    from tps_cofolding.backends.of3p.denoiser_accel import (
        _build_compile_batch_buckets as of3p_buckets,
    )

    lin7 = BoltzSamplerCore._build_compile_batch_buckets(148, 7, spacing="linear")
    assert lin7 == (22, 43, 64, 85, 106, 127, 148)
    assert of3p_buckets(148, 7, spacing="linear") == lin7
    assert of3p_buckets(148, 4, spacing="halving") == BoltzSamplerCore._build_compile_batch_buckets(148, 4)
    with pytest.raises(ValueError, match="compile_batch_bucket_spacing"):
        BoltzSamplerCore._build_compile_batch_buckets(148, 4, spacing="bogus")


def test_maybe_pad_denoiser_batch_pads_leading_dim() -> None:
    core = BoltzSamplerCore.__new__(BoltzSamplerCore)
    core.compile_batch_pad = 8
    core._compile_batch_buckets = BoltzSamplerCore._build_compile_batch_buckets(8, 4)
    x = torch.randn(3, 4, 3)
    x_pad, sigma_pad, padded = BoltzSamplerCore._maybe_pad_denoiser_batch(
        core, x, 0.5, 3,
    )
    assert padded == 4
    assert x_pad.shape == (4, 4, 3)
    assert sigma_pad.shape == (4,)
    assert torch.equal(x_pad[:3], x)
    assert torch.count_nonzero(x_pad[3:]) == 0


@pytest.mark.slow
def test_dynamic_hint_collapses_a_round_onto_one_compile() -> None:
    static = _compiles_for(ROUND_BATCH_SIZES, hint=False)
    dynamic = _compiles_for(ROUND_BATCH_SIZES, hint=True)
    assert static > 1, "expected a static compile to recapture on each new batch size"
    assert dynamic == 1


def test_compile_batch_pad_disables_dynamic_hint() -> None:
    core = BoltzSamplerCore.__new__(BoltzSamplerCore)
    core.compile_dynamic_batch = True
    core.compile_batch_pad = 8
    # Mirror __init__: a fixed pad is the static-shape path.
    core.compile_dynamic_batch = bool(True) and core.compile_batch_pad is None
    x = torch.randn(2, 3, 3)
    BoltzSamplerCore._hint_dynamic_batch(core, x)
    assert _dynamic_dims(x) == set()
