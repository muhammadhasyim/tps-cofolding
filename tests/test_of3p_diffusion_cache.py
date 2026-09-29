"""The per-trunk OF3p diffusion cache must reproduce DiffusionModule.forward.

:class:`~tps_cofolding.backends.of3p.diffusion_cache.CachedOF3pDiffusion`
re-implements the call-by-call half of OpenFold3's ``DiffusionModule.forward``
around biases it computed once. The only way that stays honest is a direct
comparison against the real module, on a small randomly initialised one so it
runs on CPU. Three layouts are compared:

* the pre-fix call (trunk tensors and batch expanded to every walker);
* the width-1 call (OpenFold3's own sampler layout);
* the cached module.

Weights are perturbed away from their AdaLN-zero initialisation so every
branch of the network contributes to the output.
"""

from __future__ import annotations

import copy

import pytest
import torch

pytest.importorskip("openfold3")

from openfold3.core.model.structure.diffusion_module import (  # noqa: E402
    DiffusionModule,
)
from openfold3.projects.of3_all_atom.config.model_config import (  # noqa: E402
    model_config,
)

from tps_cofolding.backends.of3p.diffusion_cache import (  # noqa: E402
    CachedOF3pDiffusion,
)
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning  # noqa: E402
from tps_cofolding.backends.of3p.trunk import (  # noqa: E402
    diffusion_conditioning_kwargs,
    widened_diffusion_conditioning_kwargs,
)

N_TOKENS = 11
N_WALKERS = 5


def _rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got - ref).abs().max() / ref.abs().max())


def _u(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(1, 1, *x.shape)


@pytest.fixture(scope="module")
def setup() -> tuple[DiffusionModule, OF3pConditioning]:
    torch.manual_seed(0)
    cfg = copy.deepcopy(model_config.architecture.diffusion_module)
    cfg.diffusion_transformer.no_blocks = 3
    cfg.diffusion_conditioning.tune_chunk_size = False
    dm = DiffusionModule(cfg).eval()
    with torch.no_grad():
        for p in dm.parameters():
            p.add_(0.05 * torch.randn_like(p))

    atoms = torch.randint(4, 12, (N_TOKENS,))
    n_atoms = int(atoms.sum())
    a2t = torch.repeat_interleave(torch.arange(N_TOKENS), atoms)
    batch = {
        "residue_index": _u(torch.arange(N_TOKENS)),
        "token_index": _u(torch.arange(N_TOKENS)),
        "asym_id": _u(torch.zeros(N_TOKENS, dtype=torch.long)),
        "entity_id": _u(torch.zeros(N_TOKENS, dtype=torch.long)),
        "sym_id": _u(torch.zeros(N_TOKENS, dtype=torch.long)),
        "token_mask": _u(torch.ones(N_TOKENS)),
        "num_atoms_per_token": _u(atoms.int()),
        "atom_to_token_index": _u(a2t),
        "atom_mask": _u(torch.ones(n_atoms)),
        "ref_pos": _u(torch.randn(n_atoms, 3)),
        "ref_charge": _u(torch.zeros(n_atoms)),
        "ref_mask": _u(torch.ones(n_atoms)),
        "ref_element": _u(
            torch.nn.functional.one_hot(torch.randint(0, 119, (n_atoms,)), 119).float(),
        ),
        "ref_atom_name_chars": _u(
            torch.nn.functional.one_hot(torch.randint(0, 64, (n_atoms, 4)), 64).float(),
        ),
        "ref_space_uid": _u(a2t.clone()),
    }
    cond = OF3pConditioning(
        batch=batch,
        s_inputs=torch.randn(1, 1, N_TOKENS, 449),
        s=torch.randn(1, 1, N_TOKENS, 384),
        z=torch.randn(1, 1, N_TOKENS, N_TOKENS, 128),
        n_atoms=n_atoms,
    )
    return dm, cond


def _inputs(cond: OF3pConditioning) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return 10.0 * torch.randn(1, N_WALKERS, cond.n_atoms, 3, generator=generator)


@pytest.mark.parametrize(
    "t",
    [
        torch.full((1, 1), 7.3),
        torch.tensor([[0.5, 2.0, 7.3, 40.0, 150.0]]),
    ],
    ids=["shared_sigma", "per_walker_sigma"],
)
def test_cached_and_width1_match_the_widened_reference(setup, t: torch.Tensor) -> None:
    dm, cond = setup
    x = _inputs(cond)
    with torch.no_grad():
        ref = dm(
            xl_noisy=x,
            t=t.expand(1, N_WALKERS),
            use_conditioning=True,
            _mask_trans=True,
            use_high_precision_attention=True,
            **widened_diffusion_conditioning_kwargs(cond, N_WALKERS),
        )
        width1 = dm(
            xl_noisy=x,
            t=t,
            use_conditioning=True,
            _mask_trans=True,
            use_high_precision_attention=True,
            **diffusion_conditioning_kwargs(cond),
        )
        cached = CachedOF3pDiffusion(dm, cond)(
            xl_noisy=x, t=t, use_high_precision_attention=True,
        )
    assert cached.shape == ref.shape == width1.shape
    # Width 1 only changes GEMM shapes: float32 rounding, no more.
    assert _rel(width1, ref) < 1e-5
    # The cache reuses the width-1 tensors verbatim.
    assert _rel(cached, width1) < 1e-6
    assert _rel(cached, ref) < 1e-5


def test_a_walker_does_not_depend_on_its_batch_mates(setup) -> None:
    """iid and TPS calls batch walkers differently; outputs must not care."""
    dm, cond = setup
    cached = CachedOF3pDiffusion(dm, cond)
    x = _inputs(cond)
    t = torch.full((1, 1), 3.1)
    with torch.no_grad():
        full = cached(xl_noisy=x, t=t, use_high_precision_attention=True)
        alone = cached(xl_noisy=x[:, 2:3], t=t, use_high_precision_attention=True)
    assert _rel(alone[:, 0], full[:, 2]) < 1e-5


def test_cache_refuses_a_conditioning_it_was_not_built_from(setup) -> None:
    dm, cond = setup
    cached = CachedOF3pDiffusion(dm, cond)
    assert cached.matches(cond)
    assert cached.matches(copy.copy(cond))  # same tensors, new wrapper
    perturbed = copy.copy(cond)
    perturbed.batch = copy.deepcopy(cond.batch)  # what _clone_session does
    assert not cached.matches(perturbed)
    perturbed = copy.copy(cond)
    perturbed.z = cond.z.clone()
    assert not cached.matches(perturbed)


def test_cache_rejects_widened_conditioning(setup) -> None:
    dm, cond = setup
    wide = copy.copy(cond)
    wide.z = cond.z.expand(-1, 3, *cond.z.shape[2:])
    with pytest.raises(ValueError, match="sample width 1"):
        CachedOF3pDiffusion(dm, wide)


def test_cache_is_built_in_full_float32(setup) -> None:
    """TF32 at call time must not leak into the once-per-trunk biases."""
    dm, cond = setup
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        CachedOF3pDiffusion(dm, cond)
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(previous)
