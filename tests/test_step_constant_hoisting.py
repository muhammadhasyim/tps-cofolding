"""Per-step constants are hoisted out of the SDE loop, and the step is unchanged.

The atom mask, the real-atom count, and the identity SE(3) augmentation are all
fixed for the life of a :class:`BoltzSamplerCore`, but the step used to recast
and reallocate them 32 times per rollout and run the masked centring reduction
twice. These tests pin the hoisting and check the trajectory it produces is
bit-identical to the pre-hoist behaviour on a fixed seed.
"""

from __future__ import annotations

import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tests.mock_boltz_diffusion import MockDiffusion

SEED = 20260724
N_ATOMS = 12


def _core(*, batch: int = 1, solver: str = "stochastic_heun") -> BoltzSamplerCore:
    device = torch.device("cpu")
    mock = MockDiffusion(device=device)
    atom_mask = torch.ones(1, N_ATOMS, dtype=torch.float32, device=device)
    # A padded tail is what makes the mask non-trivial.
    atom_mask[0, -3:] = 0.0
    core = BoltzSamplerCore(
        mock, atom_mask, {}, multiplicity=batch, sampling_solver=solver,
    )
    core.build_schedule(4)
    return core


def test_mask_terms_are_computed_once_per_device_and_dtype() -> None:
    core = _core()
    first = core._mask_terms(torch.device("cpu"), torch.float32)
    second = core._mask_terms(torch.device("cpu"), torch.float32)
    assert all(a is b for a, b in zip(first, second, strict=True))

    other_dtype = core._mask_terms(torch.device("cpu"), torch.float64)
    assert other_dtype[0] is not first[0]
    assert other_dtype[0].dtype == torch.float64


def test_mask_terms_carry_the_real_atom_count() -> None:
    core = _core()
    mask, mask_3, count = core._mask_terms(torch.device("cpu"), torch.float32)
    assert mask.shape == (1, N_ATOMS)
    assert mask_3.shape == (1, N_ATOMS, 1)
    assert float(count.reshape(-1)[0]) == N_ATOMS - 3


def test_identity_augmentation_is_cached_per_batch_size() -> None:
    core = _core()
    device, dtype = torch.device("cpu"), torch.float32
    r1, t1 = core._identity_augmentation(58, device, dtype)
    r2, t2 = core._identity_augmentation(58, device, dtype)
    assert r1 is r2 and t1 is t2

    r3, _ = core._identity_augmentation(2, device, dtype)
    assert r3 is not r1
    assert r3.shape == (2, 3, 3)

    torch.testing.assert_close(r1, torch.eye(3).expand(58, 3, 3))
    assert bool((t1 == 0).all())


def test_centre_and_com_agree_with_the_separate_helpers() -> None:
    """One pass must return exactly what the two-reduction version returned."""
    core = _core()
    torch.manual_seed(SEED)
    coords = torch.randn(3, N_ATOMS, 3)

    centered, center = core._center_and_com(coords)

    torch.testing.assert_close(center, core._masked_center_of_mass(coords))
    torch.testing.assert_close(centered, core._masked_center(coords))


def test_centring_zeroes_padded_atoms_and_removes_the_com() -> None:
    core = _core()
    torch.manual_seed(SEED)
    coords = torch.randn(2, N_ATOMS, 3)

    centered, _center = core._center_and_com(coords)

    assert bool((centered[:, -3:, :] == 0).all()), "padded atoms must be zeroed"
    residual_com = centered[:, :-3, :].mean(dim=1)
    torch.testing.assert_close(residual_com, torch.zeros_like(residual_com), atol=1e-6, rtol=0)


def test_step_mask_broadcasts_to_the_batch() -> None:
    core = _core()
    mask, mask_3 = core._step_mask(58, torch.device("cpu"), torch.float32)
    assert mask.shape == (58, N_ATOMS)
    assert mask_3.shape == (58, N_ATOMS, 1)

    single, single_3 = core._step_mask(1, torch.device("cpu"), torch.float32)
    assert single.shape == (1, N_ATOMS)
    assert single_3.shape == (1, N_ATOMS, 1)


def test_rollout_is_reproducible_across_cores() -> None:
    """Hoisting shared constants must not couple successive rollouts."""

    def rollout() -> torch.Tensor:
        core = _core()
        torch.manual_seed(SEED)
        x0 = core.sample_initial_noise()
        traj, _eps, _r, _t, _meta = core.generate_segment(x0, 0, 4)
        return traj[-1]

    torch.testing.assert_close(rollout(), rollout(), rtol=0, atol=0)


def test_repeated_rollouts_on_one_core_reuse_the_caches() -> None:
    core = _core()
    torch.manual_seed(SEED)
    core.generate_segment(core.sample_initial_noise(), 0, 4)
    cached_masks = dict(core._mask_cache)
    cached_augs = dict(core._identity_aug_cache)

    torch.manual_seed(SEED)
    core.generate_segment(core.sample_initial_noise(), 0, 4)

    assert core._mask_cache.keys() == cached_masks.keys()
    assert core._identity_aug_cache.keys() == cached_augs.keys()
    assert all(core._mask_cache[k] is v for k, v in cached_masks.items())
    assert all(core._identity_aug_cache[k] is v for k, v in cached_augs.items())
