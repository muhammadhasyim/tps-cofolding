"""Tilt direction and drawing rung travel with a path.

A path that loses them on a slice, splice, checkpoint or layout change can no
longer be re-standardized, and pCN would silently refresh stale noise again.
"""

from __future__ import annotations

import numpy as np
import torch

from tps_cofolding.backends.atom_layout import LayoutRemappingKernel
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.loop import (
    _splice_path,
    batched_suffix_for_replica,
    concat_paths_along_batch,
)
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    _path_from_payload,
    _path_payload_from_replica_path,
)

N_ATOMS = 3


def _path(
    n_steps: int, batch: int, *, shift: float = -0.1, tilt: bool = True, seed: int = 0,
) -> TPSPath:
    gen = torch.Generator().manual_seed(seed)
    tags = {}
    if tilt:
        shape = (n_steps,) if batch == 1 else (n_steps, batch)
        tags = {
            "step_tilt_dir": torch.randn(n_steps, batch, N_ATOMS, 3, generator=gen),
            "step_tilt_shift": torch.full(shape, shift, dtype=torch.float64),
            "step_noise_scale": torch.full(shape, 1.0, dtype=torch.float64),
        }
    return TPSPath(
        trajectory=torch.randn(n_steps + 1, batch, N_ATOMS, 3, generator=gen),
        sigmas=torch.linspace(2.0, 0.1, 5)[-(n_steps + 1):],
        step_eps=torch.randn(n_steps, batch, N_ATOMS, 3, generator=gen),
        step_noise_var=torch.full((n_steps,), 0.25, dtype=torch.float64),
        step_aug_identity=True,
        **tags,
    )


def test_splice_keeps_prefix_and_suffix_tilt_fields() -> None:
    prefix = _path(4, 1, shift=-0.1, seed=1)
    suffix = _path(2, 1, shift=-0.3, seed=2)
    out = _splice_path(prefix, suffix, 2)
    assert torch.equal(out.step_tilt_dir[:2], prefix.step_tilt_dir[:2])
    assert torch.equal(out.step_tilt_dir[2:], suffix.step_tilt_dir)
    assert out.step_tilt_shift.tolist() == [-0.1, -0.1, -0.3, -0.3]
    assert out.step_noise_scale.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_splice_marks_steps_without_tilt_fields_as_unknown() -> None:
    old_prefix = _path(4, 1, tilt=False, seed=1)
    suffix = _path(2, 1, shift=-0.3, seed=2)
    out = _splice_path(old_prefix, suffix, 2)
    assert torch.isnan(out.step_tilt_shift[:2]).all()
    assert out.step_tilt_shift[2:].tolist() == [-0.3, -0.3]
    assert float(out.step_tilt_dir[:2].abs().max()) == 0.0

    prefix = _path(4, 1, shift=-0.1, seed=1)
    bare_suffix = _path(2, 1, tilt=False, seed=2)
    out = _splice_path(prefix, bare_suffix, 2)
    assert out.step_tilt_shift[:2].tolist() == [-0.1, -0.1]
    assert torch.isnan(out.step_tilt_shift[2:]).all()


def test_splice_without_any_tilt_fields_stays_bare() -> None:
    out = _splice_path(_path(4, 1, tilt=False), _path(2, 1, tilt=False, seed=2), 2)
    assert out.step_tilt_dir is None
    assert out.step_tilt_shift is None


def test_slicing_one_walker_keeps_its_tilt_fields() -> None:
    batched = _path(4, 3)
    batched = TPSPath(
        **{
            **batched.__dict__,
            "step_tilt_shift": torch.tensor(
                [[-0.1, -0.2, -0.3]] * 4, dtype=torch.float64,
            ),
        },
    )
    one = batched_suffix_for_replica(batched, 1)
    assert torch.equal(one.step_tilt_dir, batched.step_tilt_dir[:, 1:2])
    assert one.step_tilt_shift.tolist() == [-0.2] * 4
    assert one.step_noise_scale.tolist() == [1.0] * 4


def test_concatenating_walkers_keeps_their_tilt_fields() -> None:
    a = _path(4, 1, shift=-0.1, seed=1)
    b = _path(4, 2, shift=-0.3, seed=2)
    out = concat_paths_along_batch([a, b])
    assert out.step_tilt_dir.shape == (4, 3, N_ATOMS, 3)
    assert torch.equal(out.step_tilt_dir[:, :1], a.step_tilt_dir)
    assert out.step_tilt_shift[0].tolist() == [-0.1, -0.3, -0.3]


def test_checkpoint_round_trip_keeps_tilt_fields() -> None:
    path = _path(4, 1, shift=-0.2)
    restored = _path_from_payload(_path_payload_from_replica_path(path))
    assert torch.equal(restored.step_tilt_dir, path.step_tilt_dir)
    assert torch.equal(restored.step_tilt_shift, path.step_tilt_shift)
    assert torch.equal(restored.step_noise_scale, path.step_noise_scale)
    assert restored.step_tilt_dir.dtype == path.step_tilt_dir.dtype


def test_checkpoints_written_before_the_fields_restore_without_them() -> None:
    payload = _path_payload_from_replica_path(_path(4, 1, tilt=False))
    assert "step_tilt_dir" not in payload
    assert _path_from_payload(payload).step_tilt_dir is None


class _Inner:
    device = torch.device("cpu")
    n_steps = 4

    def __init__(self) -> None:
        self.overrides = None

    def generate_path(self, **kwargs):
        del kwargs
        return _path(4, 2)

    def generate_suffix(self, x_k, start_step, **kwargs):
        del x_k, start_step
        self.overrides = kwargs.get("step_eps_override")
        return _path(4, 2)


def test_layout_remap_permutes_the_tilt_direction_with_the_atoms() -> None:
    perm = np.array([2, 0, 1])
    inner = _Inner()
    kernel = LayoutRemappingKernel(inner=inner, permutation=perm)
    native = inner.generate_path()
    remapped = kernel.generate_path()
    assert torch.equal(remapped.step_tilt_dir, native.step_tilt_dir[:, :, perm])
    assert torch.equal(remapped.step_eps, native.step_eps[:, :, perm])
    assert torch.equal(remapped.step_tilt_shift, native.step_tilt_shift)


def test_moving_a_path_moves_every_tensor_it_carries() -> None:
    """The checkpoint writer snapshots paths to the CPU and hands them to a
    thread; a field left behind stays on the device the sampler is using."""
    import dataclasses

    class Moved(torch.Tensor):
        pass

    class Tracked(torch.Tensor):
        """A tensor that marks what ``.to`` returns; there is no second device here."""

        def to(self, *args, **kwargs):
            return self.as_subclass(torch.Tensor).to(*args, **kwargs).as_subclass(Moved)

    def tracked(*shape: int, dtype=torch.float32) -> torch.Tensor:
        return torch.zeros(*shape, dtype=dtype).as_subclass(Tracked)

    n_steps, batch = 4, 2
    per_step = {
        name: tracked(n_steps, batch, dtype=torch.float64)
        for name in (
            "step_logw", "step_score_linear", "step_score_quadratic",
            "step_eps_quadratic", "step_noise_dof", "step_tilt_logw",
            "step_tilt_shift", "step_noise_scale", "step_shell_quadratic", "step_virial",
        )
    }
    path = TPSPath(
        trajectory=tracked(n_steps + 1, batch, N_ATOMS, 3),
        sigmas=torch.linspace(2.0, 0.1, n_steps + 1).as_subclass(Tracked),
        step_eps=tracked(n_steps, batch, N_ATOMS, 3),
        step_noise_var=tracked(n_steps, dtype=torch.float64),
        step_rot=tracked(n_steps, batch, 3, 3),
        step_trans=tracked(n_steps, batch, 1, 3),
        step_tilt_dir=tracked(n_steps, batch, N_ATOMS, 3),
        **per_step,
    )
    moved = path.to("cpu")
    tensors = {
        f.name: getattr(moved, f.name)
        for f in dataclasses.fields(moved)
        if torch.is_tensor(getattr(path, f.name))
    }
    assert len(tensors) == 17
    left_behind = sorted(name for name, t in tensors.items() if not isinstance(t, Moved))
    assert left_behind == []
