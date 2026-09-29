"""Sample-axis layout of the OF3p diffusion-module call.

``_prepare_diffusion_batch`` builds the batch with a size-1 sample axis, which
is OpenFold3's own inference layout. The diffusion module concatenates the
trunk conditioning with features it recomputes from that batch
(``relpos_complex`` reads ``residue_index``, ``asym_id`` and ``entity_id``), and
``torch.cat`` does not broadcast -- so the two must share a sample width:

    RuntimeError: Sizes of tensors must match except in dimension 4.
    Expected size 2 but got size 1 for tensor number 1 in the list.

The sampling path keeps both at width 1 and lets only ``xl_noisy`` carry the
walkers (:func:`diffusion_conditioning_kwargs`). Widening both to ``m`` also
works but made ``DiffusionConditioning`` rebuild the ``N_token^2`` pair
representation ``m`` times per call; that layout survives as
:func:`widened_diffusion_conditioning_kwargs`, the parity probe's reference.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning
from tps_cofolding.backends.of3p.trunk import (
    diffusion_conditioning_kwargs,
    expand_batch_sample_axis,
    widened_diffusion_conditioning_kwargs,
)

N_TOKENS = 5
N_ATOMS = 11
C_S = 7
C_Z = 3


def _batch() -> dict:
    """A stand-in for ``_prepare_diffusion_batch`` output (sample axis = 1)."""
    return {
        # Token-level features that relpos_complex consumes.
        "residue_index": torch.arange(N_TOKENS).reshape(1, 1, N_TOKENS),
        "asym_id": torch.zeros(1, 1, N_TOKENS, dtype=torch.long),
        "entity_id": torch.zeros(1, 1, N_TOKENS, dtype=torch.long),
        "token_index": torch.arange(N_TOKENS).reshape(1, 1, N_TOKENS),
        "sym_id": torch.zeros(1, 1, N_TOKENS, dtype=torch.long),
        "token_mask": torch.ones(1, 1, N_TOKENS),
        "atom_mask": torch.ones(1, 1, N_ATOMS),
        # A reference feature with trailing axes.
        "ref_pos": torch.randn(1, 1, N_ATOMS, 3),
        # Non-tensor entries the loader attaches.
        "atom_array": [object()],
        # Deliberately has no sample axis; OF3 special-cases it too.
        "ref_space_uid_to_perm": torch.zeros(1, 4, dtype=torch.long),
    }


def test_sample_axis_is_widened_to_the_walker_count() -> None:
    expanded = expand_batch_sample_axis(_batch(), 148)
    for key in ("residue_index", "asym_id", "token_mask", "atom_mask", "ref_pos"):
        assert expanded[key].shape[1] == 148, key
    # Only the sample axis moves.
    assert expanded["residue_index"].shape == (1, 148, N_TOKENS)
    assert expanded["ref_pos"].shape == (1, 148, N_ATOMS, 3)


def test_expansion_is_a_view_not_a_copy() -> None:
    """148 walkers x a 3460-atom target would be wasteful as real memory."""
    batch = _batch()
    expanded = expand_batch_sample_axis(batch, 148)
    assert (
        expanded["ref_pos"].untyped_storage().data_ptr()
        == batch["ref_pos"].untyped_storage().data_ptr()
    )


def test_every_walker_sees_identical_conditioning() -> None:
    """The features are per-token, so all walkers must share them exactly."""
    expanded = expand_batch_sample_axis(_batch(), 4)
    residue = expanded["residue_index"]
    for row in range(1, 4):
        torch.testing.assert_close(residue[:, row], residue[:, 0])


def test_multiplicity_one_is_returned_untouched() -> None:
    """The existing single-walker path must not change at all."""
    batch = _batch()
    assert expand_batch_sample_axis(batch, 1) is batch


def test_non_tensor_entries_survive() -> None:
    batch = _batch()
    expanded = expand_batch_sample_axis(batch, 3)
    assert expanded["atom_array"] is batch["atom_array"]


def test_the_perm_feature_is_left_alone() -> None:
    """``ref_space_uid_to_perm`` has no sample axis; widening it corrupts it."""
    batch = _batch()
    expanded = expand_batch_sample_axis(batch, 3)
    assert expanded["ref_space_uid_to_perm"].shape == (1, 4)


def test_a_batch_already_at_the_target_width_is_unchanged() -> None:
    batch = expand_batch_sample_axis(_batch(), 4)
    again = expand_batch_sample_axis(batch, 4)
    assert again["residue_index"].shape == (1, 4, N_TOKENS)


def test_a_narrower_request_is_rejected() -> None:
    """Silently shrinking would drop walkers; that has to be an error."""
    batch = expand_batch_sample_axis(_batch(), 8)
    with pytest.raises(ValueError, match="sample axis"):
        expand_batch_sample_axis(batch, 4)


@pytest.mark.parametrize("multiplicity", [0, -1])
def test_a_nonpositive_multiplicity_is_rejected(multiplicity: int) -> None:
    with pytest.raises(ValueError, match="multiplicity"):
        expand_batch_sample_axis(_batch(), multiplicity)


def test_numpy_entries_are_not_mangled() -> None:
    """Some featurisers leave numpy arrays in the batch."""
    batch = _batch()
    batch["residue_names"] = np.zeros((1, 1, N_TOKENS))
    expanded = expand_batch_sample_axis(batch, 2)
    assert expanded["residue_names"] is batch["residue_names"]


def _conditioning() -> OF3pConditioning:
    return OF3pConditioning(
        batch=_batch(),
        s_inputs=torch.randn(1, 1, N_TOKENS, C_S),
        s=torch.randn(1, 1, N_TOKENS, C_S),
        z=torch.randn(1, 1, N_TOKENS, N_TOKENS, C_Z),
        n_atoms=N_ATOMS,
    )


def _widths(kwargs: dict) -> dict[str, int]:
    widths = {
        key: int(kwargs[key].shape[1])
        for key in ("si_input", "si_trunk", "zij_trunk", "token_mask", "atom_mask")
    }
    widths["batch.residue_index"] = int(kwargs["batch"]["residue_index"].shape[1])
    return widths


def test_sampling_kwargs_keep_every_trunk_tensor_at_width_one() -> None:
    """Only xl_noisy carries walkers; the pair rep is never replicated."""
    cond = _conditioning()
    kwargs = diffusion_conditioning_kwargs(cond)
    assert set(_widths(kwargs).values()) == {1}, _widths(kwargs)
    # Handed through, not copied or re-viewed.
    assert kwargs["zij_trunk"] is cond.z
    assert kwargs["batch"] is cond.batch


@pytest.mark.parametrize("multiplicity", [1, 2, 148])
def test_widened_reference_widens_conditioning_and_batch_together(
    multiplicity: int,
) -> None:
    """The whole failure mode is one being widened without the other."""
    kwargs = widened_diffusion_conditioning_kwargs(_conditioning(), multiplicity)
    assert set(_widths(kwargs).values()) == {multiplicity}, _widths(kwargs)


@pytest.mark.parametrize(
    "build",
    [
        diffusion_conditioning_kwargs,
        lambda cond: widened_diffusion_conditioning_kwargs(cond, 6),
    ],
)
def test_masks_are_the_batch_entries(build) -> None:
    """A mask taken from a differently sized batch would reintroduce the mismatch."""
    kwargs = build(_conditioning())
    assert kwargs["token_mask"] is kwargs["batch"]["token_mask"]
    assert kwargs["atom_mask"] is kwargs["batch"]["atom_mask"]


def test_widened_kwargs_reject_a_nonpositive_multiplicity() -> None:
    with pytest.raises(ValueError, match="multiplicity"):
        widened_diffusion_conditioning_kwargs(_conditioning(), 0)
