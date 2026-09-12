"""Cα-per-residue ``rmsd_to_state`` references, compared against the live Cα.

The reference holds one row per query residue, so the CV selects the live Cα
atoms before comparing. Selecting them out of the backend's own atom list, in
that list's order, reproduces the reference's row order for a single-chain
protein, which is what lets one cache serve both Boltz and OF3p.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.data.membrane_campaign_natives import (
    QUERY_CA_BY_RESIDUE_LAYOUT,
    write_query_aligned_ca_native_pair,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    CA_BY_RESIDUE_REFERENCE_LAYOUTS,
    _coords_and_mask_from_native_npz,
    _load_reference_states,
    _reference_state_atom_indices,
)
from tps_cofolding.physics.bias.cv_registry import build_cv

BACKBONE = ("N", "CA", "C", "O")


def _atom_keys(n_res: int) -> list[tuple[str, int, str]]:
    """One chain of ``n_res`` residues, four backbone atoms each, Cα second."""
    return [
        ("A", res + 1, name) for res in range(n_res) for name in BACKBONE
    ]


class _Session:
    """Minimal stand-in exposing what the atom-key resolver reads."""

    def __init__(self, n_res: int) -> None:
        self.backend_atom_keys = _atom_keys(n_res)
        self.n_atoms = len(self.backend_atom_keys)


def _ca_pdb(path: Path, coords: np.ndarray) -> None:
    lines = [
        f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C\n"
        for i, (x, y, z) in enumerate(coords)
    ]
    path.write_text("".join(lines) + "END\n", encoding="utf-8")


def _helix(n_res: int) -> np.ndarray:
    """A non-degenerate Cα trace at roughly the 3.8 Å backbone spacing."""
    t = np.arange(n_res, dtype=np.float64)
    return np.stack(
        [3.8 * t, 2.0 * np.sin(0.5 * t), 2.0 * np.cos(0.5 * t)], axis=1,
    )


def _hinge_bent(trace: np.ndarray, *, angle: float) -> np.ndarray:
    """Rotate the C-terminal half about the midpoint, as a domain motion does.

    A rigid superposition cannot absorb a hinge motion, so the two states stay
    far apart under Kabsch RMSD. A globally deformed trace would not: phase
    shifting the helix leaves the states nearly superimposable, which makes for
    a fixture that cannot tell a working CV from a broken one.
    """
    hinge = len(trace) // 2
    pivot = trace[hinge]
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rot = np.array(
        [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]],
    )
    out = trace.copy()
    out[hinge:] = (trace[hinge:] - pivot) @ rot.T + pivot
    return out


def _write_pair(tmp_path: Path, n_res: int, *, drop: tuple[int, ...] = ()) -> dict:
    """Write a native pair, optionally omitting residues from state2's PDB."""
    state1 = tmp_path / "s1.pdb"
    state2 = tmp_path / "s2.pdb"
    _ca_pdb(state1, _helix(n_res))
    kept = [i for i in range(n_res) if i not in drop]
    _ca_pdb(state2, _hinge_bent(_helix(n_res), angle=0.6)[kept])
    return write_query_aligned_ca_native_pair(
        query_seq="A" * n_res,
        state1_pdb=state1,
        state2_pdb=state2,
        cache_dir=tmp_path / "cache",
        stem_prefix="toy",
        state1_pdb_id="S1_A",
        state2_pdb_id="S2_A",
        state1_chain="A",
        state2_chain="A",
    )


def test_natives_are_written_one_row_per_query_residue(tmp_path: Path) -> None:
    """Width is the query length, not the shared-residue count."""
    n_res = 12
    out = _write_pair(tmp_path, n_res)
    for path in out.values():
        coords, _mask, source = _coords_and_mask_from_native_npz(path)
        assert coords.shape == (n_res, 3)
        assert source == QUERY_CA_BY_RESIDUE_LAYOUT
    assert QUERY_CA_BY_RESIDUE_LAYOUT in CA_BY_RESIDUE_REFERENCE_LAYOUTS


def test_unshared_residues_are_masked_and_zeroed_in_both_states(
    tmp_path: Path,
) -> None:
    """A residue only one structure resolves must not leak into either cache.

    Compacting used to remove such rows; keeping them means an unmasked consumer
    could otherwise read a real coordinate from state1 against a zero in state2.
    """
    out = _write_pair(tmp_path, 12, drop=(3, 4))
    masks = {}
    for state, path in out.items():
        coords, mask, _source = _coords_and_mask_from_native_npz(path)
        assert mask is not None
        masks[state] = mask
        assert not coords[~mask.numpy()].any()
    assert torch.equal(masks["state1"], masks["state2"])
    # The two dropped residues shift the query alignment, so assert on the count
    # of masked-off rows rather than on which indices they are.
    assert int(masks["state1"].sum()) == 10


def test_self_rmsd_is_zero_and_cross_rmsd_is_not(tmp_path: Path) -> None:
    """The CV against a live structure built from the reference's own Cα.

    This is the check the previous acceptance was missing: it drives the CV with
    a full-atom live layout rather than comparing one reference to another.
    """
    # Long enough that the hinge separates the states by ~4 Å of Cα RMSD, the
    # same order as the 5.36 Å between PF0708's inward- and outward-open states.
    n_res = 24
    out = _write_pair(tmp_path, n_res)
    campaign = {
        "study": {
            "reference_states": {
                "state1": {"native_x1_npz": str(out["state1"])},
                "state2": {"native_x1_npz": str(out["state2"])},
            },
        },
    }
    states, sources = _load_reference_states(
        campaign, ["rmsd_to_state1", "rmsd_to_state2"],
    )
    session = _Session(n_res)
    select = _reference_state_atom_indices(
        states, sources, session=session, campaign_cfg=campaign,
    )
    assert select is not None
    assert select.tolist() == [4 * i + 1 for i in range(n_res)]

    # A live all-atom structure whose Cα rows are exactly state1's reference.
    live = torch.zeros((len(session.backend_atom_keys), 3), dtype=torch.float64)
    live[select] = states["state1"][0]

    kwargs = {"reference_states": states, "reference_state_atom_indices": select}
    to_state1 = build_cv("rmsd_to_state1", **kwargs)
    to_state2 = build_cv("rmsd_to_state2", **kwargs)
    assert float(to_state1(live)) == pytest.approx(0.0, abs=1e-6)
    assert float(to_state2(live)) > 3.0


def test_a_reference_width_that_misses_the_live_ca_count_is_rejected(
    tmp_path: Path,
) -> None:
    """A cache built against a different sequence must not be silently accepted."""
    out = _write_pair(tmp_path, 12)
    campaign = {
        "study": {
            "reference_states": {
                "state1": {"native_x1_npz": str(out["state1"])},
                "state2": {"native_x1_npz": str(out["state2"])},
            },
        },
    }
    states, sources = _load_reference_states(
        campaign, ["rmsd_to_state1", "rmsd_to_state2"],
    )
    with pytest.raises(ValueError, match="Cα atoms but the"):
        _reference_state_atom_indices(
            states, sources, session=_Session(9), campaign_cfg=campaign,
        )


def test_mixed_reference_layouts_are_rejected(tmp_path: Path) -> None:
    """Two states on different layouts are not on a common footing."""
    out = _write_pair(tmp_path, 12)
    states, sources = _load_reference_states(
        {
            "study": {
                "reference_states": {
                    "state1": {"native_x1_npz": str(out["state1"])},
                    "state2": {"native_x1_npz": str(out["state2"])},
                },
            },
        },
        ["rmsd_to_state1", "rmsd_to_state2"],
    )
    sources["state2"] = "rcsb_heavy_aligned"
    with pytest.raises(ValueError, match="share a layout"):
        _reference_state_atom_indices(
            states, sources, session=_Session(12), campaign_cfg={},
        )


def test_a_non_ca_layout_asks_for_no_selection(tmp_path: Path) -> None:
    """The heavy-atom caches keep going down the padding path untouched."""
    out = _write_pair(tmp_path, 12)
    states, sources = _load_reference_states(
        {
            "study": {
                "reference_states": {
                    "state1": {"native_x1_npz": str(out["state1"])},
                    "state2": {"native_x1_npz": str(out["state2"])},
                },
            },
        },
        ["rmsd_to_state1", "rmsd_to_state2"],
    )
    flat = dict.fromkeys(sources, "rcsb_heavy_aligned")
    assert (
        _reference_state_atom_indices(
            states, flat, session=_Session(12), campaign_cfg={},
        )
        is None
    )
