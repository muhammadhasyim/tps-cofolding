"""``rmsd_to_state`` references must live in the sampler's own atom layout.

The CV is an index-aligned Kabsch RMSD: ``kabsch_rmsd_aligned_torch`` compares
mobile atom ``i`` against reference atom ``i`` for every unmasked ``i``, with no
atom-key remapping anywhere in the path. So a reference is only usable if row
``i`` names the same atom the sampler puts at row ``i``.

A reference compacted to a subset of atoms breaks that and cannot be repaired by
widening it, because ``_pad_reference_state`` writes a narrower reference into
the leading rows -- right for a backend that appends padding after its real
atoms, wrong for a compacted subset. Both are narrower than the live width, so
the width alone cannot tell them apart; only the recorded layout can. The check
therefore lives in the loader, where the layout is read, so it fires on a
``--dry-run`` too rather than waiting for a session to exist.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.studies._kernel_build import (
    CA_BY_RESIDUE_REFERENCE_LAYOUTS,
    COMPACTED_REFERENCE_LAYOUTS,
    _coords_and_mask_from_native_npz,
    _load_reference_states,
    _pad_reference_state,
)

CV_NAMES = ("rmsd_to_state1", "rmsd_to_state2")


def _ref(n: int) -> torch.Tensor:
    """A reference with distinct, non-zero rows so masks stay meaningful."""
    return torch.arange(1, n * 3 + 1, dtype=torch.float64).reshape(n, 3)


def _write_native(path: Path, *, n: int, source: str) -> Path:
    """Write a native x1 cache with ``n`` atoms and the given ``x1_source``."""
    rng = np.random.default_rng(0)
    np.savez(
        path,
        x1=rng.normal(size=(1, n, 3)).astype(np.float32) * 10.0,
        atom_mask=np.ones((1, n), dtype=np.float32),
        cache_version="v1",
        x1_source=source,
        pdb_id="1abc",
        target_name=path.stem,
        h_provenance="n",
    )
    return path


def _campaign(tmp_path: Path, *, n: int, source: str) -> dict:
    """A campaign whose two reference states point at freshly written caches."""
    states = {}
    for state in ("state1", "state2"):
        path = _write_native(tmp_path / f"probe_{state}_native_x1.npz", n=n, source=source)
        states[state] = {"native_x1_npz": str(path)}
    return {"study": {"reference_states": states}}


def test_full_layout_reference_loads(tmp_path: Path) -> None:
    """A layout the sampler reproduces is accepted and its source reported."""
    campaign = _campaign(tmp_path, n=64, source="rcsb_heavy_aligned")
    states, sources = _load_reference_states(campaign, CV_NAMES)
    assert set(states) == {"state1", "state2"}
    assert states["state1"][0].shape == (64, 3)
    assert sources == {"state1": "rcsb_heavy_aligned", "state2": "rcsb_heavy_aligned"}


@pytest.mark.parametrize("source", sorted(COMPACTED_REFERENCE_LAYOUTS))
def test_compacted_reference_is_refused_at_load(tmp_path: Path, source: str) -> None:
    """The core guard, and it does not need a session to fire.

    ``query_aligned_ca`` drops every residue the two reference structures do not
    share and then closes the gaps, so its row ``i`` is an arbitrary residue's
    Cα. Against an all-atom live layout that lines Cα positions up with backbone
    and side-chain atoms of the opening residues, which still yields a finite
    RMSD and is therefore silent.
    """
    campaign = _campaign(tmp_path, n=431, source=source)
    with pytest.raises(ValueError) as excinfo:
        _load_reference_states(campaign, CV_NAMES)
    message = str(excinfo.value)
    assert source in message
    assert "431" in message
    assert "rmsd_to_state" in message


def test_a_reference_with_no_recorded_layout_still_loads(tmp_path: Path) -> None:
    """Only known-compacted layouts are refused, so older caches keep working."""
    campaign = _campaign(tmp_path, n=32, source="")
    states, sources = _load_reference_states(campaign, CV_NAMES)
    assert states["state1"][0].shape == (32, 3)
    assert sources["state1"] == ""


def test_reference_wider_than_the_live_layout_names_the_state() -> None:
    """Refusing is already covered elsewhere; this pins the state in the message."""
    with pytest.raises(ValueError, match="'state1'.*exceeds"):
        _pad_reference_state(_ref(9), None, 4, state="state1")


def test_native_npz_reader_reports_the_recorded_layout(tmp_path: Path) -> None:
    """The reader has to surface ``x1_source``, or the guard has nothing to read."""
    path = _write_native(
        tmp_path / "probe_state1_native_x1.npz", n=4, source="query_aligned_ca",
    )
    _coords, _mask, source = _coords_and_mask_from_native_npz(path)
    assert source == "query_aligned_ca"


def test_shipped_confornet_ablation_natives_are_indexed_by_query_residue() -> None:
    """Track the real caches: none of the six may carry a compacted layout.

    These six shipped ``query_aligned_ca`` -- the shared-Cα intersection, whose
    row order encodes neither the query's numbering nor any sampler's atom order.
    They now ship one row per query residue instead, which a sampler can
    reproduce by selecting its own Cα atoms. Both states must agree on the mask,
    and rows outside it must be zeroed in both, so a consumer cannot read a
    coordinate that only one state resolves.
    """
    cache = Path("cache/bm_targets/confornets")
    if not cache.is_dir():
        pytest.skip(f"native cache not present: {cache}")
    ablation = ("PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG")
    observed = {}
    for target in ablation:
        paths = [cache / f"{target}_state{i}_native_x1.npz" for i in (1, 2)]
        if not all(path.is_file() for path in paths):
            pytest.skip(f"native cache not built for {target}")
        loaded = [_coords_and_mask_from_native_npz(path) for path in paths]
        observed[target] = {source for _c, _m, source in loaded}
        widths = {int(coords.shape[0]) for coords, _m, _s in loaded}
        assert len(widths) == 1, (target, widths)
        masks = [mask for _c, mask, _s in loaded]
        assert all(mask is not None for mask in masks), target
        assert torch.equal(masks[0], masks[1]), target
        for coords, mask, _s in loaded:
            assert not coords[~mask.numpy()].any(), target
    flat = {source for sources in observed.values() for source in sources}
    assert not flat & COMPACTED_REFERENCE_LAYOUTS, observed
    assert flat <= CA_BY_RESIDUE_REFERENCE_LAYOUTS, observed
