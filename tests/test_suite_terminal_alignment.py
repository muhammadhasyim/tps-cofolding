"""``align_terminal_coords_for_scoring`` must not reconcile unrelated layouts.

It reshapes terminal coordinates to the reference width by slicing or zero-filling
the leading rows, which is only meaningful when the wider side is the narrower one
plus trailing window padding. The ``rmsd_to_*`` CVs downstream compare row ``i``
against row ``i``, so any other width pair silently scores different atoms against
each other.
"""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.backends.boltz.all_atom_batch import ATOMS_PER_WINDOW
from tps_cofolding.evaluation.suite.basins import align_terminal_coords_for_scoring


def _coords(n: int) -> np.ndarray:
    return np.arange(n * 3, dtype=np.float64).reshape(n, 3)


def test_matching_widths_pass_through() -> None:
    terminal = _coords(64)[None]
    out = align_terminal_coords_for_scoring(terminal, {"state1": _coords(64)})
    assert np.array_equal(out, terminal)


def test_window_padded_terminal_is_truncated() -> None:
    n_ref = ATOMS_PER_WINDOW * 3 - 5
    n_term = ATOMS_PER_WINDOW * 3
    out = align_terminal_coords_for_scoring(
        _coords(n_term)[None], {"state1": _coords(n_ref)},
    )
    assert out.shape == (1, n_ref, 3)
    assert np.array_equal(out[0], _coords(n_term)[:n_ref])


def test_window_padded_reference_takes_a_padded_terminal() -> None:
    n_term = ATOMS_PER_WINDOW * 2 - 3
    n_ref = ATOMS_PER_WINDOW * 2
    out = align_terminal_coords_for_scoring(
        _coords(n_term)[None], {"state1": _coords(n_ref)},
    )
    assert out.shape == (1, n_ref, 3)
    assert np.array_equal(out[0, :n_term], _coords(n_term))
    assert not out[0, n_term:].any()


def test_unrelated_widths_are_refused() -> None:
    """The real case: a 431-row Cα reference against a 3460-atom terminal."""
    with pytest.raises(ValueError) as excinfo:
        align_terminal_coords_for_scoring(
            _coords(3460)[None], {"state1": _coords(431)},
        )
    message = str(excinfo.value)
    assert "3460" in message
    assert "431" in message
    assert "rmsd_to_" in message


def test_no_references_passes_through() -> None:
    terminal = _coords(9)[None]
    assert np.array_equal(align_terminal_coords_for_scoring(terminal, {}), terminal)
