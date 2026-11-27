"""load_topo must reject Boltz-1 Structure NPZs that break StructureV2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.io.boltz_npz_export import load_topo


def test_load_topo_rejects_boltz1_connections_npz(tmp_path: Path) -> None:
    pytest.importorskip("mashumaro")
    pytest.importorskip("rdkit")
    npz = tmp_path / "boltz1.npz"
    np.savez(
        npz,
        atoms=np.zeros(1, dtype=[("name", "U4")]),
        bonds=np.zeros(0),
        residues=np.zeros(0),
        chains=np.zeros(0),
        connections=np.zeros(0),
        interfaces=np.zeros(0),
        mask=np.ones(1, dtype=bool),
    )
    with pytest.raises(TypeError, match="Boltz-1 Structure"):
        load_topo(npz)
