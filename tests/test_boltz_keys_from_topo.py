"""Tests for topo NPZ → boltz_atom_keys resolution used by non-Boltz kernels."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tps_cofolding.io.all_atom_topology import boltz_atom_keys_from_topo_npz


def test_boltz_atom_keys_from_topo_npz_reads_atom_keys(tmp_path: Path) -> None:
    keys = [("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C")]
    topo = tmp_path / "topo.npz"
    np.savez(topo, atom_keys=np.array(keys, dtype=object))
    got = boltz_atom_keys_from_topo_npz(topo)
    assert got == keys


def test_boltz_keys_from_campaign_falls_back_to_topo(tmp_path: Path) -> None:
    from tps_cofolding.evaluation.tps.studies import _kernel_build as kb

    keys = [("B", 2, "N"), ("B", 2, "CA")]
    topo = tmp_path / "struct.npz"
    np.savez(topo, atom_keys=np.array(keys, dtype=object))
    campaign = {"study": {"topo_npz": str(topo)}, "system": {}}
    got = kb._boltz_keys_from_campaign(campaign)
    assert got == keys


def test_boltz_keys_from_campaign_prefers_explicit(tmp_path: Path) -> None:
    from tps_cofolding.evaluation.tps.studies import _kernel_build as kb

    topo = tmp_path / "struct.npz"
    np.savez(topo, atom_keys=np.array([("A", 1, "N")], dtype=object))
    explicit = [["Z", 9, "X"]]
    campaign = {
        "study": {"topo_npz": str(topo), "boltz_atom_keys": explicit},
        "system": {},
    }
    got = kb._boltz_keys_from_campaign(campaign)
    assert got == [("Z", 9, "X")]


def test_boltz_keys_from_campaign_none_without_topo() -> None:
    from tps_cofolding.evaluation.tps.studies import _kernel_build as kb

    assert kb._boltz_keys_from_campaign({"study": {}, "system": {}}) is None


def test_boltz_atom_keys_from_topo_npz_structure_v2_arrays(tmp_path: Path) -> None:
    keys = [("A", 1, "N"), ("A", 1, "CA")]
    topo = tmp_path / "struct.npz"
    chains = np.array([("A", 0, 1, 0)], dtype=[("name", "U1"), ("res_idx", "i4"), ("res_num", "i4"), ("atom_idx", "i4")])
    residues = np.array([(0, 0, 2, 0)], dtype=[("res_idx", "i4"), ("atom_idx", "i4"), ("atom_num", "i4"), ("name", "U3")])
    atoms = np.array(
        [("N",), ("CA",)],
        dtype=[("name", "U2")],
    )
    np.savez(topo, atoms=atoms, chains=chains, residues=residues)
    got = boltz_atom_keys_from_topo_npz(topo)
    assert got == keys
