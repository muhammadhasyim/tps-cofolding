"""``reproduce/prepare/native_refs.py`` rebuilds the reference coordinates the campaigns read.

The fast tests check the pieces on small inputs. The rebuild tests need the fetched data (prepared structures under
``boltz_prep/`` and the released references under ``bm_targets/`` of ``reproduce/data``, or of the folder in
``TPS_REPRODUCE_DATA``) and the crystal files in ``TPS_PREPARE_CRYSTALS`` (1EXM.pdb, 1HA3.pdb, 2SRC.pdb, 1Y57.pdb,
1TUI.cif, 1A9U.cif, 1KV2.cif, 7XLP.cif from RCSB); they are skipped without them. Every rebuilt reference must
equal the released one in its keys, provenance, atom mask and coordinates.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("TPS_REPRODUCE_DATA") or ROOT / "reproduce" / "data")
CRYSTALS = Path(os.environ["TPS_PREPARE_CRYSTALS"]) if os.environ.get("TPS_PREPARE_CRYSTALS") else None

nr = pytest.importorskip("reproduce.prepare.native_refs")


def _prep(group: str, stem: str) -> Path:
    return DATA / "boltz_prep" / group / f"boltz_prep_{stem}" / "processed" / "structures" / f"{stem}.npz"


def _need(*paths: Path) -> None:
    if CRYSTALS is None or not CRYSTALS.is_dir():
        pytest.skip("set TPS_PREPARE_CRYSTALS to a folder of the RCSB crystal files")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        pytest.skip(f"fetched data absent: {missing}")


def _same_reference(built: Path, released: Path) -> None:
    a, b = np.load(released), np.load(built)
    assert a.files == b.files
    for key in a.files:
        if a[key].dtype.kind in "US":
            assert str(a[key]) == str(b[key]), key
    np.testing.assert_array_equal(a["atom_mask"], b["atom_mask"])
    np.testing.assert_array_equal(a["x1"], b["x1"])


def test_ranges_merge_consecutive_residues():
    assert nr.ranges([5, 1, 2, 3, 7, 8]) == [[1, 3], [5, 5], [7, 8]]


def test_nearest_mean_is_blind_to_rigid_motion():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(40, 3)) * 5
    frames = base + rng.normal(size=(9, 40, 3)) * np.linspace(0.1, 1.0, 9)[:, None, None]
    expected = nr.nearest_mean(frames, np.arange(40))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    moved = frames.copy()
    moved[1:] = frames[1:] @ q.T + 3.0
    assert nr.nearest_mean(moved, np.arange(40)) == expected
    assert expected == 0


def test_gemmi_alignment_maps_through_a_gap():
    pytest.importorskip("gemmi")
    mapping = nr._gemmi_alignment("ACDEFGHIKL", "ACDEWFGHIKL")
    assert mapping[0] == 1 and mapping[9] == 11


@pytest.mark.slow
@pytest.mark.parametrize("target,stem", [("cryptic", "eftu_cryptic"), ("kinase", "src_dfg")])
def test_pilot_references_rebuild(tmp_path, target, stem):
    prep = _prep("pilot", stem)
    names = list(nr.PILOT[target])
    _need(prep, *(DATA / "bm_targets" / "pilot" / f"{n}_native_x1.npz" for n in names))
    for path in nr.build_pilot(target, prep, CRYSTALS, tmp_path):
        _same_reference(path, DATA / "bm_targets" / "pilot" / path.name)


@pytest.mark.slow
def test_eftu_gdp_form_and_frame_rebuild(tmp_path):
    prep, ref = _prep("pilot", "eftu_cryptic"), DATA / "bm_targets" / "pilot"
    _need(prep, ref / "cryptic_apo_native_x1.npz", ref / "cryptic_gdp_form_native_x1.npz")
    npz, frame = nr.build_eftu_gdp(prep, ref / "cryptic_apo_native_x1.npz", CRYSTALS, tmp_path)
    _same_reference(npz, ref / npz.name)
    assert frame.read_text() == '{"align": [[211, 403]], "measure": [[1, 210]]}'


@pytest.mark.slow
def test_p38_dfg_references_rebuild(tmp_path):
    prep, ref = _prep("twosite", "p38_apo"), DATA / "bm_targets" / "twosite"
    _need(prep, ref / "p38_lipid_open_native_x1.npz", ref / "p38_dfg_in_native_x1.npz", ref / "p38_dfg_out_native_x1.npz")
    *npzs, frame = nr.build_p38_dfg(prep, ref / "p38_lipid_open_native_x1.npz", CRYSTALS, tmp_path)
    for path in npzs:
        _same_reference(path, ref / path.name)
    if (ref / frame.name).is_file():
        assert frame.read_bytes() == (ref / frame.name).read_bytes()


@pytest.mark.slow
def test_mek1_bound_heavy_reference_rebuilds(tmp_path):
    prep, ref = _prep("hero", "mek1_fzc_7xlp"), DATA / "bm_targets" / "hero" / "mek1_fzc_7xlp_bound_heavy_native_x1.npz"
    _need(prep, ref)
    (path,) = nr.build_mek1(prep, CRYSTALS, tmp_path)
    _same_reference(path, ref)
