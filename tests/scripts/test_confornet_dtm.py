"""d_TM of the ConforNet targets: US-align parsing, the length-symmetric distance, and transfer against it."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.progress_report import confornet_dtm as cd  # noqa: E402

OUT = """\
Name of Structure_1: a.cif:1,A (to be superimposed onto Structure_2)
Name of Structure_2: b.cif:1,A
Length of Structure_1: 443 residues
Length of Structure_2: 461 residues

Aligned length= 259, RMSD=   7.17, Seq_ID=n_identical/n_aligned= 0.147
TM-score= 0.35247 (normalized by length of Structure_1: L=443, d0=7.54)
TM-score= 0.34250 (normalized by length of Structure_2: L=461, d0=7.67)
(You should use TM-score normalized by length of the reference structure)
"""


def _out(tm1: float, tm2: float, aln: int = 300, rmsd: float = 3.0) -> str:
    return OUT.replace("0.35247", f"{tm1:.5f}").replace("0.34250", f"{tm2:.5f}").replace("259", str(aln)).replace("7.17", f"{rmsd:.2f}")


def test_parse_usalign_maps_each_normalisation_to_its_structure():
    got = cd.parse_usalign(OUT)
    assert got["tm_by_target"] == 0.35247 and got["tm_by_ref"] == 0.34250  # Structure_1 = target, Structure_2 = PF0708
    assert (got["len_target"], got["len_ref"], got["aligned_length"], got["rmsd"]) == (443, 461, 259, 7.17)
    assert got["usalign_seq_id"] == 0.147
    with pytest.raises(ValueError):
        cd.parse_usalign("no alignment here")


def _models(root: Path, targets: dict[str, int]) -> None:
    for t, n in targets.items():
        for s in range(n):
            p = cd.vanilla_model(root, t, s)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("")


def test_compute_dtm_with_a_mocked_usalign(tmp_path):
    _models(tmp_path, {"PF0708": 3, "OCC_13226": 3, "ptsG": 2})
    table = {("PF0708", 0): (1.0, 1.0), ("PF0708", 1): (0.98, 0.98), ("PF0708", 2): (0.96, 0.96),
             ("OCC_13226", 0): (0.90, 0.92), ("OCC_13226", 1): (0.88, 0.90), ("OCC_13226", 2): (0.86, 0.88),
             ("ptsG", 0): (0.36, 0.34), ("ptsG", 1): (0.30, 0.28)}
    calls = []

    def runner(target: Path, ref: Path) -> str:
        assert ref == cd.vanilla_model(tmp_path, "PF0708")
        name = target.name.split("_seed_")[0]
        seed = int(target.name.split("_seed_")[1].split("_")[0])
        calls.append((name, seed))
        return _out(*table[(name, seed)])

    got = cd.compute_dtm(tmp_path, runner, targets=("PF0708", "OCC_13226", "ptsG"), n_seeds=3)
    assert got["PF0708"]["d_tm"] == 0.0
    assert got["ptsG"]["tm_by_target"] == 0.36 and got["ptsG"]["tm_by_ref"] == 0.34
    assert got["ptsG"]["d_tm"] == pytest.approx(1 - 0.35)
    assert got["ptsG"]["d_tm_by_ref"] == pytest.approx(0.66)
    assert got["ptsG"]["d_tm_seeds"]["seeds"] == [0, 1]  # seed 2 has no model
    assert got["ptsG"]["d_tm_seeds"]["mean"] == pytest.approx(np.mean([0.65, 0.71]))
    assert got["OCC_13226"]["seq_identity"] == 0.961 and got["ptsG"]["fold"].startswith("PTS")
    assert calls.count(("ptsG", 0)) == 1  # the canonical pair is not aligned twice


def test_compute_dtm_fails_without_the_reference(tmp_path):
    _models(tmp_path, {"ptsG": 1})
    with pytest.raises(FileNotFoundError, match="PF0708"):
        cd.compute_dtm(tmp_path, lambda t, r: OUT, targets=("ptsG",))


def _helix_pdb(path: Path, n: int, shift: np.ndarray, rot: np.ndarray, noise: float = 0.0) -> None:
    rng = np.random.default_rng(n)
    k = np.arange(n)
    xyz = np.stack([2.3 * np.cos(k * 100 / 180 * np.pi), 2.3 * np.sin(k * 100 / 180 * np.pi), 1.5 * k], axis=1)
    xyz = xyz @ rot.T + shift + noise * rng.normal(size=xyz.shape)
    lines = [f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
             for i, (x, y, z) in enumerate(xyz)]
    path.write_text("\n".join(lines + ["TER", "END"]) + "\n")


@pytest.mark.skipif(not any(p.is_file() for p in (cd.CODE_ROOT / cd.USALIGN_REL, cd.DEFAULT_REPO_ROOT / cd.USALIGN_REL)),
                    reason="no US-align binary")
def test_real_usalign_on_two_tiny_pdbs(tmp_path):
    c, s = np.cos(0.7), np.sin(0.7)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    ref, tgt = tmp_path / "ref.pdb", tmp_path / "tgt.pdb"
    _helix_pdb(ref, 24, np.zeros(3), np.eye(3))
    _helix_pdb(tgt, 20, np.array([5.0, -3.0, 8.0]), rot)  # the first 20 residues, rigidly moved
    binary = cd.find_usalign()
    got = cd.align(tgt, ref, lambda t, r: cd.run_usalign(binary, t, r))
    assert got["rmsd"] < 0.05 and got["aligned_length"] == 20
    assert got["tm_by_target"] > 0.99  # normalised by the 20-residue target: a perfect match
    assert got["tm_by_ref"] < got["tm_by_target"]  # normalised by the longer reference
    assert got["d_tm"] == pytest.approx(1 - 0.5 * (got["tm_by_ref"] + got["tm_by_target"]))


def _acc() -> dict:
    def tgt(identity, d_iid, f2, rmsd_of, pop):
        return {"identity": identity, "cells": {"iid": {"D": d_iid, "f2": f2}, "opes_metad": {"D": d_iid, "f2": f2}},
                "best": {"state1": {"basin_rmsd": 0.5, "basin": 1}, "state2": {"basin_rmsd": rmsd_of, "basin": 1}},
                "basins": [{"pop": pop}]}

    return {"tau_nm": 0.25, "targets": {"A": tgt(1.0, 0.9, 0.6, 0.15, 0.6), "B": tgt(0.9, 0.7, 0.5, 0.18, 0.5),
                                         "C": tgt(0.5, 0.4, 0.3, 0.22, 0.3), "D": tgt(0.3, 0.1, 0.0, 0.40, 0.9)}}


def test_transfer_decays_with_distance_through_hypothesis_decay():
    acc = _acc()
    dtm = {t: {"d_tm": d, "d_tm_by_ref": d} for t, d in zip("ABCD", (0.0, 0.1, 0.3, 0.6))}
    res = cd.evaluate(dtm, acc)
    f = res["fits"]["D_iid"]["d_tm"]
    assert f["n"] == 4 and f["spearman_rho"] == pytest.approx(-1.0) and f["decay"] is True
    assert res["fits"]["neg_basin_rmsd_OF"]["d_tm"]["decay"] is True  # RMSD grows with distance
    assert res["scores"]["pop_OF_hit"]["D"] == 0.0  # 4.0 Å basin is not within tau of OF
    assert res["fits"]["D_iid"]["d_seq"]["spearman_rho"] == pytest.approx(-1.0)


def test_tied_scores_give_no_decay():
    fit = cd.ladder_fit({"A": 0.0, "B": 0.0, "C": 0.0}, {"A": 0.0, "B": 0.2, "C": 0.5})
    assert np.isnan(fit["spearman_rho"]) and fit["decay"] is False
