"""``reproduce/prepare/sucos_bundles.py`` rebuilds the SuCOS reference bundles of the Runs N' Poses cells.

The first tests need nothing but the tree. The rebuild needs the fetched data (the ``native_live.cif`` of each
system under ``reproduce/data/xtal_refs``, the neighbour tables under ``reproduce/data/rnp_neighbours`` and the
bundles to compare with under ``reproduce/data/sucos_refs``; ``TPS_XTAL_REFS``, ``TPS_RNP_NEIGHBOURS`` and
``TPS_SUCOS_REFS`` point elsewhere) and reads about twenty RCSB entries (``$TPS_SUCOS_CACHE`` when set, else a
temporary folder filled from the RCSB); it takes about a minute and is marked slow. The rebuilt bundles must equal
the released ones byte for byte.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "reproduce" / "campaigns"

pytestmark = pytest.mark.skipif(not (ROOT / "reproduce/prepare/sucos_bundles.py").is_file(),
                                reason="reproduce/prepare is not in this tree")


def _mod():
    return importlib.import_module("reproduce.prepare.sucos_bundles")


@pytest.mark.skipif(not CAMPAIGNS.is_dir(), reason="reproduce/campaigns is not in this tree")
def test_every_bundle_a_campaign_names_is_built_here():
    named = set()
    for path in CAMPAIGNS.glob("*/*.yaml"):
        bundle = ((yaml.safe_load(path.read_text()).get("study") or {}).get("sucos") or {}).get("bundle")
        if bundle:
            named.add(bundle)
    assert named == {f"reproduce/data/sucos_refs/{name}/boltz2.json" for name in _mod().PAPER}


def test_candidates_are_filtered_by_cutoff_and_ranked(tmp_path):
    table = tmp_path / "q.rnp_neighbours.csv"
    table.write_text(
        "target_system,target_release_date,sucos_shape_pocket_qcov\n"
        "a__1__1.A__1.B,2020-01-01,10\n"
        "b__1__1.A__1.B,2024-01-01,90\n"
        "c__1__1.A__1.B,2022-05-31,50\n"
    )
    rows = _mod().rnp_candidates(table, "2023-06-01")
    assert [r["target_system"] for r in rows] == ["c__1__1.A__1.B", "a__1__1.A__1.B"]
    assert _mod().neighbours_path(tmp_path, "q").name == "q.rnp_neighbours.csv"


def test_upgraded_key_order():
    ref = {k: k for k in reversed(_mod().UPGRADED_REFERENCE_KEYS)}
    query = {k: k for k in reversed(_mod().UPGRADED_QUERY_KEYS)}
    out = _mod().in_upgraded_order({"version": 2, "query_ligand": query, "references": [ref]})
    assert list(out["references"][0]) == list(_mod().UPGRADED_REFERENCE_KEYS)
    assert list(out["query_ligand"]) == list(_mod().UPGRADED_QUERY_KEYS)


def _env_dir(name: str, default: Path) -> Path | None:
    path = Path(os.environ.get(name) or default)
    return path if path.is_dir() else None


XTAL_REFS = _env_dir("TPS_XTAL_REFS", ROOT / "reproduce/data/xtal_refs")
NEIGHBOURS = _env_dir("TPS_RNP_NEIGHBOURS", ROOT / "reproduce/data/rnp_neighbours")
SUCOS_REFS = _env_dir("TPS_SUCOS_REFS", ROOT / "reproduce/data/sucos_refs")


@pytest.mark.slow
@pytest.mark.skipif(not (XTAL_REFS and NEIGHBOURS and SUCOS_REFS), reason="the fetched inputs are not here")
def test_paper_bundles_rebuild_byte_for_byte(tmp_path, monkeypatch):
    if not os.environ.get("TPS_SUCOS_CACHE"):
        monkeypatch.setenv("TPS_SUCOS_CACHE", str(tmp_path / "sucos_cache"))
    written = _mod().build_paper(XTAL_REFS, NEIGHBOURS, tmp_path / "out")
    assert len(written) == 3
    for path in written:
        assert path.read_bytes() == (SUCOS_REFS / path.relative_to(tmp_path / "out")).read_bytes(), path
