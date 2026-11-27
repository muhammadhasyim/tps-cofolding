"""The ported landscape analysis reproduces what the original analysis scripts produce.

``tests/analysis/reference/landscapes/`` holds what the original scripts wrote for two targets (computed once with
the research code, which is not part of this repository; these tests do not need it):

``synthetic``
    a made-up target with three methods whose cells are rebuilt here from a seed (``landscape_cases.py``): the
    pooled surface with both layers and the precedence of independent draws, every method's own reading, the
    consensus across methods on both scales and their merge;
``rnp_8cjg_uv3``
    one complex of the paper with its real cell (model output: similarity score, ligand RMSD, log-weights and
    rounds of 6,451 samples), the smallest of the three sampled by one method: both scales and their merge for a
    target with one cell.

For three more targets (chignolin with its five cells, and the two other complexes) only digests are stored; their
tests run where the cell files are (``LANDSCAPE_CELLS`` names the folder) and are skipped elsewhere.

Tolerances. Masks, labels, indices, counts and every string (reasons carry rounded numbers) must be equal. The
same random stream is consumed, so surfaces, heights and positions must agree to ``RTOL = 1e-10`` relative
(``ATOL = 1e-12`` where the value is zero); on the machine that wrote the references they are equal to the last
bit, which is what the digest tests demand.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from tests.analysis import landscape_cases as cases
from tps_cofolding.analysis import Consensus, Reading
from tps_cofolding_paper.landscapes import (
    analyze_cells,
    analyze_target,
    paper_targets,
    read_cell_file,
    stored_consensus,
)
from tps_cofolding_paper.settings import PaperPaths

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).parent / "reference" / "landscapes"
RTOL, ATOL = 1e-10, 1e-12
#: the first draws of the made-up target, so that a change of the generator is seen as such
PINNED_XY = [[1.9243781566619873, 2.73130202293396], [2.4980926513671875, 2.0408599376678467]]
PINNED_LW = [0.5092978150680731, 0.6126394067294023, -1.2429995102050428]


def reference(tag: str) -> tuple[dict, dict[str, np.ndarray]]:
    J = json.loads((REFERENCE / f"{tag}.json").read_text())
    arrays = {}
    if (REFERENCE / f"{tag}.npz").is_file():
        with np.load(REFERENCE / f"{tag}.npz") as z:
            arrays = {k: z[k] for k in z.files}
    return J, arrays


def chain(name: str, cells):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return analyze_cells(name, cells, log=lambda msg: None)


def check_surface(name: str, surface, arrays: dict[str, np.ndarray], info: dict) -> None:
    got = surface.to_arrays()
    assert set(got) == set(info["sha256"]), name
    keep, got_info = cases.surface_digest(got)
    for key, value in keep.items():
        ref = arrays[f"{name}/{key}"]
        if key in ("sup", "iid_ok", "labels"):
            assert np.array_equal(value, ref), (name, key)  # masks and labels: every bin
        else:
            assert value.shape == ref.shape and np.array_equal(np.isfinite(value), np.isfinite(ref)), (name, key)
            assert np.allclose(value, ref, rtol=RTOL, atol=ATOL, equal_nan=True), (name, key)
    assert got_info["finite"] == info["finite"], name  # the same bins carry a value
    for key, total in info["sum"].items():
        assert got_info["sum"][key] == pytest.approx(total, rel=1e-9, abs=1e-9), (name, key)


def check_chain(products, tag: str) -> None:
    J, arrays = reference(tag)
    assert set(products.documents) == set(J["documents"])
    for name, ref in J["documents"].items():
        got = json.loads(json.dumps(products.documents[name].to_dict(), default=float))
        assert cases.same_document(ref, got, rtol=RTOL) == [], name
        check_surface(name, products.surfaces[name], arrays, J["surfaces"][name])


def test_the_made_up_cells_are_those_of_the_reference():
    arrays = cases.synthetic_arrays()
    assert {m: len(a["lw"]) for m, a in arrays.items()} == {"iid": 60000, "opes_metad": 36000, "opes_explore": 36000}
    assert arrays["iid"]["xy"].dtype == np.float32
    assert np.allclose(arrays["iid"]["xy"][:2], PINNED_XY, rtol=1e-6)
    assert np.allclose(arrays["opes_explore"]["lw"][:3], PINNED_LW, rtol=1e-9)
    assert [c.method for c in cases.synthetic_cells()] == ["iid", "opes_explore", "opes_metad"]


def test_synthetic_target_from_cells_to_the_merged_document():
    products = chain(cases.SYNTHETIC_TARGET, cases.synthetic_cells())
    check_chain(products, cases.SYNTHETIC_TARGET)
    # what the made-up target was built to exercise is in the reference
    J, _ = reference(cases.SYNTHETIC_TARGET)
    pooled = J["documents"]["synthetic_pooled"]
    assert {s["layer"] for s in pooled["states"]} == {"iid-supported", "biased only"}
    assert pooled["excluded_bins_by_method"]["opes_explore"] > pooled["excluded_bins_by_method"]["opes_metad"] > 0
    assert J["documents"]["synthetic"]["core_view"] is None  # several cells: the full scale stands alone


@pytest.fixture(scope="module")
def rnp(tmp_path_factory):
    """The chain of the paper package for one complex, from its cell file to products written to disk."""
    root = tmp_path_factory.mktemp("rnp")
    loc = PaperPaths(runs=root / "runs", analysis=root / "analysis", reproduce=ROOT / "reproduce")
    target = paper_targets(loc.reproduce)["rnp_8cjg"]
    (c,) = target.cells
    loc.cell_dir.mkdir(parents=True)
    with np.load(REFERENCE / f"{c.stored_target}__{c.stored_method}.cell.npz") as z:
        np.savez(loc.cell_file(c.stored_target, c.stored_method), **{k: z[k] for k in z.files})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return loc, target, analyze_target(target, loc, log=lambda msg: None)


def test_one_complex_of_the_paper_from_its_cell_to_the_merged_document(rnp):
    _loc, target, products = rnp
    check_chain(products, target.stored_name)
    merged = products.merged
    assert merged.core_view is not None and {s.scale for s in merged.states} <= {"core", "full"}


def test_products_are_written_and_read_back(rnp):
    loc, target, products = rnp
    for name, doc in products.documents.items():
        stored = json.loads(loc.document(name).read_text())
        cls = Reading if "settings" in stored else Consensus
        assert isinstance(doc, cls)
        assert cases.same_document(stored, cls.from_dict(stored).to_dict()) == []  # the typed form loses nothing
        assert cases.same_document(stored, json.loads(json.dumps(doc.to_dict(), default=float))) == []
        with np.load(loc.surface(name)) as z:
            assert np.array_equal(z["F"], products.surfaces[name].F, equal_nan=True)
    # the half of the chain after the readings, from the stored files alone
    cell = read_cell_file(loc.cell_file(target.stored_name, "composite_metad"), "composite_metad")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        again = stored_consensus(target.stored_name, loc, [cell.xy])
    for name, doc in again.items():
        assert cases.same_document(products.documents[name].to_dict(), doc.to_dict()) == [], name


def test_reference_documents_round_trip_through_their_typed_form():
    for tag in (cases.SYNTHETIC_TARGET, "rnp_8cjg_uv3"):
        for name, doc in reference(tag)[0]["documents"].items():
            cls = Reading if "settings" in doc else Consensus
            record = cls.from_dict(doc)
            assert not record.extras, name  # every key of today's documents is a named entry
            assert cases.same_document(doc, record.to_dict()) == [], name


@pytest.mark.parametrize("stored_name", ["chignolin", "rnp_8a3a_kyr", "rnp_8c3u_t9c"])
def test_real_cells_give_the_documents_of_the_original(stored_name):
    """Bit for bit, where the cell files are: digests of every document and of every array of every surface."""
    folder = os.environ.get("LANDSCAPE_CELLS")
    if not folder or not (REFERENCE / f"{stored_name}.json").is_file():
        pytest.skip("set LANDSCAPE_CELLS to the folder of cell files")
    files = sorted(p for p in Path(folder).glob(f"{stored_name}__*.npz")
                   if not p.with_name(p.stem + "_nofreeze.npz").exists())
    if not files:
        pytest.skip(f"no cell files of {stored_name} in {folder}")
    products = chain(stored_name, [read_cell_file(p, p.stem.split("__", 1)[1]) for p in files])
    J, _ = reference(stored_name)
    assert set(products.documents) == set(J["digests"])
    for name, digest in J["digests"].items():
        got = json.loads(json.dumps(products.documents[name].to_dict(), default=float))
        assert cases.canonical_digest(got) == digest, name
        _keep, info = cases.surface_digest(products.surfaces[name].to_arrays())
        assert info["sha256"] == J["surfaces"][name]["sha256"], name
