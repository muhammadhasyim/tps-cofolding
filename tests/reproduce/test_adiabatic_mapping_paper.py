"""The paper's adiabatic-mapping package: its settings object, its table of systems, and one run end to end.

``tps_cofolding_paper`` lives under ``reproduce/paper_analysis`` and is not installed with the package, so its
folder is put on the path here. Tests that need the paper's data run only when ``TPS_PAPER_ANALYSIS`` points at
the analysis products; the end-to-end run needs OpenMM and builds its own small inputs from the reference files of
the tests.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "reproduce" / "paper_analysis"
if str(PAPER) not in sys.path:
    sys.path.insert(0, str(PAPER))

pytestmark = pytest.mark.skipif(not (PAPER / "tps_cofolding_paper").is_dir(), reason="the paper package is not in this tree")

from tps_cofolding_paper.settings import MissingPaperData, PaperPaths  # noqa: E402

FF_REF = ROOT / "tests" / "forcefields" / "reference"
AM_REF = ROOT / "tests" / "adiabatic_mapping" / "reference"


# ---- the boundary between the package and the paper ---------------------------------------------------------------


def test_the_package_knows_nothing_of_the_paper():
    pattern = re.compile(r"tps_cofolding_paper|^\s*(?:from|import)\s+scripts\b", re.M)
    for folder in ("forcefields", "adiabatic_mapping"):
        for f in (ROOT / "src" / "tps_cofolding" / folder).glob("*.py"):
            assert not pattern.search(f.read_text()), f


def test_no_module_finds_data_by_its_own_location():
    """Only the settings module may look at where the checkout is."""
    found = [f.name for f in (PAPER / "tps_cofolding_paper").rglob("*.py") if "__file__" in f.read_text()]
    assert found == ["settings.py"]
    for folder in ("forcefields", "adiabatic_mapping"):
        for f in (ROOT / "src" / "tps_cofolding" / folder).glob("*.py"):
            text = f.read_text()
            assert "__file__" not in text and "Path.home()" not in text and "expanduser" not in text, f


# ---- settings --------------------------------------------------------------------------------------------------------


def test_defaults_point_into_the_checkout():
    paths = PaperPaths()
    assert paths.forcefields == ROOT / "reproduce" / "inputs" / "forcefields"
    assert paths.data == ROOT / "reproduce" / "data"
    assert paths.campaigns == ROOT / "reproduce" / "campaigns"
    assert paths.reproduce == ROOT / "reproduce" and (paths.reproduce / "index.yaml").is_file()
    assert (paths.eftu_forcefield_dir / "phe_trna_ester.xml").is_file()
    assert paths.xtal_ref("x", "reference.npz") == ROOT / "reproduce" / "data" / "xtal_refs" / "x" / "reference.npz"
    assert paths.analysis is None and paths.runs is None and paths.boltz_mols is None
    assert paths.pool("matrix_cells", "chignolin") == []  # no sampler outputs: no pool


def test_a_missing_root_says_how_to_set_it():
    with pytest.raises(MissingPaperData, match="TPS_PAPER_ANALYSIS"):
        _ = PaperPaths().landscape_dir
    with pytest.raises(MissingPaperData, match="TPS_PAPER_RUNS"):
        PaperPaths().cell_structures("matrix_cells", "chignolin")


def test_fields_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("TPS_PAPER_ANALYSIS", str(tmp_path / "products"))
    monkeypatch.setenv("TPS_PAPER_EFTU_PLANES", "planes_v2")
    monkeypatch.setenv("TPS_PAPER_BOLTZ_MOLS", str(tmp_path / "mols"))
    paths = PaperPaths.from_env(output="drags")
    assert paths.eftu_plane_dir == tmp_path / "products" / "planes_v2"
    assert paths.output_dir == tmp_path / "products" / "drags"
    assert paths.boltz_mols == tmp_path / "mols"
    assert paths.with_(output=str(tmp_path / "elsewhere")).output_dir == tmp_path / "elsewhere"  # a name may be absolute
    assert hash(paths) == hash(PaperPaths.from_env(output="drags"))  # usable as a cache key and in a job description


def test_structures_named_by_an_old_path_are_found(tmp_path):
    analysis = tmp_path / "analysis"
    (analysis / "eftu_complexes" / "structures").mkdir(parents=True)
    (analysis / "landscape_states" / "structures").mkdir(parents=True)
    a = analysis / "eftu_complexes" / "structures" / "gdp-couple_S1.cif"
    b = analysis / "landscape_states" / "structures" / "mek1_S2.cif"
    a.write_text("data_a\n")
    b.write_text("data_b\n")
    paths = PaperPaths(analysis=analysis)
    assert paths.find_structure(a) == a
    assert paths.find_structure("/somewhere/else/outputs/analysis/landscape_states/structures/mek1_S2.cif") == b  # by its tail
    assert paths.find_structure("/somewhere/else/eftu_complexes_dated/structures/gdp-couple_S1.cif") == a  # by its name
    missing = Path("/somewhere/else/none.cif")
    assert paths.find_structure(missing) == missing


# ---- systems ---------------------------------------------------------------------------------------------------------


def test_table_of_systems():
    from tps_cofolding_paper.adiabatic_mapping import systems

    names = set(systems.SYSTEMS)
    assert len(names) == 20
    assert {"chignolin", "mek1", "src", "p38_apo", "p38_sb2_gg5", "eftu_apo", "eftu_ternary", "rnp_8cjg_uv3"} <= names
    walks = systems.landscape_walks(PaperPaths(analysis=Path("products")))
    assert set(walks) <= names and names - set(walks) == {"src", "eftu_gdp_open4_rev"}
    assert set(systems.EFTU_HISTIDINE_VARIANTS.values()) == {"HID", "HIE"} and len(systems.EFTU_HISTIDINE_VARIANTS) == 12


def test_force_field_inputs_of_the_paper():
    from tps_cofolding_paper.adiabatic_mapping import systems

    inputs = systems.amber_inputs(PaperPaths(boltz_mols=Path("mols")))
    assert inputs.parameter_cache.is_file() and inputs.rna_5p_monophosphate.is_file() and inputs.phe_trna_ester.is_file()
    assert inputs.ligand_templates == Path("mols") and inputs.histidine_variants is None


def landscape_document(folder: Path, name: str, path: np.ndarray, split: int) -> None:
    """A landscape document with two edges, 1 -> 2 and 2 -> M, that join into ``path``."""
    doc = {"x": [0.0, 12.0], "y": [0.0, 12.0], "nb": 120,
           "edges": [{"from": 1, "to": 2, "string_xy": path[: split + 1].tolist(), "F": list(range(split + 1))},
                     {"from": 2, "to": "M", "string_xy": path[split:].tolist(), "F": [float(split), None][: len(path) - split]}]}
    (folder / f"{name}.json").write_text(json.dumps(doc))


def test_strings_are_joined_edge_by_edge(tmp_path):
    from tps_cofolding_paper.adiabatic_mapping import systems

    path = np.array([[0.0, 0.0], [1.0, 0.5], [2.0, 1.0], [3.0, 3.0]])
    landscape_document(tmp_path, "toy", path, split=2)
    doc = tmp_path / "toy.json"
    np.testing.assert_array_equal(systems.string_of(doc, [(1, 2), (2, "M")]), path)
    np.testing.assert_array_equal(systems.walk(doc, [(1, 2), (2, "M")]), path)
    np.testing.assert_array_equal(systems.walk(doc, [(2, "M", False), (1, 2, False)]), path[::-1])  # walked backwards
    assert systems.walk_raw(doc, [(1, 2), (2, "M")]) == [0, 1, 2, None]  # a missing landscape value stays missing


@pytest.fixture()
def chignolin_products(tmp_path) -> PaperPaths:
    """Analysis products for chignolin made from the reference files of the tests: state 1 of the model and the
    first four points of its string."""
    ls = tmp_path / "analysis" / "landscape_states"
    (ls / "structures").mkdir(parents=True)
    (ls / "structures" / "chignolin_S1.cif").write_bytes((FF_REF / "chignolin_S1.cif").read_bytes())
    ref = json.loads((AM_REF / "amber_chignolin_drag.json").read_text())
    landscape_document(ls, "chignolin_mis", np.array(ref["path"]), split=2)
    return PaperPaths(analysis=tmp_path / "analysis")


def test_chignolin_system_from_its_products(chignolin_products):
    pytest.importorskip("gemmi")
    pytest.importorskip("torch")
    from tps_cofolding_paper.adiabatic_mapping import systems

    S = systems.build("chignolin", chignolin_products)
    assert S.name == "chignolin" and len(S.atoms) == 76 and S.path.shape == (4, 2) and S.ligand is None
    assert S.backends == ("amaro", "amber") and S.amber_options == {} and S.histidines is None
    s, jac = S.cv(S.medoid)
    np.testing.assert_allclose(s, [6.3630, 2.7603], atol=1e-4)  # Asp3 N-Gly7 O and Asp3 N-Thr8 O in state 1 (Å)
    assert jac.shape == (2, 76, 3)
    assert [r[0] for r in S.refs] == ["chignolin_S1"]
    assert S.model_landscape is not None and np.isnan(S.model_landscape[-1]) and S.model_landscape[1] == 1.0
    assert systems.starts(S, 1, chignolin_products)[0] is S.medoid


def test_drivers_answer_help():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(PAPER)]))
    for driver in ("run", "run_exact", "direct_relax", "report", "discrepancy", "overview"):
        done = subprocess.run([sys.executable, "-m", f"tps_cofolding_paper.adiabatic_mapping.{driver}", "--help"],
                              capture_output=True, text=True, env=env, timeout=600)
        assert done.returncode == 0, done.stderr
        assert "usage:" in done.stdout


def test_chignolin_run_end_to_end(chignolin_products, monkeypatch, capsys):
    """The driver on the first four string points of chignolin, start 0, then its report and the overview: the
    records it stores are those of the reference."""
    pytest.importorskip("openmm")
    pytest.importorskip("gemmi")
    from tps_cofolding_paper.adiabatic_mapping import overview, report, run

    monkeypatch.setenv("TPS_PAPER_ANALYSIS", str(chignolin_products.analysis))
    run.main(["chignolin", "amber", "--replicates", "1", "--workers", "1", "--sweeps", "1"])
    out = chignolin_products.output_dir / "chignolin" / "amber"
    z = np.load(out / "rep0.npz")
    ref = json.loads((AM_REF / "amber_chignolin_drag.json").read_text())
    np.testing.assert_allclose(z["u"], ref["records"]["u"], atol=5e-3)
    np.testing.assert_allclose(z["s"], ref["records"]["s"], atol=2e-3)
    np.testing.assert_allclose(z["rmsd_model"], ref["records"]["rmsd_start"], atol=0.02)  # the only reference is the start
    meta = json.loads((out / "meta.json").read_text())
    assert meta["runs"][0]["n_atoms"] == 138 and meta["runs"][0]["not_converged"] == 0 and meta["k"] == 200.0
    # a second call keeps what is on disk
    run.main(["chignolin", "amber", "--replicates", "1", "--workers", "1", "--sweeps", "1"])
    assert "kept [0] from an earlier run" in capsys.readouterr().out

    res = report.summary("chignolin", "amber", chignolin_products)
    assert res["n_drags"] == 1 and res["n_points"] == 4 and res["dropped"] == []
    assert res["marks"]["m"]["index"] == 3  # a mark beyond the end of a shortened path is its last point
    assert res["reliability"]["not_converged_points"] == 0 and res["reliability"]["max_cv_violation"] <= 0.01
    assert res["energy_out_median"][0] == pytest.approx(0.0, abs=0.02)

    # the overview places the marks of the full string (state 2 is its point 59) on the points of the drag; for
    # this four-point string the marks are set to its own points
    from dataclasses import replace

    from tps_cofolding_paper.adiabatic_mapping import systems

    full = systems.SYSTEMS["chignolin"]
    monkeypatch.setitem(systems.SYSTEMS, "chignolin", lambda paths: replace(full(paths), marks={"1": 0, "2": 2, "m": 3}))
    data = overview.collect(["chignolin", "mek1"], chignolin_products)
    assert "error" in data["mek1"]  # its inputs are not there
    amber = data["chignolin"]["backends"]["amber"]
    assert amber["status"] == "done" and amber["n_usable"] == 1 and data["chignolin"]["backends"]["amaro"] == {"status": "not run"}
    np.testing.assert_allclose(amber["median_within"], np.array(z["ref_u"]) - z["ref_u"][0], atol=1e-3)
    assert amber["at_marks"]["2"][0] == pytest.approx(z["ref_u"][2] - z["ref_u"][0], abs=0.01)
    assert "Chignolin | ff14SB/GAFF, implicit solvent | 1 (dropped 0)" in overview.table(data)


# ---- the paper's own data (only where they are available) ---------------------------------------------------------

needs_products = pytest.mark.skipif(not os.environ.get("TPS_PAPER_ANALYSIS"), reason="TPS_PAPER_ANALYSIS is not set")


@needs_products
def test_chignolin_string_of_the_paper_starts_with_the_reference_points():
    pytest.importorskip("gemmi")
    from tps_cofolding_paper.adiabatic_mapping import systems

    S = systems.build("chignolin", PaperPaths.from_env())
    ref = json.loads((AM_REF / "amber_chignolin_drag.json").read_text())
    assert S.path.shape == (119, 2) and S.marks == {"1": 0, "2": 59, "m": 118}
    np.testing.assert_allclose(S.path[:4], ref["path"], atol=1e-12)
    assert len(S.model_landscape) == 119


@needs_products
def test_mek1_with_its_ligand_matches_the_reference():
    """MAP2K1 with FZC: GAFF 2.11 and AM1-BCC charges computed at the model's geometry (needs AmberTools on PATH
    and the Boltz ligand templates)."""
    pytest.importorskip("openmm")
    pytest.importorskip("openmmforcefields")
    import shutil

    paths = PaperPaths.from_env()
    if paths.boltz_mols is None or shutil.which("antechamber") is None:
        pytest.skip("needs TPS_PAPER_BOLTZ_MOLS and antechamber on PATH")
    from tps_cofolding_paper.adiabatic_mapping import systems

    ref = json.loads((FF_REF / "amber_mek1.json").read_text())
    S = systems.build("mek1", paths)
    ef = systems.energy_function(S, "amber", S.medoid, paths)
    assert len(ef.x0) == ref["n_atoms"] and ef.ligand_in_force_field
    assert ef.heavy[:12].tolist() == ref["heavy_map_first"] and (ef.heavy >= 0).all()
    u, g = ef.energy_grad(ef.x0)
    assert u == pytest.approx(ref["energy"], rel=1e-6)
    assert np.linalg.norm(g) == pytest.approx(ref["grad_norm"], rel=1e-6)


def test_a_structure_named_by_a_plane_document_is_read_from_the_plane_folder_first(tmp_path):
    """Files of the same name exist in the folder of the EF-Tu planes and, as an older generation, in
    ``eftu_structures``; a document's structure is the one beside the planes."""
    from tps_cofolding_paper.settings import PaperPaths

    paths = PaperPaths(analysis=tmp_path)
    for folder, text in ((paths.eftu_plane_dir / "structures", "planes"), (paths.eftu_structure_dir, "older")):
        folder.mkdir(parents=True)
        (folder / "aurodox-antibiotic_S1.cif").write_text(text)
    found = paths.find_structure("/elsewhere/eftu_expanded_20261101/structures/aurodox-antibiotic_S1.cif")
    assert found.read_text() == "planes"
