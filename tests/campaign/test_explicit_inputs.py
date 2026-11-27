"""What used to be taken from the author's checkout is now named, and its absence is a clear error."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tps_cofolding.campaign import files


# ---------------------------------------------------------------------------------------- Boltz-2 weights
def test_boltz_cache_is_the_argument_then_the_variable_then_the_boltz_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tps_cofolding.backends.boltz2.cache_dir import boltz_cache_dir

    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path / "from_env"))
    assert boltz_cache_dir(tmp_path / "explicit") == (tmp_path / "explicit").resolve()
    assert boltz_cache_dir() == (tmp_path / "from_env").resolve()
    monkeypatch.delenv("BOLTZ_CACHE")
    monkeypatch.setenv("SCRATCH", str(tmp_path / "scratch"))  # no longer consulted
    assert boltz_cache_dir() == (Path.home() / ".boltz").resolve()


def test_ligand_templates_are_looked_for_where_the_model_was_loaded_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tps_cofolding.io.ligand_h_inventory import _resolve_mol_dirs, resolve_mol_dirs_for_bundle

    for name in ("explicit", "from_env"):
        (tmp_path / name / "mols").mkdir(parents=True)
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path / "from_env"))
    with_cache = SimpleNamespace(processed_dir=None, cache_dir=tmp_path / "explicit")
    assert resolve_mol_dirs_for_bundle(with_cache) == ((tmp_path / "explicit" / "mols").resolve(),)
    without = SimpleNamespace(processed_dir=None)
    assert resolve_mol_dirs_for_bundle(without) == ((tmp_path / "from_env" / "mols").resolve(),)
    assert _resolve_mol_dirs(None) == ((tmp_path / "from_env" / "mols").resolve(),)


# ------------------------------------------------------------------------------------------ campaign files
def _write_x1(path: Path, n: int = 4) -> None:
    from tps_cofolding.io.native_cache import save_x1_cache

    save_x1_cache(torch.arange(n * 3, dtype=torch.float32).reshape(1, n, 3), torch.ones(1, n), path,
                  x1_source="test", target_name=path.stem)


def test_reference_states_are_found_under_the_root_and_a_missing_one_names_its_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tps_cofolding.cvs.reference_states as cvs_reference_states

    release, elsewhere = tmp_path / "release", tmp_path / "elsewhere"
    elsewhere.mkdir()
    _write_x1(release / "refs" / "open_native_x1.npz")
    monkeypatch.chdir(elsewhere)
    campaign = {"study": {"reference_states": {"open": {"native_x1_npz": "refs/open_native_x1.npz"}}}}
    with files.use(root=release):
        states, _ = cvs_reference_states._load_reference_states(campaign, ["rmsd_to_open"])
    assert states["open"][0].shape == (4, 3)
    with pytest.raises(FileNotFoundError) as err:
        cvs_reference_states._load_reference_states(campaign, ["rmsd_to_open"])
    assert "study.reference_states.open.native_x1_npz" in str(err.value)
    assert str(elsewhere / "refs" / "open_native_x1.npz") in str(err.value)

    by_stem = {"study": {"reference_states": {"open": "open"}}}
    with files.use(root=release), pytest.raises(ValueError, match="study.native_cache_dir"):
        cvs_reference_states._load_reference_states(by_stem, ["rmsd_to_open"])
    by_stem["study"]["native_cache_dir"] = "refs"
    with files.use(root=release):
        states, _ = cvs_reference_states._load_reference_states(by_stem, ["rmsd_to_open"])
    assert states["open"][0].shape == (4, 3)


def test_native_reference_needs_the_campaign_to_name_its_folder(tmp_path: Path) -> None:
    import tps_cofolding.cvs.campaign_inputs as cvs_campaign_inputs
    from tps_cofolding.io.native_cache import load_native_coords_angstrom

    with pytest.raises(ValueError, match="study.native_cache_dir"):
        cvs_campaign_inputs._native_cache_dir({"study": {}}, needed_by="the reference structure of 'x'")
    _write_x1(tmp_path / "refs" / "x_native_x1.npz")
    assert load_native_coords_angstrom("x", cache_dir="refs", repo_root=tmp_path).shape == (4, 3)
    with pytest.raises(FileNotFoundError, match="study.native_cache_dir"):
        load_native_coords_angstrom("y", cache_dir="refs", repo_root=tmp_path)


def test_topology_comes_from_the_campaign_keys_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tps_cofolding.cvs.campaign_inputs as cvs_campaign_inputs

    monkeypatch.chdir(tmp_path)
    with files.use(root=tmp_path / "release"):
        named = cvs_campaign_inputs._resolve_topo_npz({"study": {"topo_npz": "prep/x.npz"}})
        derived = cvs_campaign_inputs._resolve_topo_npz(
            {"system": {"boltz_prep_dir": "prep", "boltz_yaml": "inputs/x.yaml"}}
        )
    assert named == tmp_path / "release" / "prep" / "x.npz"
    assert derived == tmp_path / "release" / "prep" / "boltz_prep_x" / "processed" / "structures" / "x.npz"
    # a Boltz input under data/boltz_yamls no longer implies a prepared input under cache/boltz_prep
    with pytest.raises(ValueError, match="study.topo_npz"):
        cvs_campaign_inputs._resolve_topo_npz({"system": {"boltz_yaml": "data/boltz_yamls/pilot/x.yaml"}})


def test_hashed_study_files_are_located_by_the_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    import tps_cofolding.campaign.compatibility as campaign_compatibility

    (tmp_path / "release" / "refs").mkdir(parents=True)
    (tmp_path / "release" / "refs" / "reference.npz").write_bytes(b"crystal")
    monkeypatch.chdir(tmp_path)
    study = {"xtal": {"reference": "refs/reference.npz"}}
    with files.use(root=tmp_path / "release"):
        assert campaign_compatibility._xtal_bias_reference_sha256(["ligand_rmsd_xtal"], study) == hashlib.sha256(b"crystal").hexdigest()
    with pytest.raises(FileNotFoundError, match="study.xtal.reference"):
        campaign_compatibility._xtal_bias_reference_sha256(["ligand_rmsd_xtal"], study)
    assert campaign_compatibility._xtal_bias_reference_sha256(["rg"], study) is None


def test_boltz_input_paths_are_located_by_the_same_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An alignment named in a Boltz input is found beside the input (or under the root) when it is not in the
    working directory; the input goes to Boltz unchanged when the working directory already has it."""
    import yaml

    from tps_cofolding.backends.boltz2.inference import boltz_input_with_located_files

    release = tmp_path / "release"
    (release / "inputs" / "msa").mkdir(parents=True)
    (release / "inputs" / "msa" / "A.a3m").write_text(">query\nGYDPETGTWG\n")
    boltz_yaml = release / "inputs" / "x.yaml"
    boltz_yaml.write_text(yaml.safe_dump({
        "version": 1,
        "sequences": [{"protein": {"id": "A", "sequence": "GYDPETGTWG", "msa": "inputs/msa/A.a3m"}},
                      {"ligand": {"id": "B", "ccd": "MG"}}],
    }))
    work = tmp_path / "prep"

    monkeypatch.chdir(release)  # the paper's layout: started in the folder the paths are relative to
    assert boltz_input_with_located_files(boltz_yaml, work) == boltz_yaml
    assert not work.exists()

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with files.use(root=release):
        located = boltz_input_with_located_files(boltz_yaml, work)
    assert located == work / "located_input" / "x.yaml" and located.name == boltz_yaml.name
    data = yaml.safe_load(located.read_text())
    assert data["sequences"][0]["protein"]["msa"] == str(release / "inputs" / "msa" / "A.a3m")
    assert data["sequences"][1] == {"ligand": {"id": "B", "ccd": "MG"}}

    with pytest.raises(FileNotFoundError, match=r"x\.yaml: sequences\[0\]\.protein\.msa"):
        boltz_input_with_located_files(boltz_yaml, work)  # no root: not in the working directory, not beside the input


# ----------------------------------------------------------------------------- no built-in file locations
def test_holo_structure_has_to_be_named(tmp_path: Path) -> None:
    from tps_cofolding.cvs.reference_checks import _resolve_holo_pdb_for_target

    for target in ("chignolin", "mek1_fzc_7xlp", "1a9u"):
        with pytest.raises(FileNotFoundError, match="study.holo_structure"):
            _resolve_holo_pdb_for_target(target, holo_pdb=None, why="rebuilding the reference coordinates")
    (tmp_path / "1a9u.pdb").write_text("END\n")
    found = _resolve_holo_pdb_for_target("1a9u", holo_pdb="1a9u.pdb", repo_root=tmp_path, why="x")
    assert found == tmp_path / "1a9u.pdb"


def test_amaro_weights_have_to_be_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tps_cofolding.cvs import energy as amaro_energy

    monkeypatch.delenv("TPS_AMARO_CKPT", raising=False)
    with pytest.raises(FileNotFoundError, match="study.amaro.checkpoint"):
        amaro_energy.default_amaro_checkpoint()
    monkeypatch.setenv("TPS_AMARO_CKPT", str(tmp_path / "amaro.ckpt"))
    assert amaro_energy.default_amaro_checkpoint() == tmp_path / "amaro.ckpt"


def test_torchmdnet_is_imported_not_searched_for(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from tps_cofolding.cvs import energy as amaro_energy

    before = list(sys.path)
    monkeypatch.setitem(sys.modules, "torchmdnet", None)  # an import of it now fails
    with pytest.raises(ImportError, match="torchmd-net"):
        amaro_energy._import_torchmdnet()
    assert sys.path == before


def test_ccd_components_file_has_to_be_named() -> None:
    from tps_cofolding.io.allatom import builder

    with pytest.raises(ValueError, match="ccd_cif_path"):
        builder._get_or_load_cache(None, None)


def test_no_module_finds_the_checkout_from_its_own_location() -> None:
    """``__file__`` is used in one place at most: ``doctor`` prints where the package is installed."""
    import tps_cofolding

    src = Path(tps_cofolding.__file__).resolve().parent
    users = sorted(str(p.relative_to(src)) for p in src.rglob("*.py") if "__file__" in p.read_text())
    assert set(users) <= {"cli/doctor.py"}
    assert not (src / "paths.py").exists() and not (src / "config" / "cache_paths.py").exists()
    for name in ("TPS_COFOLDING_REPO_ROOT", "GENAI_TPS_REPO_ROOT", "TPS_COFOLDING_CACHE_ROOT", '"SCRATCH"'):
        assert not [p for p in src.rglob("*.py") if name in p.read_text()], name
