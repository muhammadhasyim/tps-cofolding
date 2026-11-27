"""Where the files a campaign names are looked for (``tps_cofolding.campaign.files``)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from tps_cofolding.campaign import files


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """An explicit root, a working directory and a campaign folder, each holding its own ``ref.npz``."""
    out = {}
    for name in ("root", "cwd", "campaign"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "ref.npz").write_text(name)
        out[name] = folder
    (out["campaign"] / "c.yaml").write_text("name: c\n")
    monkeypatch.chdir(out["cwd"])
    return out


def test_order_is_root_then_working_directory_then_campaign_folder(places: dict[str, Path]) -> None:
    campaign = places["campaign"] / "c.yaml"
    assert files.search_dirs(root=places["root"], campaign_file=campaign) == [
        places["root"], places["cwd"], places["campaign"],
    ]
    found = files.existing_path("ref.npz", key="study.x", root=places["root"], campaign_file=campaign)
    assert found.read_text() == "root"
    (places["root"] / "ref.npz").unlink()
    assert files.existing_path("ref.npz", key="study.x", root=places["root"], campaign_file=campaign).read_text() == "cwd"
    (places["cwd"] / "ref.npz").unlink()
    found = files.existing_path("ref.npz", key="study.x", root=places["root"], campaign_file=campaign)
    assert found.read_text() == "campaign"


def test_without_a_root_the_working_directory_comes_first(places: dict[str, Path]) -> None:
    assert files.existing_path("ref.npz", key="k", campaign_file=places["campaign"] / "c.yaml").read_text() == "cwd"
    assert files.search_dirs() == [places["cwd"]]


def test_a_missing_input_names_the_key_and_every_place_tried(places: dict[str, Path]) -> None:
    with pytest.raises(FileNotFoundError) as err:
        files.existing_path(
            "nowhere/x.pdb", key="study.holo_structure", root=places["root"],
            campaign_file=places["campaign"] / "c.yaml",
        )
    message = str(err.value)
    assert message.startswith("study.holo_structure: 'nowhere/x.pdb'")
    for name in ("root", "cwd", "campaign"):
        assert str(places[name] / "nowhere" / "x.pdb") in message


def test_an_absolute_path_is_taken_as_it_is(places: dict[str, Path], tmp_path: Path) -> None:
    target = places["campaign"] / "ref.npz"
    assert files.existing_path(target, key="k", root=places["root"]) == target
    with pytest.raises(FileNotFoundError) as err:
        files.existing_path(tmp_path / "gone.npz", key="k", root=places["root"])
    assert str(places["root"]) not in str(err.value)  # one place tried: the path itself
    assert files.output_path(tmp_path / "out", root=places["root"]) == tmp_path / "out"


def test_a_folder_is_an_input_too(places: dict[str, Path]) -> None:
    (places["root"] / "prep").mkdir()
    assert files.existing_path("prep", key="system.boltz_prep_dir", root=places["root"]) == places["root"] / "prep"


def test_outputs_go_under_the_root_else_under_the_working_directory(places: dict[str, Path]) -> None:
    assert files.output_path("runs/a", root=places["root"]) == places["root"] / "runs" / "a"
    assert files.output_path("runs/a") == places["cwd"] / "runs" / "a"
    assert not (places["cwd"] / "runs").exists()  # nothing is created


def test_candidate_path_reads_where_it_exists_and_writes_like_an_output(places: dict[str, Path]) -> None:
    campaign = places["campaign"] / "c.yaml"
    (places["campaign"] / "cache").mkdir()
    assert files.candidate_path("cache", root=places["root"], campaign_file=campaign) == places["campaign"] / "cache"
    assert files.candidate_path("new_cache", root=places["root"], campaign_file=campaign) == places["root"] / "new_cache"
    assert files.candidate_path("new_cache", campaign_file=campaign) == places["cwd"] / "new_cache"


def test_use_states_root_and_campaign_for_a_block_and_inner_blocks_inherit(places: dict[str, Path]) -> None:
    campaign = places["campaign"] / "c.yaml"
    assert files.search_dirs() == [places["cwd"]]
    with files.use(root=places["root"], campaign_file=campaign):
        assert files.existing_path("ref.npz", key="k").read_text() == "root"
        with files.use():  # an entry point called without a root keeps the caller's
            assert files.search_dirs() == [places["root"], places["cwd"], places["campaign"]]
        with files.use(root=places["campaign"]):
            assert files.existing_path("ref.npz", key="k").read_text() == "campaign"
        assert files.output_path("o") == places["root"] / "o"
        # an argument wins over the block
        assert files.existing_path("ref.npz", key="k", root=places["cwd"]).read_text() == "cwd"
    assert files.search_dirs() == [places["cwd"]]


def test_relative_root_is_fixed_when_stated(places: dict[str, Path], tmp_path: Path) -> None:
    os.chdir(tmp_path)
    with files.use(root="root"):
        os.chdir(places["cwd"])
        assert files.existing_path("ref.npz", key="k").read_text() == "root"


def test_the_module_does_not_know_where_the_package_is() -> None:
    text = Path(files.__file__).read_text()
    assert "__file__" not in text
