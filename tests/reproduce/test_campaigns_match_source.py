"""The run definitions under ``reproduce/campaigns`` mean what the files they were exported from mean.

When the campaigns were exported from the research code, each source file was parsed, replaces its path strings by placeholders and
stores the SHA-256 of the result in ``reproduce/campaigns/SOURCE_DIGESTS.json``. Here the same digest is computed
from the exported file, whose paths follow this repository's layout:

    reproduce/inputs/boltz/<name>.yaml   the model input              -> {boltz}/<name>.yaml
    reproduce/data/<kind>/...            fetched binaries (not in git) -> {data}/<kind>/...

Equal digests mean equal nested content, value for value, apart from where the paths point. The source is not
needed to run the test.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "reproduce" / "campaigns"
DIGESTS = CAMPAIGNS / "SOURCE_DIGESTS.json"
PLACEHOLDERS = {"reproduce/inputs/boltz/": "{boltz}/", "reproduce/data/": "{data}/"}
EXPECTED = {"matrix": 30, "p38_two_site": 15, "eftu_inputs": 25, "runs_n_poses": 3, "activation": 2}
FETCHED_KINDS = {"boltz_prep", "bm_targets", "xtal_refs", "sucos_refs"}
#: Values changed on purpose after export, mapped back to what the source file holds before the digest is taken.
#: The five p38alpha-SB203580 cells named a 5,664-atom bound reference that the runs re-overlaid at start-up onto
#: the 2,880 live atoms from a deposited structure that is no longer available; they now name that re-overlaid
#: reference (reproduce/prepare/mdd_bound_reference.py, tests/reproduce/test_prepare_mdd_bound.py).
CHANGED_FROM_SOURCE = {
    "reproduce/data/bm_targets/mdd/1a9u_bound_native_x1.npz": "reproduce/data/bm_targets/mdd/1a9u_native_x1.npz",
}

pytestmark = pytest.mark.skipif(not DIGESTS.is_file(), reason="the reproduction inputs are not in this tree")


def _campaign_files() -> list[Path]:
    return sorted(CAMPAIGNS.glob("*/*.yaml"))


def _strings(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)
    elif isinstance(node, str):
        yield node


def _normalised(node):
    if isinstance(node, dict):
        out = {str(key): _normalised(value) for key, value in node.items()}
        # The paper campaigns explicitly pin the historical shooting-move
        # defaults (fixed SE(3) frames, shared shoot index, shoot_p_zero=0)
        # now that the package defaults to the unified SE(3)+x0 pCN move.
        study = out.get("study")
        if isinstance(study, dict):
            if study.get("shoot_p_zero") == 0.0:
                study.pop("shoot_p_zero", None)
            if study.get("independent_shoot_index") is False:
                study.pop("independent_shoot_index", None)
            pcn = study.get("pcn")
            if isinstance(pcn, dict) and pcn.get("augmentation") == "keep":
                pcn.pop("augmentation", None)
        return out
    if isinstance(node, list):
        return [_normalised(value) for value in node]
    if isinstance(node, str):
        node = CHANGED_FROM_SOURCE.get(node, node)
        for prefix, placeholder in PLACEHOLDERS.items():
            if node.startswith(prefix):
                return placeholder + node[len(prefix):]
    return node


def _digest(path: Path) -> str:
    doc = _normalised(yaml.safe_load(path.read_text(encoding="utf-8")))
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _is_path(text: str) -> bool:
    return "/" in text and " " not in text


def test_the_75_run_definitions_are_all_there():
    files = _campaign_files()
    per_case = {case: len(list((CAMPAIGNS / case).glob("*.yaml"))) for case in EXPECTED}
    assert per_case == EXPECTED
    assert len(files) == 75
    assert sorted(p.name for p in CAMPAIGNS.iterdir() if p.is_dir()) == sorted(EXPECTED)
    names = [p.name for p in files]
    assert len(set(names)) == len(names), "a run definition's file name is its identity"
    recorded = json.loads(DIGESTS.read_text(encoding="utf-8"))
    assert recorded["exported"] == PLACEHOLDERS
    assert sorted(recorded["files"]) == [str(p.relative_to(CAMPAIGNS)) for p in files]


@pytest.mark.parametrize("path", _campaign_files(), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_exported_file_parses_to_the_content_of_its_source(path: Path):
    recorded = json.loads(DIGESTS.read_text(encoding="utf-8"))["files"]
    assert _digest(path) == recorded[str(path.relative_to(CAMPAIGNS))]


@pytest.mark.parametrize("path", _campaign_files(), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_paths_follow_the_layout_and_the_inputs_exist(path: Path):
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert doc["study"].get("model_id", "boltz2") == "boltz2"

    paths = [s for s in _strings(doc) if _is_path(s)]
    boltz_yaml = doc["system"]["boltz_yaml"]
    assert boltz_yaml in paths
    for text in paths:
        assert not text.startswith("/"), text
        assert text.startswith(("reproduce/inputs/", "reproduce/data/")), text
        if text.startswith("reproduce/inputs/"):
            assert (ROOT / text).is_file(), f"{text} is named by {path.name} and is not in the tree"
        else:
            assert text.split("/")[2] in FETCHED_KINDS, text
    assert Path(boltz_yaml).parent == Path("reproduce/inputs/boltz")

    model_input = yaml.safe_load((ROOT / boltz_yaml).read_text(encoding="utf-8"))
    alignments = [chain["protein"]["msa"] for chain in model_input["sequences"]
                  if "protein" in chain and "msa" in chain["protein"]]
    for alignment in alignments:
        assert alignment.startswith("reproduce/inputs/msa/"), alignment
        assert (ROOT / alignment).is_file(), f"{alignment} is named by {boltz_yaml} and is not in the tree"
    if not alignments:  # no alignment named: the run must have asked the alignment server
        assert doc["system"].get("use_msa_server") is True


def test_every_model_input_is_used_and_names_no_other_location():
    used = {yaml.safe_load(p.read_text(encoding="utf-8"))["system"]["boltz_yaml"] for p in _campaign_files()}
    shipped = {str(p.relative_to(ROOT)) for p in (ROOT / "reproduce" / "inputs" / "boltz").glob("*.yaml")}
    assert used == shipped
    for name in sorted(shipped):
        for text in _strings(yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))):
            if _is_path(text):
                assert text.startswith("reproduce/inputs/msa/"), f"{name}: {text}"


def test_index_and_cell_lists_name_every_run_definition_once():
    index = yaml.safe_load((ROOT / "reproduce" / "index.yaml").read_text(encoding="utf-8"))["cells"]
    assert len(index) == 75
    assert sorted(cell["campaign"] for cell in index) == [str(p.relative_to(ROOT)) for p in _campaign_files()]
    assert len({(cell["case"], cell["target"], cell["method"]) for cell in index}) == 75

    listed = {}
    for case in EXPECTED:
        lines = (ROOT / "reproduce" / "launch" / "cells" / f"{case}.tsv").read_text(encoding="utf-8").splitlines()
        assert lines[0].split("\t") == ["target", "method", "campaign", "seed", "shoot_batch", "n_rounds_target"]
        for line in lines[1:]:
            target, method, campaign, seed, shoot_batch, n_rounds = line.split("\t")
            assert campaign.startswith(case + "/")
            assert shoot_batch.isdigit() and (n_rounds == "null" or n_rounds.isdigit())
            listed[(case, target, method)] = (f"reproduce/campaigns/{campaign}", int(seed))

    for cell in index:
        doc = yaml.safe_load((ROOT / cell["campaign"]).read_text(encoding="utf-8"))
        configs = doc["replicas"]["configs"]
        assert cell["case"] == Path(cell["campaign"]).parent.name
        assert cell["boltz_input"] == doc["system"]["boltz_yaml"]
        assert cell["walkers_base_replica"] == configs[0]["n_walkers"]
        assert cell["replicas"] == len(configs)
        assert listed[(cell["case"], cell["target"], cell["method"])] == (cell["campaign"], cell["seed"])
    assert len(listed) == 75
