"""The generators in ``reproduce/generators`` rewrite the released run definitions byte for byte.

All 75 files of ``reproduce/campaigns`` are regenerated into a temporary folder, first as one chain (every group
cloned from the groups written before it, as ``python -m reproduce.generators`` runs), then group by group with the
released files as parents; both must equal the released files. ``ladder_plan_by_dof.json`` of
``reproduce/inputs/tables`` is rewritten too. The generators read only text inputs and run on the CPU in seconds.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "reproduce" / "campaigns"
GENERATORS = ROOT / "reproduce" / "generators"

pytestmark = pytest.mark.skipif(not (GENERATORS.is_dir() and CAMPAIGNS.is_dir()),
                                reason="reproduce/generators or reproduce/campaigns is not in this tree")


def _released() -> list[Path]:
    return sorted(CAMPAIGNS.glob("*/*.yaml"))


def _mod(name: str):
    return importlib.import_module(f"reproduce.generators.{name}")


def _differences(written: list[Path], out: Path) -> list[str]:
    bad = []
    for path in written:
        rel = path.relative_to(out)
        if path.read_bytes() != (CAMPAIGNS / rel).read_bytes():
            bad.append(str(rel))
    return bad


def test_the_chain_regenerates_every_released_file(tmp_path):
    written = _mod("__main__").run(tmp_path)
    assert sorted(str(p.relative_to(tmp_path)) for p in written) == [str(p.relative_to(CAMPAIGNS)) for p in _released()]
    assert _differences(written, tmp_path) == []


@pytest.mark.parametrize("group", ["matrix", "tilt", "cryptic_swing", "p38_two_site", "eftu_inputs", "runs_n_poses",
                                   "activation"])
def test_each_generator_regenerates_its_files_from_the_released_parents(tmp_path, group):
    mod = _mod(group)
    kwargs = {"campaigns": CAMPAIGNS} if "campaigns" in mod.run.__code__.co_varnames else {}
    written = mod.run(tmp_path, **kwargs)
    assert written
    assert _differences(written, tmp_path) == []


def test_the_ladder_plan_by_dof_is_regenerated(tmp_path):
    path = _mod("tilt").write_plan(tmp_path / "ladder_plan_by_dof.json")
    assert path.read_bytes() == (ROOT / "reproduce/inputs/tables/ladder_plan_by_dof.json").read_bytes()


def test_the_runs_n_poses_intermediate_cells_are_campaigns(tmp_path):
    written = _mod("runs_n_poses").run(tmp_path / "out", intermediate=tmp_path / "tilt")
    tilt = sorted((tmp_path / "tilt").glob("*.yaml"))
    assert [p.name for p in tilt] == [f"oneopes_rnp_{n}_composite_metad.yaml" for n in ("8a3a_kyr", "8c3u_t9c", "8cjg_uv3")]
    for path in tilt:
        doc = yaml.safe_load(path.read_text())
        assert sum(int(r.get("n_walkers", 1)) for r in doc["replicas"]["configs"]) == 148
        assert doc["study"]["sucos"]["bundle"].startswith("reproduce/data/sucos_refs/")
    assert len(written) == 6


def test_no_bias_method_is_the_packages():
    from tps_cofolding.enhanced.from_campaign import NO_BIAS_METHOD

    assert _mod("common").NO_BIAS_METHOD == NO_BIAS_METHOD


def test_the_regenerated_campaigns_pass_the_packages_key_checks(tmp_path):
    from tps_cofolding.campaign.validation import reject_removed_feature_keys, reject_removed_steer_study_keys

    for path in _mod("__main__").run(tmp_path):
        doc = yaml.safe_load(path.read_text())
        reject_removed_feature_keys(doc)
        reject_removed_steer_study_keys(doc.get("study"))
        assert doc["rollout"]["integrator"] == "af3"


def test_generated_paths_name_this_repository_layout(tmp_path):
    for path in _mod("__main__").run(tmp_path):
        doc = yaml.safe_load(path.read_text())
        strings = []

        def walk(node):
            if isinstance(node, dict):
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)
            elif isinstance(node, str) and "/" in node and " " not in node:
                strings.append(node)

        walk(doc)
        assert strings, path
        assert all(s.startswith(("reproduce/inputs/boltz/", "reproduce/data/")) for s in strings), (path, strings)
