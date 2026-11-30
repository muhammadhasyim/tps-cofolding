"""The EF-Tu switch study: 25 cells on one bias plane, the freeze off, ladders as planned."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from tests.local_data import needs_local

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data/campaigns/studies/eftu_switch"
CONDITIONS = ("apo", "gnp", "gdp", "ternary", "aurodox")
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")


SUFFIX = {"iid": "iid", "opes_metad": "opes_metad", "opes_explore": "opes_explore",
          "composite_metad": "opes_composite_pt_metad", "composite_explore": "opes_composite_pt_explore"}


def _cell(cond: str, method: str) -> dict:
    return yaml.safe_load((OUT / f"oneopes_eftu_{cond}_{SUFFIX[method]}.yaml").read_text())


def test_every_cell_exists() -> None:
    assert sorted(p.name for p in OUT.glob("oneopes_eftu_*.yaml")) == sorted(
        f"oneopes_eftu_{c}_{SUFFIX[m]}.yaml" for c in CONDITIONS for m in METHODS)


def test_the_progress_pipeline_finds_every_cell() -> None:
    from scripts.progress_report.fes2d import campaign_yaml_for

    for c in CONDITIONS:
        for m in METHODS:
            assert campaign_yaml_for(f"eftu_{c}", m).is_file(), (c, m)


@pytest.mark.parametrize("cond", CONDITIONS)
@pytest.mark.parametrize("method", METHODS)
def test_one_bias_plane_freeze_off_chain_a(cond: str, method: str) -> None:
    doc = _cell(cond, method)
    st = doc["study"]
    assert doc["bias"]["cvs"] == ["rmsd_to_gdp_form", "rmsd_to_gtp_form"]
    assert st["fes"]["dump_cvs"][:2] == ["rmsd_to_gdp_form", "rmsd_to_gtp_form"]
    assert st["occupancy_freeze"]["enabled"] is False
    assert all(spec.get("chain") == "A" for spec in st["reference_states"].values())
    assert {"gtp_switch1", "gdp_switch1"} <= set(st["reference_states"])
    assert (REPO / doc["system"]["boltz_yaml"]).is_file()
    if doc["bias"].get("method", "none") != "none":
        assert doc["bias"]["params"]["barrier"] == 40.0


@pytest.mark.parametrize("cond", CONDITIONS)
def test_recorded_cvs_are_known(cond: str) -> None:
    from tps_cofolding.evaluation.tps.oneopes_cv_dump import validate_dump_cvs_known

    doc = _cell(cond, "iid")
    validate_dump_cvs_known(doc["study"]["fes"]["dump_cvs"], bias_cvs=doc["bias"]["cvs"], aux_names=[],
                            benchmark=doc["system"]["benchmark"])
    dump = doc["study"]["fes"]["dump_cvs"]
    assert ("trna_rmsd_xtal" in dump) == (cond == "ternary")
    assert "rg" not in dump  # the tRNA would dominate it


@pytest.mark.parametrize("cond", CONDITIONS)
@pytest.mark.parametrize("kernel", ("metad", "explore"))
def test_composite_ladders(cond: str, kernel: str) -> None:
    import compose_tilt_composites as ctc

    doc = _cell(cond, f"composite_{kernel}")
    total = 296 if cond == "ternary" else 148
    assert ctc.check(doc, total) == []
    base = int(doc["replicas"]["configs"][0]["n_walkers"])
    assert base >= 29
    if cond == "ternary":
        assert base == 150 and len(doc["replicas"]["configs"]) == 147


@needs_local("cache/boltz_prep/eftu_switch/systems.json")
def test_generation_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import generate_eftu_switch_campaigns as gen

    before = {p.name: p.read_text() for p in OUT.glob("oneopes_eftu_*.yaml")}
    monkeypatch.setattr(gen, "OUT", tmp_path)
    gen.main()
    after = {p.name: p.read_text() for p in tmp_path.glob("oneopes_eftu_*.yaml")}
    assert after == before
