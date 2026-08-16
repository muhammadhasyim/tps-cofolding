"""Unit tests for transfer-ladder OF3 MSA query construction."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.prep_confornet_transfer_ladder_of3p_msa import (
    LADDER_IDS,
    build_align_query,
    extract_main_msa_paths,
    preflight_msa_server,
    write_of3p_query,
)


def test_build_align_query_has_sequence_and_msa_flag() -> None:
    payload = build_align_query("TM_0287v2", "ACDE")
    query = payload["queries"]["TM_0287v2"]
    assert query["use_msas"] is True
    assert query["chains"][0]["sequence"] == "ACDE"
    assert payload["seeds"] == [42]


def test_extract_main_msa_paths_are_repo_relative(tmp_path: Path) -> None:
    msa = tmp_path / "cache" / "of3p_msa" / "confornets" / "TM_0287v2" / "main" / "A.a3m"
    msa.parent.mkdir(parents=True)
    msa.write_text(">q\nACDE\n", encoding="utf-8")
    query_msa = {
        "queries": {
            "TM_0287v2": {
                "chains": [{"main_msa_file_paths": [str(msa)]}],
            }
        }
    }
    paths = extract_main_msa_paths(tmp_path, query_msa, "TM_0287v2")
    assert paths == ["cache/of3p_msa/confornets/TM_0287v2/main/A.a3m"]


def test_write_of3p_query_sets_paths(tmp_path: Path) -> None:
    dest = write_of3p_query(
        tmp_path, "P60338", "AKGEF", ["cache/of3p_msa/confornets/P60338/main"]
    )
    import json

    payload = json.loads(dest.read_text(encoding="utf-8"))
    query = payload["queries"]["P60338"]
    assert query["use_msas"] is True
    assert query["chains"][0]["main_msa_file_paths"] == [
        "cache/of3p_msa/confornets/P60338/main"
    ]


def test_preflight_msa_server_rejects_unreachable_host() -> None:
    with pytest.raises(SystemExit, match="Cannot reach"):
        preflight_msa_server("https://127.0.0.1:1", timeout=0.2)


def test_ladder_ids_match_manifest() -> None:
    from tps_cofolding.evaluation.confornet_transfer_ladder import load_ladder

    assert [r.target_id for r in load_ladder()] == list(LADDER_IDS)


def test_ladder_campaigns_use_200_steps_and_3_recycles() -> None:
    import yaml
    from tps_cofolding.evaluation.confornet_transfer_ladder import load_ladder
    from tps_cofolding.paths import repo_root

    root = repo_root()
    for rung in load_ladder():
        campaign = yaml.safe_load((root / rung.campaign_yaml).read_text(encoding="utf-8"))
        assert campaign["system"]["diffusion_steps"] == 200
        assert campaign["rollout"]["n_sde_steps"] == 200
        assert campaign["rollout"]["recycling_steps"] == 3
        assert campaign["study"]["num_recycles"] == 3
