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


def test_local_af2_search_helpers_stay_on_scratch(tmp_path: Path) -> None:
    from scripts.search_ladder_of3p_msa_af2 import (
        SEARCH_SPECS,
        af2_bind_args,
        count_a3m_sequences,
        count_sto_sequences,
        hhblits_cmd,
        is_real_msa,
        jackhmmer_cmd,
        write_query_fasta,
    )

    fasta = write_query_fasta(tmp_path / "q.fasta", "TM_0287v2", "ACDE")
    assert fasta.read_text(encoding="utf-8") == ">TM_0287v2\nACDE\n"
    sto = tmp_path / "uniref90_hits.sto"
    sto.write_text(
        "# STOCKHOLM 1.0\n"
        + "".join(f"#=GS hit{i}/1-4 DE x\n" for i in range(12))
        + "TM_0287v2 ACDE\nhit1     A-DE\n//\n",
        encoding="utf-8",
    )
    sto.write_bytes(sto.read_bytes() + b"\n" * 200)
    a3m = tmp_path / "bfd_uniref_hits.a3m"
    a3m.write_text(">q\nACDE\n>h1\nA-DE\n>h2\nAC-E\n", encoding="utf-8")
    assert count_sto_sequences(sto) >= 12
    assert count_a3m_sequences(a3m) == 3
    assert sto.stat().st_size < 1024
    assert not is_real_msa(sto, min_rows=10)
    big = tmp_path / "big.sto"
    big.write_text(
        "# STOCKHOLM 1.0\n" + ("#=GS hit/1-4 DE x\n" * 20) + "q ACDE\n//\n",
        encoding="utf-8",
    )
    if big.stat().st_size < 1024:
        with big.open("ab") as fh:
            fh.write(b"\n" * (1024 - big.stat().st_size + 8))
    assert is_real_msa(big)
    assert is_real_msa(a3m, min_rows=3)
    binds = " ".join(af2_bind_args())
    assert "/scratch/mh7373" in binds
    assert "/home/mh7373" not in binds
    assert "uniref90" in jackhmmer_cmd(fasta, "/db", sto, 8)
    assert "hhblits" in hhblits_cmd(fasta, "/db", a3m, 8)
    assert [name for name, _, _ in SEARCH_SPECS] == [
        "uniref90_hits.sto",
        "mgnify_hits.sto",
        "bfd_uniref_hits.a3m",
    ]


def test_ladder_ids_are_not_added_to_the_17_target_matrix() -> None:
    from tps_cofolding.config.target_registry import MATRIX_TARGET_IDS

    extra = {"TT_C0976", "CYME_CMD148C_out", "wlaB_out", "P60338"}
    assert extra.isdisjoint(MATRIX_TARGET_IDS)
    assert "TM_0287v2" in MATRIX_TARGET_IDS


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
        assert campaign["study"]["model_id"] == "of3p_confornet_tm0287v2"
        assert campaign["study"]["of3p_query_json"] == (
            f"data/of3p_queries/confornets/{rung.target_id}.json"
        )
