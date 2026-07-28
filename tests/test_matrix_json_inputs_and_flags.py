"""Tests for matrix JSON generators, env-free path resolution, and CLI flags."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml

from tps_cofolding.backends.atom_layout import (
    set_strict_layout_override,
    strict_layout_enabled,
)
from tps_cofolding.backends.cache_paths import (
    default_of3p_checkpoint,
    default_protenix_checkpoint,
    default_protenix_root,
)
from tps_cofolding.data.boltz_yaml_parse import parse_boltz_yaml
from tps_cofolding.paths import repo_root


@pytest.fixture(autouse=True)
def _clear_strict_layout_override():
    set_strict_layout_override(None)
    yield
    set_strict_layout_override(None)


def test_parse_boltz_yaml_ligand_ccd(tmp_path: Path) -> None:
    yml = tmp_path / "1a9u.yaml"
    yml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "sequences": [
                    {"protein": {"id": "A", "sequence": "ACDE"}},
                    {"ligand": {"id": "B", "ccd": "SB2"}},
                ],
            }
        ),
        encoding="utf-8",
    )
    parsed = parse_boltz_yaml(yml)
    assert parsed.sequence == "ACDE"
    assert len(parsed.ligands) == 1
    assert parsed.ligands[0].ccd == "SB2"


def test_protenix_generator_emits_ccd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.generate_protenix_inputs as gen

    yml = tmp_path / "mek1.yaml"
    yml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "sequences": [
                    {"protein": {"id": "A", "sequence": "GLEE"}},
                    {"ligand": {"id": "B", "ccd": "FZC"}},
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(gen, "OUT", tmp_path / "protenix_inputs")
    path = gen.write_protenix_json("mek1", "hero", yml)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, list)
    seqs = payload[0]["sequences"]
    assert seqs[0]["proteinChain"]["sequence"] == "GLEE"
    assert seqs[1]["ligand"]["ligand"] == "CCD_FZC"


def test_of3p_generator_ligand_and_queries_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.generate_of3p_ligand_queries as gen

    yml = tmp_path / "1a9u.yaml"
    yml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "sequences": [
                    {"protein": {"id": "A", "sequence": "ERPT"}},
                    {"ligand": {"id": "B", "ccd": "SB2"}},
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(gen, "OUT", tmp_path / "of3p_queries")
    path = gen.generate_from_boltz_yaml(name="1a9u", group="mdd", yaml_path=yml)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "queries" in payload
    chains = payload["queries"]["1a9u"]["chains"]
    assert chains[0]["molecule_type"] == "protein"
    assert chains[1]["molecule_type"] == "ligand"
    assert chains[1]["ccd_codes"] == "SB2"


def test_cache_paths_are_repo_relative_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENFOLD_CACHE", raising=False)
    monkeypatch.delenv("PROTENIX_ROOT_DIR", raising=False)
    root = repo_root()
    assert default_of3p_checkpoint() == root / ".cache" / "openfold" / "of3-p2-155k.pt"
    assert default_protenix_root() == root / ".cache" / "protenix"
    assert default_protenix_checkpoint() == (
        root / ".cache" / "protenix" / "checkpoint" / "protenix_base_default_v1.0.0.pt"
    )


def test_kernel_resolve_protenix_json_never_falls_back_to_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tps_cofolding.evaluation.tps.studies import _kernel_build as kb

    campaign = {"study": {"target_id": "missing_tid", "target_group": "mdd"}, "system": {}}
    yaml_path = tmp_path / "campaign.yaml"
    yaml_path.write_text("name: x\n", encoding="utf-8")
    monkeypatch.setattr(kb, "_matrix_input_candidates", lambda *a, **k: [tmp_path / "nope.json"])
    with pytest.raises(FileNotFoundError, match="Protenix JSON"):
        kb._resolve_protenix_json(campaign, yaml_path)


def test_kernel_resolve_of3p_and_protenix_from_matrix_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tps_cofolding.evaluation.tps.studies import _kernel_build as kb
    from tps_cofolding.paths import repo_root as rr

    root = rr()
    # Use real matrix files written by generators.
    of3p = root / "data" / "of3p_queries" / "mdd" / "1a9u.json"
    prox = root / "data" / "protenix_inputs" / "mdd" / "1a9u.json"
    if not of3p.is_file() or not prox.is_file():
        pytest.skip("matrix JSON inputs not generated yet")
    campaign = {"study": {"target_id": "1a9u", "target_group": "mdd"}, "system": {}}
    yaml_path = tmp_path / "unused.yaml"
    yaml_path.write_text("name: unused\n", encoding="utf-8")
    # Clear any env that could bias cache helpers.
    monkeypatch.delenv("OPENFOLD_CACHE", raising=False)
    monkeypatch.delenv("PROTENIX_ROOT_DIR", raising=False)
    resolved = kb._resolve_protenix_json(campaign, yaml_path)
    assert resolved == prox
    cands = kb._matrix_input_candidates(
        campaign, yaml_path=yaml_path, kind="of3p_queries"
    )
    assert of3p in cands
    assert of3p.is_file()


def test_oneopes_cli_injects_study_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tps_cofolding.evaluation.tps.studies import oneopes

    yaml_path = tmp_path / "camp.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "name": "cli_test",
                "system": {"benchmark": "mdd", "boltz_yaml": "x.yaml"},
                "bias": {"engine": "torch", "method": "opes", "cvs": ["rmsd"], "kbt": 1.0},
                "replicas": {
                    "mode": "score_tempering",
                    "replicas": [{"kbt": 1.0, "score_scale": 1.0}],
                },
                "study": {},
            }
        ),
        encoding="utf-8",
    )
    qj = tmp_path / "q.json"
    pj = tmp_path / "p.json"
    ck = tmp_path / "c.pt"
    qj.write_text("{}", encoding="utf-8")
    pj.write_text("[]", encoding="utf-8")
    ck.write_text("x", encoding="utf-8")

    captured: dict = {}

    def _fake_run(campaign, **kwargs):  # noqa: ANN001
        captured["study"] = dict(campaign.get("study") or {})
        captured["kwargs"] = kwargs
        return {}

    monkeypatch.setattr(oneopes, "run_oneopes_study", _fake_run)
    rc = oneopes.main(
        [
            "--yaml",
            str(yaml_path),
            "--query-json",
            str(qj),
            "--protenix-json",
            str(pj),
            "--checkpoint",
            str(ck),
            "--strict-layout",
            "--model-id",
            "of3p",
            "--n-rounds",
            "1",
        ]
    )
    assert rc == 0
    study = captured["study"]
    assert study["query_json"] == str(qj)
    assert study["protenix_json"] == str(pj)
    assert study["checkpoint"] == str(ck)
    assert study["strict_layout"] is True
    assert study["model_id"] == "of3p"
    assert captured["kwargs"]["query_json"] == qj
    assert captured["kwargs"]["protenix_json"] == pj


def test_strict_layout_override_and_default() -> None:
    # No env, no override → default True
    os.environ.pop("TPS_STRICT_LAYOUT", None)
    set_strict_layout_override(None)
    assert strict_layout_enabled() is True
    set_strict_layout_override(False)
    assert strict_layout_enabled() is False
    set_strict_layout_override(True)
    assert strict_layout_enabled() is True
