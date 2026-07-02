"""WS-H8/H9 bug audit: behavioral tests for data/prep modules."""

from __future__ import annotations

import io
import json
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import yaml

from tps_cofolding.data.export_yaml_gb99dms import export_target_yaml, main as export_yaml_main
from tps_cofolding.data.gb99dms_build_caches import ensure_gb99dms_native_x1_cache, main as gb99dms_main
from tps_cofolding.data.prep import export_yaml_gb99dms as prep_export_yaml_gb99dms
from tps_cofolding.data.prep.boltz_yaml_writer import (
    BoltzChainSpec,
    BoltzYamlSpec,
    format_boltz_yaml,
    next_chain_ids,
    write_boltz_yaml,
)
from tps_cofolding.data.prep.build_caches import build_parser, main as build_caches_main
from tps_cofolding.data.prep.build_msa import main as build_msa_main
from tps_cofolding.data.prep.download import build_parser as download_parser, main as download_main
from tps_cofolding.data.prep.download_rcsb import build_rcsb_pool, export_rcsb_entry
from tps_cofolding.data.prep.engine import (
    BuildCachesOptions,
    run_boltz_prep_step,
    run_build_caches,
    run_x1_step,
)
from tps_cofolding.data.prep.msa_backends import run_msa_step
from tps_cofolding.data.prep.pool_spec import (
    PoolSpec,
    load_pool_spec,
    pool_spec_from_campaign_yaml,
    preset_pool_spec,
    resolve_pool_spec,
    write_pool_yaml,
)
from tps_cofolding.data.prep.prep_common import (
    fetch_url,
    load_manifest_records,
    merge_a3m_files,
    parse_a3m_records,
    parse_fasta,
    resolve_path,
)
from tps_cofolding.data.prep.structure_backends import build_native_x1_cache
from tps_cofolding.data.prep import torchmd_build_caches as prep_torchmd_build_caches
from tps_cofolding.training.bm_target_holo import X1_CACHE_VERSION


# --- helpers --------------------------------------------------------------------


def _pool_spec(tmp_path: Path, **kwargs: object) -> PoolSpec:
    defaults = dict(
        name="demo",
        manifest_path=tmp_path / "manifest.json",
        yaml_dir=tmp_path / "yamls",
        prep_root=tmp_path / "boltz_prep",
        x1_dir=tmp_path / "native_x1",
        msa_cache_root=tmp_path / "msa",
        structure_backend="rcsb_pdb",
        msa_backend="colabfold",
        pdb_dir=tmp_path / "pdb",
        preset="torchmd",
    )
    defaults.update(kwargs)
    return PoolSpec(**defaults)  # type: ignore[arg-type]


def _write_manifest(path: Path, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([{"name": n, "yaml": f"{n}.yaml", "pdb": n.upper()} for n in names]),
        encoding="utf-8",
    )


@dataclass
class _FakeGb99Target:
    name: str
    category: str = "folded"
    pdb_path: str = "target.pdb"
    n_chains: int = 1
    n_res: int = 2
    chain_sequences: dict[str, str] | None = None
    reference_pdb: str = ""
    yaml: str = ""

    def __post_init__(self) -> None:
        if self.chain_sequences is None:
            self.chain_sequences = {"A": "AC"}
        if not self.yaml:
            self.yaml = f"{self.name}.yaml"


# --- boltz_yaml_writer.py -------------------------------------------------------


def test_format_boltz_yaml_renders_protein_and_ligand_ccd() -> None:
    spec = BoltzYamlSpec(
        pdb_id="1abc",
        chains=[
            BoltzChainSpec(entity_type="protein", chain_id="A", sequence="ACDE", msa="empty"),
            BoltzChainSpec(entity_type="ligand", chain_id="B", ccd="ATP"),
        ],
    )
    text = format_boltz_yaml(spec)
    assert "version: 1" in text
    assert "protein:" in text
    assert "sequence: ACDE" in text
    assert "ccd: ATP" in text


def test_format_boltz_yaml_prefers_ccd_over_smiles_for_ligand() -> None:
    spec = BoltzYamlSpec(
        chains=[
            BoltzChainSpec(
                entity_type="ligand",
                chain_id="L",
                ccd="ATP",
                smiles="C",
            )
        ]
    )
    text = format_boltz_yaml(spec)
    assert "ccd: ATP" in text
    assert "smiles:" not in text


def test_format_boltz_yaml_skips_empty_protein_sequence() -> None:
    spec = BoltzYamlSpec(
        chains=[BoltzChainSpec(entity_type="protein", chain_id="A", sequence="")]
    )
    text = format_boltz_yaml(spec)
    assert "protein:" not in text


def test_next_chain_ids_cycles_through_alphabet() -> None:
    assert next_chain_ids(3) == ["A", "B", "C"]
    assert next_chain_ids(2, start=25) == ["Z", "A"]


def test_write_boltz_yaml_creates_file(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "target.yaml"
    spec = BoltzYamlSpec(chains=[BoltzChainSpec(entity_type="protein", chain_id="A", sequence="A")])
    write_boltz_yaml(spec, out)
    assert out.is_file()
    assert "sequence: A" in out.read_text(encoding="utf-8")


# --- prep_common.py -------------------------------------------------------------


def test_resolve_path_expands_relative_to_base(tmp_path: Path) -> None:
    base = tmp_path / "root"
    base.mkdir()
    resolved = resolve_path("child/file.txt", base=base)
    assert resolved == (base / "child" / "file.txt").resolve()


def test_load_manifest_records_filters_only_limit_and_shard(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps([{"name": f"t{i}"} for i in range(6)]),
        encoding="utf-8",
    )
    sharded = load_manifest_records(manifest, shard_id=1, n_shards=3)
    assert [r["name"] for r in sharded] == ["t1", "t4"]
    limited = load_manifest_records(manifest, only={"t2", "t5"}, limit=1)
    assert [r["name"] for r in limited] == ["t2"]


def test_parse_fasta_infers_entity_type_from_header() -> None:
    records = parse_fasta(">dna chain\nATGC\n>rna chain\nAUGC\n>protein chain\nACDE\n")
    assert records[0]["entity_type"] == "dna"
    assert records[1]["entity_type"] == "rna"
    assert records[2]["entity_type"] == "protein"


def test_parse_a3m_records_parses_multiline_sequences() -> None:
    records = parse_a3m_records(">q\nABC\nDEF\n>hit\nGHI\n")
    assert records == [("q", "ABCDEF"), ("hit", "GHI")]


def test_merge_a3m_files_deduplicates_by_sequence(tmp_path: Path) -> None:
    a = tmp_path / "a.a3m"
    b = tmp_path / "b.a3m"
    a.write_text(">one\nABC\n", encoding="utf-8")
    b.write_text(">two\nABC\n>three\nXYZ\n", encoding="utf-8")
    merged = merge_a3m_files([a, b])
    assert merged.count(">one") == 1
    assert merged.count("ABC") == 1
    assert ">three" in merged


def test_fetch_url_returns_none_on_404() -> None:
    def fake_urlopen(_req, timeout=0):
        raise urllib.error.HTTPError("http://x", 404, "missing", {}, None)

    with patch("tps_cofolding.data.prep.prep_common.urllib.request.urlopen", side_effect=fake_urlopen):
        assert fetch_url("http://example.com/missing") is None


def test_fetch_url_returns_body_on_success() -> None:
    payload = io.BytesIO(b"hello")

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return payload.read()

    with patch(
        "tps_cofolding.data.prep.prep_common.urllib.request.urlopen",
        return_value=_Resp(),
    ):
        assert fetch_url("http://example.com/ok") == "hello"


# --- pool_spec.py ---------------------------------------------------------------


def test_pool_spec_path_helpers(tmp_path: Path) -> None:
    spec = _pool_spec(tmp_path)
    record = {"name": "demo", "yaml": "demo.yaml"}
    assert spec.yaml_path_for(record) == tmp_path / "yamls" / "demo.yaml"
    assert spec.boltz_prep_dir_for("demo") == tmp_path / "boltz_prep" / "boltz_prep_demo"
    assert spec.x1_cache_path_for("demo") == tmp_path / "native_x1" / "demo_native_x1.npz"
    assert spec.amber_artifact_path_for("demo") is None


def test_write_and_load_pool_yaml_roundtrip(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    spec = _pool_spec(pool_dir)
    write_pool_yaml(spec, pool_dir)
    loaded = load_pool_spec(pool_dir)
    assert loaded.name == spec.name
    assert loaded.manifest_path.resolve() == spec.manifest_path.resolve()
    assert loaded.structure_backend == "rcsb_pdb"
    assert loaded.msa_backend == "colabfold"


def test_preset_pool_spec_gb99dms_uses_local_pdb_backend() -> None:
    spec = preset_pool_spec("gb99dms")
    assert spec.structure_backend == "local_pdb"
    assert spec.use_pdbfixer is False
    assert spec.preset == "gb99dms"


def test_resolve_pool_spec_rejects_unknown_override() -> None:
    with pytest.raises(ValueError, match="Unknown PoolSpec override"):
        resolve_pool_spec(preset="torchmd", overrides={"not_a_field": 1})


def test_pool_spec_from_campaign_yaml_resolves_manifest_and_amber_dir(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("[]", encoding="utf-8")
    artifact = tmp_path / "artifacts" / "model.pt"
    artifact.parent.mkdir(parents=True)
    artifact.touch()
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text(
        yaml.safe_dump(
            {
                "system": {"name": "torchmd_run", "boltz_all_atom": True},
                "bridge_matching": {
                    "target_manifest": str(manifest),
                    "yaml_dir": str(tmp_path / "yamls"),
                    "target_cache_dir": str(tmp_path / "x1"),
                    "msa_cache_root": str(tmp_path / "msa"),
                    "target_pdb_dir": str(tmp_path / "pdb"),
                },
                "torchmd_amber": {"artifact": str(artifact)},
            }
        ),
        encoding="utf-8",
    )
    spec = pool_spec_from_campaign_yaml(campaign)
    assert spec.manifest_path.resolve() == manifest.resolve()
    assert spec.amber_artifact_dir == artifact.parent.resolve()
    assert spec.preset == "torchmd"


# --- engine.py / build_caches.py ------------------------------------------------


def test_run_build_caches_missing_manifest_returns_error(tmp_path: Path) -> None:
    spec = _pool_spec(tmp_path)
    rc = run_build_caches(spec, BuildCachesOptions(skip_msa=True, skip_prep=True, skip_x1=True))
    assert rc == 1


def test_run_build_caches_skip_all_steps_succeeds(tmp_path: Path) -> None:
    spec = _pool_spec(tmp_path)
    _write_manifest(spec.manifest_path, ["alpha"])
    rc = run_build_caches(spec, BuildCachesOptions(skip_msa=True, skip_prep=True, skip_x1=True))
    assert rc == 0


def test_run_boltz_prep_step_skips_ready_cache(tmp_path: Path) -> None:
    spec = _pool_spec(tmp_path)
    spec.yaml_dir.mkdir(parents=True)
    record = {"name": "alpha", "yaml": "alpha.yaml"}
    yaml_path = spec.yaml_path_for(record)
    yaml_path.write_text("version: 1\n", encoding="utf-8")
    boltz_dir = spec.boltz_prep_dir_for("alpha")
    boltz_dir.mkdir(parents=True)

    with patch(
        "tps_cofolding.backends.boltz.boltz_prep_validation.boltz_prep_cache_ready",
        return_value=True,
    ) as mock_ready:
        success = run_boltz_prep_step(
            spec,
            [record],
            boltz_cache=tmp_path / "boltz",
            skip_existing=True,
        )

    assert success == {"alpha": True}
    mock_ready.assert_called_once()


def test_run_x1_step_counts_prep_failures(tmp_path: Path) -> None:
    spec = _pool_spec(tmp_path)
    record = {"name": "alpha", "yaml": "alpha.yaml"}
    failures = run_x1_step(
        spec,
        [record],
        opts=BuildCachesOptions(skip_existing=True),
        prep_success={"alpha": False},
        boltz_cache=tmp_path / "boltz",
    )
    assert failures == 1


def test_build_caches_main_requires_source_pool_or_yaml() -> None:
    rc = build_caches_main([])
    assert rc == 1


def test_build_caches_parser_accepts_gb99dms_source() -> None:
    args = build_parser().parse_args(["--source", "gb99dms", "--skip-msa"])
    assert args.source == "gb99dms"
    assert args.skip_msa is True


def test_build_msa_main_requires_pool_or_source() -> None:
    rc = build_msa_main([])
    assert rc == 1


def test_build_msa_main_runs_msa_step(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    spec = _pool_spec(pool_dir)
    _write_manifest(spec.manifest_path, ["alpha"])
    write_pool_yaml(spec, pool_dir)

    with patch("tps_cofolding.data.prep.build_msa.run_msa_step", return_value=(1, 0)) as mock_msa:
        rc = build_msa_main(["--pool", str(pool_dir)])

    assert rc == 0
    mock_msa.assert_called_once()


# --- download.py / download_rcsb.py ---------------------------------------------


def test_download_main_routes_torchmd_source() -> None:
    with patch("tps_cofolding.data.prep.download_torchmd.main", return_value=0) as mock_torchmd:
        rc = download_main(["--source", "torchmd", "--dry-run"])
    assert rc == 0
    mock_torchmd.assert_called_once_with(["--dry-run"])


def test_download_parser_requires_source() -> None:
    with pytest.raises(SystemExit):
        download_parser().parse_args([])


def test_export_rcsb_entry_skips_existing_yaml(tmp_path: Path) -> None:
    yaml_dir = tmp_path / "yamls"
    yaml_dir.mkdir()
    (yaml_dir / "1abc.yaml").write_text("cached\n", encoding="utf-8")
    status = export_rcsb_entry(
        "1abc",
        yaml_dir=yaml_dir,
        pdb_dir=tmp_path / "pdb",
        skip_existing=True,
    )
    assert status == "skipped"


def test_build_rcsb_pool_writes_manifest_and_pool_yaml(tmp_path: Path) -> None:
    fake_spec = BoltzYamlSpec(
        pdb_id="1abc",
        chains=[BoltzChainSpec(entity_type="protein", chain_id="A", sequence="AC")],
    )
    with (
        patch(
            "tps_cofolding.data.prep.download_rcsb.build_boltz_yaml_spec_from_rcsb",
            return_value=fake_spec,
        ),
        patch("tps_cofolding.data.prep.download_rcsb.fetch_nonpolymer_ccds", return_value=[]),
        patch("tps_cofolding.data.prep.download_rcsb.download_rcsb_pdb") as mock_pdb,
    ):
        spec = build_rcsb_pool(["1abc"], tmp_path / "pool", delay_s=0)

    mock_pdb.assert_called_once()
    assert (tmp_path / "pool" / "manifest.json").is_file()
    assert (tmp_path / "pool" / "pool.yaml").is_file()
    manifest = json.loads((tmp_path / "pool" / "manifest.json").read_text())
    assert manifest[0]["name"] == "1abc"
    assert spec.structure_backend == "rcsb_pdb"


# --- download_torchmd.py ----------------------------------------------------------


def test_download_torchmd_build_queue_filters_proteins() -> None:
    from tps_cofolding.data.prep import download_torchmd as dl

    url_data = {
        "training_npy": [
            {"protein": "chignolin", "filename": "a.npy", "url": "http://a"},
            {"protein": "bba", "filename": "b.npy", "url": "http://b"},
        ]
    }
    queue = dl._build_queue(url_data, ["training_npy"], {"chignolin"})
    assert len(queue) == 1
    assert queue[0]["protein"] == "chignolin"


def test_download_torchmd_dest_for_mutants_groups_by_protein(tmp_path: Path) -> None:
    from tps_cofolding.data.prep import download_torchmd as dl

    entry = {"_component": "mutants", "protein": "chignolin", "filename": "m.xtc", "url": "http://x"}
    dest = dl._dest_for(entry, tmp_path / "out")
    assert dest == tmp_path / "out" / "mutants" / "chignolin" / "m.xtc"


def test_download_torchmd_http_416_refuses_truncated_part(tmp_path: Path) -> None:
    from tps_cofolding.data.prep import download_torchmd as dl

    dest = tmp_path / "file.dat"
    part = dest.with_suffix(dest.suffix + ".part")
    part.write_bytes(b"partial")
    url = "http://example.com/file.dat"

    def fake_urlopen(_req, timeout=0):
        raise urllib.error.HTTPError(url, 416, "Range Not Satisfiable", {}, None)

    with patch.object(dl.urllib.request, "urlopen", side_effect=fake_urlopen):
        with patch.object(dl, "_head_content_length", return_value=1000):
            with pytest.raises(RuntimeError, match="416"):
                dl._download_with_resume(url, dest)
    assert part.exists()
    assert not dest.exists()


# --- export_yaml.py / export_yaml_gb99dms.py ------------------------------------


def test_export_yaml_main_routes_rcsb_source() -> None:
    from tps_cofolding.data.prep.export_yaml import main as export_yaml_main

    with patch("tps_cofolding.data.prep.export_yaml_rcsb.main", return_value=0) as mock_rcsb:
        rc = export_yaml_main(["--from", "rcsb"])
    assert rc == 0
    mock_rcsb.assert_called_once()


def test_export_yaml_gb99dms_facade_reexports_symbols() -> None:
    assert prep_export_yaml_gb99dms.export_target_yaml is export_target_yaml
    assert prep_export_yaml_gb99dms.main is export_yaml_main


def test_export_target_yaml_writes_sorted_chain_blocks(tmp_path: Path) -> None:
    target = _FakeGb99Target(
        name="demo",
        chain_sequences={"B": "B", "A": "A"},
        reference_pdb="2ABC",
    )
    out = export_target_yaml(target, tmp_path / "demo.yaml", repo_root=tmp_path)
    text = out.read_text(encoding="utf-8")
    assert "GB99dms target: demo" in text
    assert text.index("id: A") < text.index("id: B")


# --- gb99dms_build_caches.py ----------------------------------------------------


def test_ensure_gb99dms_native_x1_cache_requires_topo_npz(tmp_path: Path) -> None:
    bundle = SimpleNamespace(topo_npz=None, atom_mask=torch.ones(3))
    with pytest.raises(ValueError, match="no topo_npz"):
        ensure_gb99dms_native_x1_cache(
            name="demo",
            pdb_path=tmp_path / "demo.pdb",
            yaml_path=tmp_path / "demo.yaml",
            bundle=bundle,
            cache_dir=tmp_path / "cache",
            force_rebuild=True,
        )


def test_gb99dms_main_delegates_to_unified_engine(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    _write_manifest(manifest, ["alpha"])
    with patch("tps_cofolding.data.prep.engine.run_build_caches", return_value=0) as mock_run:
        rc = gb99dms_main(
            [
                "--manifest",
                str(manifest),
                "--yaml-dir",
                str(tmp_path / "yamls"),
                "--prep-root",
                str(tmp_path / "prep"),
                "--x1-dir",
                str(tmp_path / "x1"),
                "--msa-cache-root",
                str(tmp_path / "msa"),
                "--skip-msa",
                "--skip-prep",
                "--skip-x1",
            ]
        )
    assert rc == 0
    mock_run.assert_called_once()


# --- msa_backends.py ------------------------------------------------------------


def test_run_msa_step_none_backend_is_noop(tmp_path: Path) -> None:
    spec = _pool_spec(tmp_path, msa_backend="none")
    patched, not_found = run_msa_step(spec, [{"name": "alpha"}])
    assert patched == 0
    assert not_found == 0


def test_run_msa_step_unknown_backend_raises(tmp_path: Path) -> None:
    spec = _pool_spec(tmp_path, msa_backend="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown MSA backend"):
        run_msa_step(spec, [{"name": "alpha"}])


def test_run_msa_step_protenix_lookup_requires_data_root(tmp_path: Path) -> None:
    spec = _pool_spec(tmp_path, msa_backend="protenix_lookup", data_root=None, preset="protenix")
    with pytest.raises(ValueError, match="requires PoolSpec.data_root"):
        run_msa_step(spec, [{"name": "alpha"}])


def test_run_msa_step_colabfold_counts_missing_yaml(tmp_path: Path) -> None:
    spec = _pool_spec(tmp_path, msa_backend="colabfold", preset="torchmd")
    fake_cls = MagicMock()
    fake_cls.return_value.patch_yaml.return_value = False
    with patch(
        "tps_cofolding.data.prep.msa_backends._colabfold_cache_class",
        return_value=fake_cls,
    ):
        patched, not_found = run_msa_step(spec, [{"name": "alpha"}])
    assert patched == 0
    assert not_found == 1


# --- structure_backends.py ------------------------------------------------------


def test_build_native_x1_cache_unknown_backend_raises(tmp_path: Path) -> None:
    spec = _pool_spec(tmp_path, structure_backend="not_real")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown structure backend"):
        build_native_x1_cache(spec=spec, record={"name": "alpha"}, bundle=object())


def test_build_native_x1_cache_plinder_passes_record_system_id(tmp_path: Path) -> None:
    spec = _pool_spec(
        tmp_path,
        structure_backend="plinder_cif",
        data_root=tmp_path / "plinder",
        preset="plinder",
    )
    spec.data_root.mkdir(parents=True)
    record = {"name": "display", "system_id": "plinder_actual", "pdb": "1abc"}
    bundle = SimpleNamespace(atom_mask=torch.ones(4))

    with patch(
        "tps_cofolding.data.prep.structure_backends.ensure_plinder_native_x1_cache",
        return_value=(torch.zeros(1, 4, 3), torch.ones(4)),
    ) as mock_plinder:
        build_native_x1_cache(spec=spec, record=record, bundle=bundle)

    assert mock_plinder.call_args.kwargs["system_id"] == "plinder_actual"
    assert mock_plinder.call_args.kwargs["target_name"] == "display"


def test_build_native_x1_cache_rcsb_downloads_pdb(tmp_path: Path) -> None:
    spec = _pool_spec(tmp_path, structure_backend="rcsb_pdb")
    record = {"name": "alpha", "pdb": "1abc"}
    bundle = SimpleNamespace(atom_mask=torch.ones(3))
    pdb_path = tmp_path / "pdb" / "1abc.pdb"
    pdb_path.parent.mkdir(parents=True)
    pdb_path.touch()

    with (
        patch(
            "tps_cofolding.data.prep.structure_backends.download_rcsb_pdb",
            return_value=pdb_path,
        ) as mock_dl,
        patch(
            "tps_cofolding.data.prep.structure_backends.ensure_native_x1_cache",
            return_value=(torch.zeros(1, 3, 3), torch.ones(3)),
        ) as mock_x1,
    ):
        build_native_x1_cache(spec=spec, record=record, bundle=bundle)

    mock_dl.assert_called_once_with("1ABC", spec.pdb_dir)
    mock_x1.assert_called_once()
    assert mock_x1.call_args.kwargs["target_name"] == "alpha"


def test_ensure_gb99dms_native_x1_cache_returns_existing_valid_cache(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cache_path = cache_dir / "demo_native_x1.npz"
    bundle = SimpleNamespace(topo_npz=tmp_path / "topo.npz", atom_mask=torch.ones(3))

    with patch("tps_cofolding.training.bm_target_pdb.load_x1_cache") as mock_load:
        mock_load.return_value = (torch.zeros(3, 3), torch.ones(3), X1_CACHE_VERSION, {})
        cache_path.touch()
        out = ensure_gb99dms_native_x1_cache(
            name="demo",
            pdb_path=tmp_path / "demo.pdb",
            yaml_path=tmp_path / "demo.yaml",
            bundle=bundle,
            cache_dir=cache_dir,
        )
    assert out == cache_path


# --- bake_step.py / rcsb_export.py ------------------------------------------------


def test_ensure_torch_amber_artifact_returns_existing_file(tmp_path: Path) -> None:
    from tps_cofolding.data.prep.bake_step import ensure_torch_amber_artifact

    artifact = tmp_path / "target.pt"
    artifact.write_bytes(b"ok")
    out = ensure_torch_amber_artifact(
        bundle=object(),
        artifact_path=artifact,
        boltz_cache=tmp_path / "boltz",
        skip_bake=False,
    )
    assert out == artifact


def test_ensure_torch_amber_artifact_skip_bake_returns_none(tmp_path: Path) -> None:
    from tps_cofolding.data.prep.bake_step import ensure_torch_amber_artifact

    assert (
        ensure_torch_amber_artifact(
            bundle=object(),
            artifact_path=tmp_path / "missing.pt",
            boltz_cache=tmp_path / "boltz",
            skip_bake=True,
        )
        is None
    )


def test_fetch_nonpolymer_ccds_excludes_crystallographic_agents() -> None:
    from tps_cofolding.data.prep.rcsb_export import fetch_nonpolymer_ccds

    payload = json.dumps(
        [
            {
                "rcsb_nonpolymer_entity_container_identifiers": {"comp_id": "HOH"},
            },
            {
                "rcsb_nonpolymer_entity_container_identifiers": {"comp_id": "ATP"},
            },
        ]
    )
    with patch("tps_cofolding.data.prep.rcsb_export.fetch_url", return_value=payload):
        assert fetch_nonpolymer_ccds("1abc") == ["ATP"]


# --- torchmd_build_caches.py ----------------------------------------------------


def test_torchmd_build_caches_delegates_to_build_caches_main() -> None:
    assert prep_torchmd_build_caches.main is build_caches_main
