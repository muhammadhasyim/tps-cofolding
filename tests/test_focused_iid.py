"""Focused-paper i.i.d. baseline: matched-NFE budget and backend dispatch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from tps_cofolding.config.model_registry import require_ready_model
from tps_cofolding.config.target_registry import require_target
from tps_cofolding.evaluation.focused_iid import (
    _boltz_yaml_from_eval_cfg,
    _campaign_cfg_for_target,
    resolve_iid_n_samples,
)
from tps_cofolding.evaluation.nfe_accounting import iid_nfe_from_config
from tps_cofolding.paths import repo_root


def test_resolve_iid_n_samples_from_sibling_opes_pt(tmp_path: Path) -> None:
    cell = tmp_path / "boltz2" / "1a9u" / "opes_pt"
    cell.mkdir(parents=True)
    (cell / "compute_cost.json").write_text(
        json.dumps({"n_model_forwards": 57_475}) + "\n",
        encoding="utf-8",
    )
    campaign = {
        "system": {"diffusion_steps": 32, "recycling_steps": 1},
        "rollout": {"n_sde_steps": 32},
    }
    n = resolve_iid_n_samples(
        out_root=tmp_path,
        model_id="boltz2",
        target_id="1a9u",
        campaign_cfg=campaign,
        n_rounds=500_000,
    )
    per_sample = iid_nfe_from_config(
        n_samples=1,
        n_diffusion_steps=32,
        recycling_steps=1,
    )
    assert n == max(1, 57_475 // per_sample)


def test_resolve_iid_n_samples_fallback_formula() -> None:
    campaign = {
        "system": {"diffusion_steps": 32, "recycling_steps": 1},
        "rollout": {"n_sde_steps": 32},
    }
    n = resolve_iid_n_samples(
        out_root=Path("/nonexistent"),
        model_id="boltz2",
        target_id="chignolin",
        campaign_cfg=campaign,
        n_rounds=200,
        n_replicas=8,
        forwards_per_shoot=2.5,
    )
    target_nfe = int(200 * 8 * 32 * 2.5)
    per_sample = iid_nfe_from_config(
        n_samples=1,
        n_diffusion_steps=32,
        recycling_steps=1,
    )
    assert n == max(1, target_nfe // per_sample)


def test_boltz_yaml_from_eval_cfg_uses_system_path() -> None:
    cfg = {"system": {"boltz_yaml": "data/boltz_yamls/torchmd/chignolin.yaml"}}
    path = _boltz_yaml_from_eval_cfg(cfg, root=repo_root())
    assert path.name == "chignolin.yaml"
    assert path.is_file()


def test_boltz_yaml_from_eval_cfg_missing_raises() -> None:
    with pytest.raises(ValueError, match="boltz_yaml"):
        _boltz_yaml_from_eval_cfg({"system": {}}, root=repo_root())


def test_boltz_yaml_override_for_mdd_target() -> None:
    cfg = {"system": {"boltz_yaml": "data/boltz_yamls/mdd/tps_panel/1a9u.yaml"}}
    path = _boltz_yaml_from_eval_cfg(cfg, root=repo_root(), target_id="1qy1")
    assert path.name == "1qy1.yaml"


def test_focused_iid_import_without_eager_boltz_runner() -> None:
    import tps_cofolding.evaluation.focused_iid as focused_iid

    assert hasattr(focused_iid, "run_focused_iid_cell")


def test_non_chignolin_eval_yamls_use_msa_server() -> None:
    from scripts.slurm.resolve_focused_cell import FOCUSED_EVAL_YAMLS

    root = repo_root()
    for tid, rel in FOCUSED_EVAL_YAMLS.items():
        if tid == "chignolin":
            continue
        cfg = yaml.safe_load((root / rel).read_text(encoding="utf-8"))
        assert cfg["system"].get("use_msa_server") is True, tid


def test_slc39_manifest_has_cv_reference_state() -> None:
    manifest = yaml.safe_load(
        Path("data/benchmarks/confornets/membrane/slc39.yaml").read_text(
            encoding="utf-8",
        ),
    )
    assert manifest["cv_reference_state"] == "state1"


def test_campaign_cfg_for_target_adds_slc39_study_fields() -> None:
    target = require_target("slc39", root=repo_root())
    cfg = _campaign_cfg_for_target({"system": {}}, target=target, root=repo_root())
    study = cfg["study"]
    assert "topo_npz" in study
    assert study["reference_states"]["state1"] == "slc39_state1"


def test_boltz_keys_from_campaign_tolerates_missing_structure(tmp_path: Path) -> None:
    from tps_cofolding.evaluation.tps.studies._kernel_build import (
        _boltz_keys_from_campaign,
    )

    topo = tmp_path / "topo.npz"
    np.savez(topo, atoms=np.zeros((1, 3)))
    cfg = {"study": {"topo_npz": str(topo)}}
    assert _boltz_keys_from_campaign(cfg) is None


def test_decaf_kernel_build_forwards_use_msa_server(monkeypatch: pytest.MonkeyPatch) -> None:
    from tps_cofolding.evaluation.tps.studies import _kernel_build as kb

    captured: dict[str, object] = {}

    class _Core:
        use_sde = False

    class _Inner:
        core = _Core()
        use_reverse_sde = False

    class _FakeSession:
        boltz_atom_keys = [("A", 1, "CA")]
        session = _Inner()
        use_reverse_sde = False

    def _fake_build_decaf_session(**kwargs: object) -> _FakeSession:
        captured.update(kwargs)
        return _FakeSession()

    class _FakeKernel:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self._schedule_power = 1.0

    monkeypatch.setattr(
        "tps_cofolding.backends.decaf.session.build_decaf_session",
        _fake_build_decaf_session,
    )
    monkeypatch.setattr(
        "tps_cofolding.backends.decaf.kernel.DeCAFKernel",
        _FakeKernel,
    )

    cfg = {
        "system": {"use_msa_server": True, "diffusion_steps": 32},
        "study": {},
    }
    kb.build_live_decaf_score_tempering_kernel(
        cfg,
        yaml_path=Path("data/boltz_yamls/torchmd/chignolin.yaml"),
        device="cpu",
        n_sde_steps=32,
    )
    assert captured.get("use_msa_server") is True


def test_opes_yamls_have_no_score_tempering_mode() -> None:
    studies = Path("data/campaigns/studies")
    for path in sorted(studies.glob("*_opes*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        replicas = data.get("replicas") or {}
        assert replicas.get("mode") != "score_tempering", path.name


def test_score_tempering_yamls_keep_ladder() -> None:
    from scripts.generate_focused_paper_yamls import FOCUSED_SCORE_YAMLS

    for rel in FOCUSED_SCORE_YAMLS.values():
        path = Path("data/campaigns/studies") / rel
        assert path.is_file(), rel
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        replicas = data.get("replicas") or {}
        assert replicas.get("mode") == "score_tempering"
        configs = replicas.get("configs") or []
        assert len(configs) >= 2
        scales = {float(c["score_scale"]) for c in configs}
        assert len(scales) >= 2


def test_focused_targets_have_eval_yaml_mapping() -> None:
    from scripts.slurm.resolve_focused_cell import FOCUSED_EVAL_YAMLS

    root = repo_root()
    for tid in FOCUSED_EVAL_YAMLS:
        spec = require_target(tid, root=root)
        eval_path = root / FOCUSED_EVAL_YAMLS[tid]
        assert eval_path.is_file(), f"missing eval yaml for {tid}"
        cfg = yaml.safe_load(eval_path.read_text(encoding="utf-8"))
        _boltz_yaml_from_eval_cfg(cfg, root=root)
        assert spec.manifest.is_file()


@pytest.mark.parametrize(
    ("model_id", "backend"),
    [
        ("boltz2", "boltz2"),
        ("confornet_phi", "boltz2"),
        ("decaf", "decaf_boltz1"),
        ("of3p", "of3p"),
        ("protenix", "protenix"),
    ],
)
def test_ready_models_have_backend(model_id: str, backend: str) -> None:
    spec = require_ready_model(model_id)
    assert spec.backend == backend
