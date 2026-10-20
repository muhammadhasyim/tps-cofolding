"""Progress-report pipeline on a tiny synthetic run root: config, cell state, sampler labels, page build.

Nothing here touches the real outputs or runs the FES passes; the builder is called with
``skip_convergence`` and ``skip_fes``.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.progress_report import assemble  # noqa: E402
from scripts.progress_report import build_progress_report as bpr  # noqa: E402
from scripts.progress_report import cell_state  # noqa: E402
from scripts.progress_report.check_page import check  # noqa: E402
from scripts.progress_report.common import (  # noqa: E402
    DEFAULT_RUN_SETS,
    load_run_sets,
    sampler_info,
    set_started,
)

FIXTURE_ROOT = "outputs/fixture_ablation"


def _write_cell(
    repo: Path,
    root: str,
    target: str = "mek1",
    method: str = "iid",
    integrator: str | None = "heun",
    params: dict | None = None,
    round_: int = 250,
    age_s: float = 0.0,
) -> Path:
    cell = repo / root / target / method
    ck = cell / "checkpoints" / "step_000000000250-abc"
    ck.mkdir(parents=True)
    compat: dict = {"kernel_integrator": integrator}
    if params is not None:
        compat["sampler_params"] = params
    (ck / "manifest.json").write_text(json.dumps({"compatibility": compat}))
    occ = cell / "occupancy.json"
    occ.write_text(json.dumps({"completed_round": round_, "frozen": False}))
    if age_s:
        t = time.time() - age_s
        import os

        os.utime(occ, (t, t))
    return cell


def _config(tmp_path: Path, extra_sets: list[dict] | None = None) -> Path:
    sets = [
        {"key": "fix", "label": "Fixture run", "ablation_roots": [FIXTURE_ROOT], "rnp_root": None, "sampler": "churn Euler", "note": "fixture"},
        {"key": "later", "label": "Later run", "ablation_roots": ["outputs/does_not_exist"], "rnp_root": "outputs/also_missing", "sampler": "AF3 Algorithm 18"},
    ] + (extra_sets or [])
    p = tmp_path / "run_sets.json"
    p.write_text(json.dumps({"sets": sets}))
    return p


def test_shipped_config_lists_run_set_3_only():
    """The page reports run set 3 alone (user, 3 Oct); the earlier sets stay on disk and in run_sets_archived.json."""
    sets = load_run_sets(DEFAULT_RUN_SETS)
    assert [s.key for s in sets] == ["af3", "af3_nofreeze", "af3_cn1", "eftu_switch", "antibody"]
    af3, _, cn1, eftu, antibody = sets
    # the EF-Tu switch study (17 Oct 2026): five conditions, cells queued as ab_{target}_{method}
    assert eftu.targets == ("eftu_apo", "eftu_gnp", "eftu_gdp", "eftu_ternary", "eftu_aurodox")
    assert eftu.cell_job_pattern == "ab_{target}_{method}"
    # the antibody studies (19 Oct 2026): the rituximab Fv and IgG1 plus the NISTmAb rigid-H3 control
    assert antibody.targets == ("rituximab_fv", "nistmab_fv", "rituximab_igg1")
    assert antibody.cell_job_pattern == "ab_{target}_{method}"
    # ConforNet network 1 (the pair's inward-facing steer) on the six ConforNet targets, queued as ab_{target}_{method}_cn1.
    assert cn1.targets == ("PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG")
    assert cn1.cell_job_pattern == "ab_{target}_{method}_cn1" and cn1.rnp_root is None
    assert af3.targets == ()
    # Set 3 runs from the worktree until the branch lands, so the file lists its root both
    # under the main checkout and as the worktree's absolute path. Once the tree has moved
    # and the worktree path is an alias, load_run_sets keeps one spelling (distinct_roots).
    raw = {s["key"]: s for s in json.loads(DEFAULT_RUN_SETS.read_text())["sets"]}
    assert "outputs/ablation_5x11_af3" in raw["af3"]["ablation_roots"]
    assert all(r.endswith("outputs/ablation_5x11_af3") for r in af3.ablation_roots)
    assert af3.rnp_root.endswith("outputs/rnp_duality_af3_exact")  # the exact-score reruns (14 Oct 2026)
    assert af3.sampler
    archived = json.loads(DEFAULT_RUN_SETS.with_name("run_sets_archived.json").read_text())
    assert [s["key"] for s in archived["sets"]] == ["archive", "current"]


def test_page_text_speaks_of_the_one_run_set_only(tmp_path):
    """No sentence, risk row or template paragraph refers to a run set the page does not show."""
    repo = tmp_path / "repo"
    root = "outputs/ablation_5x11_af3"
    _write_cell(repo, root, "mek1", "iid", "af3", {"align_to_denoised": True, "eta": 1.5})
    _write_cell(repo, root, "PF0708", "iid", "af3", {"align_to_denoised": False, "eta": 1.5})
    cfg = tmp_path / "run_sets.json"
    cfg.write_text(json.dumps({"sets": [
        {"key": "af3", "label": "Run set 3 (Algorithm 18)", "ablation_roots": [root], "rnp_root": "outputs/rnp_duality_af3", "sampler": "AF3 Algorithm 18"},
    ]}))
    page = bpr.build(repo, load_run_sets(cfg), tmp_path / "out", skip_convergence=True, skip_fes=True)
    data = _data_of(page)
    text = " ".join(data["findings"] + data["s2text"] + data["s3text"] + [c for row in data["risks"] for c in row] + [data["pilot"]])
    html = page.read_text(encoding="utf-8")
    for stale in ("run set 2", "Run set 2", "set 2 ", "Set 2 ", "sets 1 and 2", "Sets 1 and 2", "earlier run", "other run sets", "three run sets", "29 Sep", "current run"):
        assert stale not in text, stale
        assert stale not in html, stale
    assert any("ConforNet i.i.d." in t for t in data["s2text"])
    assert check(page) == []


def test_only_filter_and_unknown_key(tmp_path):
    cfg = _config(tmp_path)
    assert [s.key for s in load_run_sets(cfg, ["later"])] == ["later"]
    with pytest.raises(ValueError):
        load_run_sets(cfg, ["nope"])


@pytest.mark.parametrize(
    ("integrator", "params", "label"),
    [
        ("heun", None, "churn Euler · η 1.5"),
        ("heun_churn", None, "churn Heun"),
        ("stochastic_heun", None, "stoch. Heun"),
        ("reverse_sde_euler", None, "rev-SDE Euler"),
        ("af3", {"align_to_denoised": True, "eta": 1.5}, "AF3 · align on · η 1.5"),
        ("af3", {"align_to_denoised": False, "eta": 1.0}, "AF3 · align off · η 1"),
        ("something_new", None, "something_new"),
    ],
)
def test_sampler_labels(integrator, params, label):
    assert sampler_info(integrator, params)["label"] == label


def test_cell_state_reports_round_and_sampler(tmp_path):
    _write_cell(tmp_path, FIXTURE_ROOT)
    rec = cell_state.cell_record(tmp_path / FIXTURE_ROOT / "mek1" / "iid", time.time())
    assert rec["exists"] and rec["round"] == 250 and rec["checkpoint_round"] == 250
    assert rec["sampler"]["integrator"] == "heun"
    assert rec["sampler"]["label"].startswith("churn Euler")
    assert cell_state.classify(rec, frozen=False) == "running"
    assert cell_state.classify(rec, frozen=True) == "archived"


def test_cell_state_classes(tmp_path):
    old = _write_cell(tmp_path, FIXTURE_ROOT, "mek1", "iid", age_s=3 * 3600)
    early = _write_cell(tmp_path, FIXTURE_ROOT, "mek1", "opes_metad", round_=4, age_s=3 * 3600)
    now = time.time()
    assert cell_state.classify(cell_state.cell_record(old, now), False) == "stopped"
    assert cell_state.classify(cell_state.cell_record(early, now), False) == "early"
    assert cell_state.classify(cell_state.cell_record(tmp_path / "nowhere", now), False) == "none"


def test_sampler_read_from_newest_manifest_and_mixed(tmp_path):
    cell = _write_cell(tmp_path, FIXTURE_ROOT, integrator="heun")
    newer = cell / "checkpoints" / "step_000000000500-def"
    newer.mkdir()
    (newer / "manifest.json").write_text(
        json.dumps({"compatibility": {"kernel_integrator": "af3", "sampler_params": {"align_to_denoised": False, "eta": 1.5}}})
    )
    got = cell_state.read_samplers(cell / "checkpoints")
    assert got["integrator"] == "af3" and got["align"] is False and got["eta"] == 1.5
    assert len(got["mixed"]) == 2
    assert cell_state.read_samplers(tmp_path / "no_checkpoints") is None


def test_set_started_and_missing_root(tmp_path):
    _write_cell(tmp_path, FIXTURE_ROOT)
    fix, later = load_run_sets(_config(tmp_path))
    assert set_started(tmp_path, fix) and not set_started(tmp_path, later)
    st = cell_state.set_state(tmp_path, later)
    assert st["started"] is False and not any(c["exists"] for c in st["cells"].values())
    assert st["rnp"]["rnp_8a3a_kyr"]["state"] == "none"


def _data_of(page: Path) -> dict:
    html = page.read_text(encoding="utf-8")
    blob = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1)
    return json.loads(blob.replace("<\\/", "</"))


def test_build_page_with_fixture_and_not_started_sets(tmp_path):
    repo = tmp_path / "repo"
    _write_cell(repo, FIXTURE_ROOT, "mek1", "iid", "heun")
    _write_cell(repo, FIXTURE_ROOT, "mek1", "opes_metad", "af3", {"align_to_denoised": True, "eta": 1.5}, round_=10, age_s=2 * 3600)
    out = tmp_path / "out"
    page = bpr.build(repo, load_run_sets(_config(tmp_path)), out, skip_convergence=True, skip_fes=True)
    assert page.is_file()
    data = _data_of(page)

    sets = {s["key"]: s for s in data["sets"]}
    assert list(sets) == ["fix", "later"]
    assert sets["fix"]["started"] and sets["fix"]["status"] == "running"
    assert sets["later"]["started"] is False and sets["later"]["status"] == "not started"
    assert sets["fix"]["sampler"] == "churn Euler"

    fix_cells = data["cells"]["fix"]
    assert fix_cells["mek1/iid"]["round"] == 250 and fix_cells["mek1/iid"]["state"] == "running"
    assert fix_cells["mek1/iid"]["sampler"]["integrator"] == "heun"
    assert fix_cells["mek1/opes_metad"]["state"] == "early"
    assert fix_cells["mek1/opes_metad"]["sampler"]["label"] == "AF3 · align on · η 1.5"
    assert fix_cells["kinase/iid"]["state"] == "none"
    assert all(c["state"] == "none" for c in data["cells"]["later"].values())
    assert data["conv_status"] == {"fix": "skipped", "later": "not started"}
    # the per-cell surfaces live in a file the page fetches at load, not in the page itself
    assert data["fes_external"] == assemble.CELLS_PAGE_FILE
    cells = json.loads((out / assemble.CELLS_PAGE_FILE).read_text())
    assert sorted(cells) == ["fes", "fes_comp"]
    assert cells["fes"] == {} and not cells["fes_comp"].get("cells")
    assert "fes" not in data and data["rnp"] == {}
    assert data["df_series"]["later"] == [] and data["summary"]["later"] == []
    # nothing quoting the missing sets survives
    assert data["findings"] == [] or all("current run" not in f for f in data["findings"])
    assert check(page) == []


def test_build_with_only_missing_roots_does_not_crash(tmp_path):
    out = tmp_path / "out"
    page = bpr.build(tmp_path / "no_such_repo", load_run_sets(_config(tmp_path)), out, skip_convergence=False, skip_fes=False)
    data = _data_of(page)
    assert [s["status"] for s in data["sets"]] == ["not started", "not started"]
    assert set(data["conv_status"].values()) == {"not started"}
    assert check(page) == []


def test_cli_main_sets_filter(tmp_path):
    repo = tmp_path / "repo"
    _write_cell(repo, FIXTURE_ROOT)
    out = tmp_path / "out"
    rc = bpr.main(
        ["--repo-root", str(repo), "--run-sets", str(_config(tmp_path)), "--out-dir", str(out), "--skip-convergence", "--skip-fes", "--sets", "fix"]
    )
    assert rc == 0
    assert [s["key"] for s in _data_of(out / bpr.PAGE_NAME)["sets"]] == ["fix"]


def test_merge_convergence_keeps_furthest_root(tmp_path):
    def part(name: str, rows: list[tuple[str, str, int]]) -> Path:
        d = tmp_path / name
        d.mkdir()
        for target, method, rnd in rows:
            (d / target).mkdir(exist_ok=True)
            (d / target / f"{method}.json").write_text(json.dumps({"round_now": rnd, "from": name}))
        (d / "summary.json").write_text(
            json.dumps([{"target": t, "method": m, "round_now": r, "from": name} for t, m, r in rows])
        )
        return d

    a = part("a", [("mek1", "iid", 250), ("mek1", "opes_metad", 300)])
    b = part("b", [("mek1", "iid", 500), ("cryptic", "iid", 100), ("mek1", "opes_metad", 300)])
    out = tmp_path / "merged"
    out.mkdir()
    bpr._merge_convergence([a, b], out)
    rows = {(r["target"], r["method"]): r for r in json.loads((out / "summary.json").read_text())}
    assert rows["mek1", "iid"]["from"] == "b" and rows["mek1", "iid"]["round_now"] == 500
    assert rows["mek1", "opes_metad"]["from"] == "a"  # a tie keeps the earlier root
    assert rows["cryptic", "iid"]["from"] == "b"
    assert json.loads((out / "mek1" / "iid.json").read_text())["from"] == "b"


def test_a_cell_dead_for_a_day_is_stopped_not_early(tmp_path):
    """'early' flags a job that died young; one dead since yesterday is superseded."""
    dead = _write_cell(tmp_path, FIXTURE_ROOT, "1a9u", "composite_metad", round_=7, age_s=30 * 3600)
    assert cell_state.classify(cell_state.cell_record(dead, time.time()), False) == "stopped"


def test_pending_array_tasks_show_as_queued(tmp_path, monkeypatch):
    """A set whose launcher array has a pending task for a cell shows that cell queued."""
    from scripts.progress_report.common import RunSet

    _write_cell(tmp_path, FIXTURE_ROOT, "mek1", "iid")
    rs = RunSet(key="fix", label="f", ablation_roots=(FIXTURE_ROOT,), job_name="ablation_5x11_af3")
    # 1a9u/iid is array index 10 (5 methods per target, 1a9u third); kinase/opes_metad is 16.
    monkeypatch.setattr(cell_state, "_pending_array_tasks", lambda job_name: {10, 16} if job_name == "ablation_5x11_af3" else set())
    st = cell_state.set_state(tmp_path, rs)
    assert st["cells"]["1a9u/iid"]["state"] == "queue"
    assert st["cells"]["kinase/opes_metad"]["state"] == "queue"
    assert st["cells"]["mek1/iid"]["state"] == "running"
    assert st["cells"]["cryptic/iid"]["state"] == "none"


def test_run_set_log_dirs_are_loaded(tmp_path):
    p = _config(tmp_path, [{"key": "wt", "label": "w", "ablation_roots": ["/abs/root"], "log_dirs": ["/abs/logs/slurm"], "job_name": "ablation_5x11_af3"}])
    by = {s.key: s for s in load_run_sets(p)}
    assert by["wt"].log_dirs == ("/abs/logs/slurm",)
    assert by["wt"].job_name == "ablation_5x11_af3"
    assert by["fix"].log_dirs == () and by["fix"].job_name is None


def test_pending_jobs_named_per_cell_show_as_queued(tmp_path, monkeypatch):
    """Composite and Runs N' Poses cells are single jobs named per cell, not array tasks."""
    from scripts.progress_report.common import RunSet

    _write_cell(tmp_path, FIXTURE_ROOT, "1a9u", "composite_metad", round_=1, age_s=2 * 3600)  # failed first attempt
    rs = RunSet(
        key="fix", label="f", ablation_roots=(FIXTURE_ROOT,), rnp_root="outputs/rnp_fixture",
        cell_job_pattern="ab_{target}_{method}_tilt", rnp_job_pattern="{name}_tilt",
    )
    monkeypatch.setattr(cell_state, "_pending_array_tasks", lambda job_name: set())
    monkeypatch.setattr(
        cell_state, "_pending_job_names",
        lambda: {"ab_1a9u_composite_metad_tilt", "ab_kinase_composite_explore_tilt", "rnp_8c3u_t9c_tilt"},
    )
    # the live queue may hold real jobs with these names (ab_kinase_composite_metad_tilt runs on 18 Oct)
    monkeypatch.setattr(cell_state, "_running_job_names", lambda: set())
    st = cell_state.set_state(tmp_path, rs)
    assert st["cells"]["1a9u/composite_metad"]["state"] == "requeue"  # it has output from a first attempt
    assert st["cells"]["kinase/composite_explore"]["state"] == "queue"
    assert st["cells"]["kinase/composite_metad"]["state"] == "none"
    assert st["rnp"]["rnp_8c3u_t9c"]["state"] == "queue"
    assert st["rnp"]["rnp_8a3a_kyr"]["state"] == "none"


def test_fes_axes_are_the_bias_cvs_found_by_name_in_the_dump():
    """A dump whose columns are in another order is read by name; an old dump keeps its own axes."""
    from scripts.progress_report import fes2d

    stored = ["ligand_rmsd_xtal", "ligand_pocket_dist", "lddt_pli_xtal", "ligand_contacts"]
    assert fes2d._axes(stored, ["ligand_rmsd_xtal", "ligand_contacts"]) == (0, 3, "ligand_rmsd_xtal", "ligand_contacts")
    old = ["ligand_rmsd", "ligand_contacts", "rmsd_to_bound"]
    assert fes2d._axes(old, ["ligand_rmsd_xtal", "ligand_contacts"]) == (0, 1, "ligand_rmsd", "ligand_contacts")


def test_a_stopped_cell_with_a_pending_job_is_requeued_not_merely_queued(tmp_path, monkeypatch):
    """'queued' is a cell that never ran; a cell that stopped and has a job pending reads 'stopped, requeued'."""
    from scripts.progress_report.common import RunSet

    _write_cell(tmp_path, FIXTURE_ROOT, "mek1", "iid", round_=1324, age_s=5 * 3600)
    rs = RunSet(key="fix", label="f", ablation_roots=(FIXTURE_ROOT,), job_name="ablation_5x11_af3")
    monkeypatch.setattr(cell_state, "_pending_array_tasks", lambda job_name: {5, 10})  # mek1/iid, 1a9u/iid
    st = cell_state.set_state(tmp_path, rs)
    assert st["cells"]["mek1/iid"]["state"] == "requeue"
    assert st["cells"]["mek1/iid"]["round"] == 1324
    assert st["cells"]["1a9u/iid"]["state"] == "queue"


def test_findings_quote_the_methods_that_have_numbers():
    """A restarted Explore cell must not silence the findings of the methods that do have numbers."""
    from scripts.progress_report.assemble import findings_text

    cur = {
        ("mek1", "iid"): {"dF": 1.25, "round_now": 1311},
        ("mek1", "opes_metad"): {"dF": 1.31, "round_now": 3083},
        ("mek1", "composite_metad"): {"dF": 1.02, "round_now": 750},
    }
    resolved = {
        ("mek1", "af3", "iid"): {2: (1943, 4.7), 3: (1288, 3.9)},
        ("mek1", "af3", "opes_metad"): {2: (2470, 20.6), 3: (1453, 17.2)},
        ("mek1", "af3", "composite_metad"): {2: (463, 10.0), 3: (73, 5.9)},
    }
    fes = {"mek1": {"cells": {"af3": {
        "iid": {"ess_total": 116416.0}, "opes_metad": {"ess_total": 124587.3}, "composite_metad": {"ess_total": 7162.2},
    }}}}
    out = findings_text(cur, fes, resolved, "af3")
    text = " ".join(out)
    assert "1.25 kBT (i.i.d.)" in text and "1.31 kBT (OPES MetaD)" in text and "1.02 kBT (Composite MetaD, round 750)" in text
    assert "1943 bins up to 4.7 kBT (i.i.d.)" in text and "2470 bins up to 20.6 kBT (OPES MetaD)" in text
    assert "116,416 (i.i.d.)" in text and "7,162 (Composite MetaD)" in text
    assert "Explore" not in text
    assert findings_text({}, {}, {}, "af3") == []


def test_a_set_restricted_to_targets_reports_only_those_cells(tmp_path, monkeypatch):
    """The vanilla OpenFold3 twins exist for the six ConforNet targets only."""
    import scripts.progress_report.cell_state as cs

    repo = tmp_path / "repo"
    _write_cell(repo, "outputs/main", "PF0708", "iid", "af3", {"align_to_denoised": False, "eta": 1.5})
    _write_cell(repo, "outputs/vanilla", "PF0708", "iid", "af3", {"align_to_denoised": False, "eta": 1.5})
    cfg = tmp_path / "run_sets.json"
    cfg.write_text(json.dumps({"sets": [
        {"key": "af3", "label": "Run set 3", "ablation_roots": ["outputs/main"], "sampler": "AF3 Algorithm 18"},
        {"key": "of3_vanilla", "label": "Vanilla OpenFold3 twins", "ablation_roots": ["outputs/vanilla"], "sampler": "AF3 Algorithm 18",
         "targets": ["PF0708", "mdfA"], "cell_job_pattern": "ab_{target}_{method}_vanilla", "of3p_label": "vanilla OpenFold3"},
    ]}))
    monkeypatch.setattr(cs, "_pending_job_names", lambda: {"ab_mdfA_iid_vanilla", "ab_mek1_iid_vanilla"})
    page = bpr.build(repo, load_run_sets(cfg), tmp_path / "out", skip_convergence=True, skip_fes=True)
    data = _data_of(page)
    cells = data["cells"]["of3_vanilla"]
    assert sorted({k.split("/")[0] for k in cells}) == ["PF0708", "mdfA"]
    assert cells["PF0708/iid"]["state"] == "running" and cells["mdfA/iid"]["state"] == "queue"
    meta = {s["key"]: s for s in data["sets"]}["of3_vanilla"]
    assert meta["targets"] == ["PF0708", "mdfA"] and meta["of3p_label"] == "vanilla OpenFold3"
    twin = [t for t in data["s2text"] if "Vanilla OpenFold3 twins" in t]
    assert len(twin) == 1 and "1 running" in twin[0] and "1 queued" in twin[0]
    # methods never submitted for the twin set are not counted as cells
    assert "Of 2 submitted cells" in twin[0]
    assert check(page) == []


def test_added_boltz_target_follows_the_matrix_and_finds_its_campaigns():
    """p38_gg5 (two-site ligand) is a page target without moving the matrix's array indices."""
    from scripts.ablation_matrix import TARGETS as MATRIX_TARGETS
    from scripts.progress_report.common import EXTRA_BOLTZ_TARGETS, METHODS, TARGETS
    from scripts.progress_report.fes2d import campaign_yaml_for

    assert TARGETS[: len(MATRIX_TARGETS)] == MATRIX_TARGETS and TARGETS[len(MATRIX_TARGETS):] == EXTRA_BOLTZ_TARGETS
    for t in EXTRA_BOLTZ_TARGETS:
        for m in METHODS:
            assert campaign_yaml_for(t, m).is_file(), (t, m)
    assert set(EXTRA_BOLTZ_TARGETS) == {"p38_gg5", "p38_sb2_gg5", "p38_apo"}
    assert campaign_yaml_for("mek1", "iid").name == "oneopes_mek1_fzc_iid.yaml"


def test_campaign_config_flatten_and_derived():
    from scripts.progress_report.campaign_config import derived, flatten

    cfg = {
        "bias": {"method": "opes_explore", "params": {"barrier": 40.0, "sigma_min": [0.03, 0.0007]}},
        "study": {"fes": {"dump_grid_min": list(range(12))}},
        "replicas": {"configs": [{"n_walkers": 37, "score_scale": 1.0}, {"n_walkers": 1, "score_scale": 0.99},
                                 {"n_walkers": 1, "score_scale": 0.8, "multithermal_temp_max": 350.0}]},
    }
    flat = flatten(cfg)
    assert flat["bias.method"] == "opes_explore" and flat["bias.params.barrier"] == "40"
    assert flat["bias.params.sigma_min"] == "[0.03, 0.0007]"
    assert flat["study.fes.dump_grid_min"] == "[12: 0 … 11]"
    assert flat["replicas.configs[].count"] == "3"
    assert flat["replicas.configs[].n_walkers"] == "1 … 37"
    assert flat["replicas.configs[].multithermal_temp_max"] == "350 (2 unset)"
    d = derived(cfg)
    assert d == {"derived.rungs": "3", "derived.walkers_total": "39", "derived.walkers_rung0": "37",
                 "derived.score_scale_span": "1 → 0.8"}
