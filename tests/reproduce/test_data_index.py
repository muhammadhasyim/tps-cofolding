"""The data index ``reproduce/data/index.jsonl`` is well formed and covers every cell of ``reproduce/index.yaml``."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from tps_cofolding.cli import fetch as F

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "reproduce" / "data" / "index.jsonl"
PENDING = ROOT / "reproduce" / "data" / "pending_upload.tsv"
LAYOUT = ROOT / "reproduce" / "data" / "layout.tsv"
KINDS = {"hf", "boltz", "zenodo", "rcsb", "url", "derived", "pending_upload"}
HEX40, HEX64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")


@pytest.fixture(scope="module")
def entries():
    return F.load_index(INDEX)


def test_entries_are_well_formed(entries, tmp_path):
    L = F.Locations.create(tmp_path, analysis=tmp_path / "a", runs=tmp_path / "r", boltz_cache=tmp_path / "b",
                           amaro=tmp_path / "m")
    paths = [e["path"] for e in entries]
    assert len(paths) == len(set(paths)), "a path is listed twice"
    by_path = set(paths)
    for e in entries:
        s = e["source"]
        assert s["kind"] in KINDS, e["path"]
        L.resolve(e["path"])  # relative and below its root
        assert isinstance(e["needed_by"], list) and e["needed_by"], e["path"]
        assert isinstance(e.get("size"), int) and e["size"] >= 0, e["path"]
        assert e["sha256"] is None or HEX64.fullmatch(e["sha256"]), e["path"]
        if e["sha256"] is None:
            assert e.get("note") or e.get("missing"), f"{e['path']}: no checksum and no note why"
        if s["kind"] in ("hf", "boltz"):
            assert HEX40.fullmatch(s["revision"]) and s["remote_path"], e["path"]
        if s["kind"] == "derived":
            assert s["from"] in by_path, e["path"]
        if s["kind"] == "pending_upload":
            assert s["private_path"] and not s["private_path"].startswith("/"), e["path"]
        if e.get("licence"):
            assert e["path"].startswith("{amaro}/"), "only the AMARO weights come with their own terms"


def test_every_cell_has_its_inputs_and_the_weights(entries):
    cells = yaml.safe_load((ROOT / "reproduce" / "index.yaml").read_text())["cells"]
    for c in cells:
        key = f"cell:{c['case']}/{c['target']}/{c['method']}"
        mine = [e for e in entries if key in e["needed_by"]]
        assert any(e["path"] == "{boltz_cache}/boltz2_conf.ckpt" for e in mine), key
        assert any("/processed/manifest.json" in e["path"] for e in mine), f"{key}: no prepared input"
        campaign = (ROOT / c["campaign"]).read_text()
        for named in set(re.findall(r"reproduce/data/[^\s'\"]+\.(?:npz|json)", campaign)):
            assert any(e["path"] == named for e in mine), f"{key}: {named} is not in the index"


def test_pending_files_are_listed_for_upload(entries):
    pending = {e["path"] for e in entries if e["source"]["kind"] == "pending_upload"}
    if not PENDING.exists():
        assert not pending, "files are pending but reproduce/data/pending_upload.tsv is missing"
        return
    rows = [line.split("\t") for line in PENDING.read_text().splitlines() if line and not line.startswith("#")]
    assert rows[0][:4] == ["path", "size", "sha256", "private_path"]
    assert {r[0] for r in rows[1:]} == pending


def test_layout_record_matches_the_index(entries):
    """Every `hf` entry of the paper's dataset is a row of reproduce/data/layout.tsv, at the recorded revision, below
    paper/, with the recorded size and checksum; every row is such an entry; no entry reads a tar member any more."""
    lines = LAYOUT.read_text().splitlines()
    head = dict(line[1:].split() for line in lines if line.startswith("#") and len(line[1:].split()) == 2
                and line[1:].split()[0] in ("repo_id", "revision"))
    rows = [line.split("\t") for line in lines if line and not line.startswith("#")]
    assert rows[0] == ["path", "size", "sha256", "remote_path", "old_revision", "old_remote_path", "old_member"]
    assert all(len(r) == 7 for r in rows[1:])
    record = {r[0]: r for r in rows[1:]}
    assert len(record) == len(rows) - 1, "a path is listed twice"
    assert HEX40.fullmatch(head["revision"])
    mine = {e["path"]: e for e in entries if e["source"]["kind"] == "hf" and e["source"]["repo_id"] == head["repo_id"]}
    assert set(record) == set(mine)
    remote = [r[3] for r in record.values()]
    assert len(set(remote)) == len(remote), "two entries share a remote file"
    for path, (_, size, sha, remote_path, old_revision, old_remote, _member) in record.items():
        e = mine[path]
        assert e["source"] == {"kind": "hf", "repo_id": head["repo_id"], "revision": head["revision"],
                               "remote_path": remote_path}, path
        assert remote_path.startswith("paper/"), path
        assert (e["size"], e["sha256"]) == (int(size), sha), path
        assert HEX40.fullmatch(old_revision) and old_remote, path
    assert not any(e["source"].get("member") for e in entries)
