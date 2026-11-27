"""``tps-cofolding fetch`` against a local index and a local server: no network."""
from __future__ import annotations

import hashlib
import http.server
import io
import json
import tarfile
import threading
from pathlib import Path

import pytest

from tps_cofolding.cli import fetch as F


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Handler(http.server.BaseHTTPRequestHandler):
    """Serves the files of ``self.server.root`` by URL path (query ignored), with single byte ranges."""

    def log_message(self, *args):  # quiet
        pass

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        f = self.server.root / path.lstrip("/")
        self.server.requests.append((path, self.headers.get("Range")))
        if not f.is_file():
            self.send_error(404)
            return
        data = f.read_bytes()
        rng = self.headers.get("Range")
        if rng and self.server.ranges:
            start, _, end = rng.removeprefix("bytes=").partition("-")
            start = int(start)
            end = int(end) if end else len(data) - 1
            body = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.server.served += len(body)
        self.wfile.write(body)


@pytest.fixture()
def server(tmp_path, monkeypatch):
    root = tmp_path / "served"
    root.mkdir()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.root, httpd.requests, httpd.served, httpd.ranges = root, [], 0, True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    monkeypatch.setenv("HF_ENDPOINT", base)
    monkeypatch.setenv("TPS_FETCH_ZENODO_URL", base + "/zenodo")
    monkeypatch.setenv("TPS_FETCH_RCSB_URL", base + "/rcsb")
    monkeypatch.delenv("TPS_PAPER_ANALYSIS", raising=False)
    monkeypatch.delenv("TPS_PAPER_RUNS", raising=False)
    httpd.base = base
    yield httpd
    httpd.shutdown()


def put(server, rel: str, data: bytes) -> None:
    p = server.root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def hf_entry(path: str, remote: str, data: bytes, **source) -> dict:
    return {"path": path, "source": {"kind": "hf", "repo_id": "o/d", "revision": "a" * 40, "remote_path": remote, **source},
            "sha256": sha(data), "size": len(data), "needed_by": ["cell:matrix/chignolin/iid", "landscapes:cache"],
            "tier": "data"}


def write_index(path: Path, entries: list[dict]) -> Path:
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    return path


def locs(tmp_path) -> F.Locations:
    return F.Locations.create(tmp_path / "repo", analysis=tmp_path / "analysis", runs=tmp_path / "runs",
                              boltz_cache=tmp_path / "boltz", amaro=tmp_path / "amaro")


def test_whole_file_is_fetched_checked_and_kept(server, tmp_path):
    data = b"x" * 5000
    put(server, f"datasets/o/d/resolve/{'a' * 40}/cache/a.npz", data)
    entry = hf_entry("reproduce/data/a.npz", "cache/a.npz", data)
    L = locs(tmp_path)
    [o] = F.fetch_entries([entry], L, use_hub=False, echo=lambda m: None)
    assert o.status == "fetched" and (tmp_path / "repo/reproduce/data/a.npz").read_bytes() == data
    assert not (tmp_path / "repo/reproduce/data/a.npz.part").exists()
    [o] = F.fetch_entries([entry], L, use_hub=False, echo=lambda m: None)
    assert o.status == "present"


def test_a_different_file_in_place_is_kept_unless_forced(server, tmp_path):
    data = b"good" * 100
    put(server, f"datasets/o/d/resolve/{'a' * 40}/f.bin", data)
    entry = hf_entry("{analysis}/f.bin", "f.bin", data)
    L = locs(tmp_path)
    target = tmp_path / "analysis/f.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"bad!" * 100)
    [o] = F.fetch_entries([entry], L, use_hub=False, echo=lambda m: None)
    assert o.status == "conflict" and target.read_bytes() == b"bad!" * 100
    [o] = F.fetch_entries([entry], L, use_hub=False, force=True, echo=lambda m: None)
    assert o.status == "fetched" and target.read_bytes() == data


def test_partial_download_resumes_with_a_range_request(server, tmp_path):
    data = bytes(range(256)) * 400
    put(server, "zenodo/records/7/files/t.parquet", data)
    entry = {"path": "{runs}/t.parquet", "source": {"kind": "zenodo", "record": "7", "file": "t.parquet"},
             "sha256": sha(data), "size": len(data), "needed_by": ["runs_n_poses:scores"]}
    target = tmp_path / "runs/t.parquet"
    target.parent.mkdir(parents=True)
    (target.parent / "t.parquet.part").write_bytes(data[:30000])
    [o] = F.fetch_entries([entry], locs(tmp_path), use_hub=False, echo=lambda m: None)
    assert o.status == "fetched" and target.read_bytes() == data
    assert server.requests[-1][1] == f"bytes=30000-{len(data) - 1}" and server.served == len(data) - 30000


def test_server_without_ranges_restarts_the_part(server, tmp_path):
    server.ranges = False
    data = b"abcdefgh" * 1000
    put(server, "rcsb/1ABC.cif", data)
    entry = {"path": "reproduce/data/deposited/1ABC.cif", "source": {"kind": "rcsb", "pdb_id": "1abc", "format": "cif"},
             "sha256": sha(data), "size": len(data), "needed_by": ["experiment:deposited"]}
    part = tmp_path / "repo/reproduce/data/deposited/1ABC.cif.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(data[:100])
    [o] = F.fetch_entries([entry], locs(tmp_path), use_hub=False, echo=lambda m: None)
    assert o.status == "fetched" and (tmp_path / "repo/reproduce/data/deposited/1ABC.cif").read_bytes() == data


def _shard(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_a_tar_member_is_read_from_the_stream(server, tmp_path):
    members = {"1-aaa": b"first" * 300, "2-bbb": b"second member" * 200, "3-ccc": b"third"}
    shard = _shard(members)
    put(server, f"datasets/o/d/resolve/{'a' * 40}/packs/s.tar", shard)
    entry = hf_entry("{analysis}/landscape_cells/c.npz", "packs/s.tar", members["2-bbb"], member="2-bbb",
                     archive_size=len(shard))
    [o] = F.fetch_entries([entry], locs(tmp_path), use_hub=False, echo=lambda m: None)
    assert o.status == "fetched"
    folder = tmp_path / "analysis/landscape_cells"
    assert (folder / "c.npz").read_bytes() == members["2-bbb"]
    assert sorted(p.name for p in folder.iterdir()) == ["c.npz"]  # nothing of the shard is left on disk


def test_a_tar_member_with_a_known_offset_is_read_by_range(server, tmp_path):
    members = {"m1": b"A" * 1500, "m2": b"B" * 700}
    shard = _shard(members)
    offset = shard.index(b"B" * 700)
    put(server, f"datasets/o/d/resolve/{'a' * 40}/packs/s.tar", shard)
    entry = hf_entry("reproduce/data/m2.bin", "packs/s.tar", members["m2"], member="m2", offset=offset)
    [o] = F.fetch_entries([entry], locs(tmp_path), use_hub=False, echo=lambda m: None)
    assert o.status == "fetched" and server.served == 700
    assert server.requests[-1][1] == f"bytes={offset}-{offset + 699}"


def test_a_download_that_disagrees_with_the_index_is_removed(server, tmp_path):
    put(server, f"datasets/o/d/resolve/{'a' * 40}/x.bin", b"tampered")
    entry = hf_entry("reproduce/data/x.bin", "x.bin", b"original")
    [o] = F.fetch_entries([entry], locs(tmp_path), use_hub=False, echo=lambda m: None)
    assert o.status == "failed"
    assert not list((tmp_path / "repo/reproduce/data").iterdir())


def test_file_urls_pending_and_licensed_entries(tmp_path):
    src = tmp_path / "local.bin"
    src.write_bytes(b"local file")
    entries = [
        {"path": "reproduce/data/local.bin", "source": {"kind": "url", "url": src.as_uri()}, "sha256": sha(b"local file"),
         "size": 10, "needed_by": ["cell:activation/src_activation/opes_metad"]},
        {"path": "reproduce/data/later.npz", "source": {"kind": "pending_upload", "private_path": "cache/x.npz"},
         "sha256": "0" * 64, "size": 3, "needed_by": ["cell:activation/src_activation/opes_metad"]},
        {"path": "{amaro}/amaro.ckpt", "source": {"kind": "url", "url": src.as_uri()}, "sha256": sha(b"local file"),
         "size": 10, "licence": "CC BY-NC-ND 4.0", "needed_by": ["cell:runs_n_poses/rnp_8a3a/composite_metad"]},
    ]
    L = locs(tmp_path)
    out = {o.entry["path"]: o.status for o in F.fetch_entries(entries, L, use_hub=False, echo=lambda m: None)}
    assert out == {"reproduce/data/local.bin": "fetched", "reproduce/data/later.npz": "pending",
                   "{amaro}/amaro.ckpt": "needs-licence"}
    [o] = F.fetch_entries(entries[2:], L, use_hub=False, accept_licence=True, echo=lambda m: None)
    assert o.status == "fetched" and (tmp_path / "amaro/amaro.ckpt").read_bytes() == b"local file"


def test_selection_by_cell_case_and_command_brings_derived_parents():
    entries = [
        {"path": "a", "source": {"kind": "url", "url": "u"}, "needed_by": ["cell:matrix/chignolin/iid"]},
        {"path": "b", "source": {"kind": "url", "url": "u"}, "needed_by": ["cell:p38_two_site/p38a_apo/iid"], "tier": "data"},
        {"path": "c", "source": {"kind": "url", "url": "u"}, "needed_by": ["landscapes:analyze"], "tier": "product"},
        {"path": "p", "source": {"kind": "zenodo", "record": "1", "file": "x"}, "needed_by": []},
        {"path": "d", "source": {"kind": "derived", "from": "p", "query_system": "q"},
         "needed_by": ["cell:runs_n_poses/rnp_8a3a/composite_metad"]},
    ]
    paths = lambda chosen: [e["path"] for e in chosen]  # noqa: E731
    assert paths(F.select(entries, cells=["chignolin/*"])) == ["a"]
    assert paths(F.select(entries, cells=["p38a_apo"])) == ["b"]
    assert paths(F.select(entries, cases=["p38_two_site"])) == ["b"]
    assert paths(F.select(entries, commands=["landscapes"])) == ["c"]
    assert paths(F.select(entries, commands=["landscapes:cache"])) == []
    assert paths(F.select(entries, cases=["runs_n_poses"])) == ["p", "d"]
    assert paths(F.select(entries, everything=True, tiers=["data"])) == ["b"]
    assert len(F.select(entries, everything=True)) == 5


def test_locations_keep_paths_below_their_roots(tmp_path):
    L = locs(tmp_path)
    assert L.resolve("{runs}/ablation_5x11_af3/x") == tmp_path / "runs/ablation_5x11_af3/x"
    assert L.resolve("reproduce/data/y") == tmp_path / "repo/reproduce/data/y"
    for bad in ("../x", "{runs}/../x", "/etc/passwd", "{elsewhere}/x"):
        with pytest.raises(F.FetchError):
            L.resolve(bad)


def test_derived_neighbour_table(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    table = pa.table({"query_system": ["q1", "q2", "q1", "q1"], "target_system": ["t1", "t2", "t3", "t4"],
                      "score": [1.0, 9.0, 3.0, None]})
    pq.write_table(table, tmp_path / "all.parquet")
    expected = b"query_system,target_system,score\nq1,t3,3.0\nq1,t1,1.0\nq1,t4,\n"
    entries = [
        {"path": "{runs}/all.parquet", "source": {"kind": "url", "url": (tmp_path / "all.parquet").as_uri()},
         "sha256": None, "size": None, "needed_by": []},
        {"path": "reproduce/data/rnp_neighbours/q1.csv",
         "source": {"kind": "derived", "from": "{runs}/all.parquet", "query_system": "q1",
                    "sort": {"by": "score", "ascending": False, "kind": "quicksort"}},
         "sha256": sha(expected), "size": len(expected), "needed_by": []},
    ]
    out = F.fetch_entries(entries, locs(tmp_path), use_hub=False, echo=lambda m: None)
    assert [o.status for o in out] == ["fetched", "fetched"]
    assert (tmp_path / "repo/reproduce/data/rnp_neighbours/q1.csv").read_bytes() == expected


def test_command_line_dry_run_lists_sizes_by_source(server, tmp_path):
    from typer.testing import CliRunner

    from tps_cofolding.cli.main import app

    data = b"y" * 2048
    index = write_index(tmp_path / "index.jsonl", [
        hf_entry("reproduce/data/a.npz", "a.npz", data),
        {"path": "reproduce/data/b.npz", "source": {"kind": "pending_upload", "private_path": "cache/b.npz"},
         "sha256": "1" * 64, "size": 4096, "needed_by": ["cell:matrix/chignolin/iid"]},
    ])
    result = CliRunner().invoke(app, ["fetch", "--index", str(index), "--root", str(tmp_path / "repo"), "--all",
                                      "--dry-run", "-v"])
    assert result.exit_code == 0, result.output
    assert "would-fetch" in result.output and "pending" in result.output
    assert "hf" in result.output and "pending_upload" in result.output
    assert not (tmp_path / "repo").exists()
    nothing = CliRunner().invoke(app, ["fetch", "--index", str(index), "--root", str(tmp_path / "repo")])
    assert nothing.exit_code == 2
