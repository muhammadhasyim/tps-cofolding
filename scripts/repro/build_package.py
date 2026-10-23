#!/usr/bin/env python
"""Build the paper's reproducibility package from the figure manifest (``manifest.json`` of the package dir).

Writes to ``<pkg>/dist/``:

``figure_data.tar.zst``  every input the figure and table scripts read (kind ``figure_data`` and ``structure``),
                         at its path relative to the repository root;
``raw_cv.tar.zst``       the frozen matrix of 20 Oct 2026 restored to the live layout the scripts read
                         (``outputs/<root>/<target>/<method>/...``): per-sample CV dumps, checkpoint manifests, cell
                         metadata, occupancy and frozen OPES banks, and every other small file the freeze holds
                         per cell (summaries, precomputed surfaces); each biased cell's deposit journal
                         (``rank_000/deposit_journal.jsonl``) and, where the checkpoint has no
                         ``frozen_opes_bias.json``, its live OPES bank exported from ``state.pt``
                         (``live_opes_bank.json``); the freeze manifest; and slim Slurm logs (``logs/slurm``: round
                         times, exchange counters and the node of every run, ``scripts/repro/slim_logs.py``);
``code.tar.gz``          the code at the commit the package was built from (``git archive``);
``SHA256SUMS``           checksums of the archives, and ``FILES.sha256`` of every file inside them.

Each archive unpacks into a checkout of the code (``tar --zstd -xf raw_cv.tar.zst -C <repo>``).

    python -m scripts.repro.build_package <pkg_dir>
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

MAIN = "/scratch/mh7373/tps-cofolding/"
WORKTREE = "/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2/"
FREEZE = "outputs/analysis/matrix_freeze_20261020/"
CODE = Path(__file__).resolve().parents[2]
SMALL = 20_000_000  # bytes: per-cell files of the freeze below this go in whole


def relative(p: str) -> str:
    for pre in (WORKTREE, MAIN):
        if p.startswith(pre):
            return p[len(pre):]
    raise ValueError(f"not under the repository: {p}")


def live_path(rel: str) -> str:
    """A file of the frozen matrix at the path the scripts read (the freeze mirrors outputs/)."""
    return "outputs/" + rel[len(FREEZE):] if rel.startswith(FREEZE) and rel != FREEZE + "manifest.json" else rel


def entries(manifest: dict) -> dict[str, str]:
    rows: dict[str, str] = {}

    def walk(o):
        if isinstance(o, dict):
            if "path" in o and "kind" in o:
                rows[o["path"]] = o["kind"]
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(manifest)
    return rows


class Archive:
    """A tar stream into zstd that records the SHA-256 of every member."""

    def __init__(self, path: Path, sums: list[str]):
        self.proc = subprocess.Popen(["zstd", "-q", "-15", "-T4", "-o", str(path), "-f"], stdin=subprocess.PIPE)
        self.tar = tarfile.open(fileobj=self.proc.stdin, mode="w|", format=tarfile.PAX_FORMAT)
        self.name, self.sums, self.seen = path.name, sums, set()

    def add(self, src: Path, arcname: str) -> None:
        if arcname in self.seen:
            return
        self.seen.add(arcname)
        h = hashlib.sha256()
        with src.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        self.sums.append(f"{h.hexdigest()}  {self.name}:{arcname}")
        info = self.tar.gettarinfo(str(src), arcname)
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        with src.open("rb") as f:
            self.tar.addfile(info, f)

    def add_bytes(self, data: bytes, arcname: str) -> None:
        self.seen.add(arcname)
        self.sums.append(f"{hashlib.sha256(data).hexdigest()}  {self.name}:{arcname}")
        info = tarfile.TarInfo(arcname)
        info.size = len(data)
        self.tar.addfile(info, io.BytesIO(data))

    def close(self) -> None:
        self.tar.close()
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError(f"zstd failed for {self.name}")


def main() -> None:
    pkg = Path(sys.argv[1])
    dist = pkg / "dist"
    dist.mkdir(parents=True, exist_ok=True)
    rows = entries(json.loads((pkg / "manifest.json").read_text()))
    sums: list[str] = []

    # figure data
    a = Archive(dist / "figure_data.tar.zst", sums)
    n = 0
    for p, kind in sorted(rows.items()):
        if kind in ("figure_data", "structure"):
            src = Path(p)
            for f in ([src] if src.is_file() else sorted(q for q in src.rglob("*") if q.is_file())):
                a.add(f, relative(str(f)))
                n += 1
    text = (pkg / "manifest.json").read_text().replace(WORKTREE, "").replace(MAIN, "")  # paths relative to the repo
    a.add_bytes(text.encode(), "reproduce/manifest.json")
    a.close()
    print(f"figure_data: {n} files", flush=True)

    # raw: the frozen matrix in the live layout, journals, exported banks, slim logs
    a = Archive(dist / "raw_cv.tar.zst", sums)
    n = 0
    for p, kind in sorted(rows.items()):
        if kind != "raw_cv" or "/logs/slurm" in p or "deposit_journal" in p:
            continue
        rel = relative(p)
        a.add(Path(p), live_path(rel))
        n += 1
    # every small file the freeze holds per cell (occupancy, metadata, summaries, precomputed surfaces): read by
    # the estimator choice (occupancy.json) and other loaders by path; samples.csv and images are left out
    freeze = Path(MAIN) / FREEZE
    for f in sorted(q for d in ("ablation_5x11_af3", "ablation_5x11_af3_nofreeze") for q in (freeze / d).rglob("*")):
        if f.is_file() and f.stat().st_size < SMALL and f.suffix not in (".csv", ".png"):
            a.add(f, live_path(relative(str(f))))
            n += 1
    staging = pkg / "staging" / "raw_cv"
    for line in (pkg / "journals_index.tsv").read_text().splitlines():
        root, target, method, _step, src = line.split("\t")
        gz = staging / "deposit_journals" / root / target / method / "deposit_journal.jsonl.gz"
        with tempfile.NamedTemporaryFile(dir=pkg, suffix=".jsonl") as tmp:
            with gzip.open(gz, "rb") as fin:
                shutil.copyfileobj(fin, tmp, 1 << 22)
            tmp.flush()
            a.add(Path(tmp.name), relative(src))
        n += 1
        print(f"  journal {root}/{target}/{method}", flush=True)
    for f in sorted((staging / "outputs").rglob("live_opes_bank.json")):
        a.add(f, "outputs/" + str(f.relative_to(staging / "outputs")))
        n += 1
    for f in sorted((staging / "logs" / "slurm").iterdir()):
        a.add(f, "logs/slurm/" + f.name)
        n += 1
    a.close()
    print(f"raw_cv: {n} files", flush=True)

    # the code at this commit
    commit = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    subprocess.run(["git", "-C", str(CODE), "archive", "--format=tar.gz", f"--prefix=tps-cofolding-{commit[:12]}/",
                    "-o", str(dist / "code.tar.gz"), commit], check=True)
    (dist / "FILES.sha256").write_text("\n".join(sums) + "\n")
    lines = []
    for f in ("figure_data.tar.zst", "raw_cv.tar.zst", "code.tar.gz", "FILES.sha256"):
        h = hashlib.sha256()
        with (dist / f).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {f}")
        print(f"{f}: {(dist / f).stat().st_size / 1e9:.2f} GB", flush=True)
    (dist / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    (dist / "COMMIT").write_text(commit + "\n")


if __name__ == "__main__":
    main()
