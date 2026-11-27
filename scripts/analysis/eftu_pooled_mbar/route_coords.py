"""Fetch only the coordinates a route frame list needs (``route_frames.py``) when a cell's terminal ensemble lives in
the Hugging Face paper-data archive rather than on disk.

The archived ``tps_terminal_ensemble.npz`` files are stored uncompressed, so each needed row is read with HTTP range
requests (``HfFileSystem``) instead of downloading 6-26 GB per cell. For every cell this writes
``<root>/cells/<target>/<method>.npz`` (``row``, ``round``, ``walker``, ``cv``, ``cv_names``, ``coords``) after checking
each row's round, walker and plotted CVs against the energetics selection it was drawn from. The template is a local
mmCIF written from one of these rows (``landscape_states/structures``), checked against that row's coordinates.
``amber_strings_job`` reads the result when the frame list carries ``"slim": true``.

Run with the hf-storage python (it has ``huggingface_hub``)::

    HF_HOME=/scratch/mh7373/.huggingface /scratch/mh7373/tools/hf-storage/bin/python \
        -m scripts.analysis.eftu_pooled_mbar.route_coords --target mek1
"""
from __future__ import annotations

import argparse
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
from numpy.lib import format as npf

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "outputs/analysis/route_amber_20261103"
ENER = REPO / "outputs/analysis/energetics_freeze_20261020"
LS = REPO / "outputs/analysis/landscape_states"
HF_REPO = "datasets/muhammadhasyim/tps-cofolding-additionals"


def remote_path(cell: Path) -> str:
    """The archive path of a cell's terminal ensemble: a cold-tier receipt if one sits next to it, else the cell's
    own path in the original paper archive."""
    rec = cell / "tps_terminal_ensemble.npz.hf-archive.json"
    if rec.is_file():
        return f"{HF_REPO}/{json.loads(rec.read_text())['remote_path']}"
    return f"{HF_REPO}/{cell.relative_to(REPO)}/tps_terminal_ensemble.npz"


class RemoteNpz:
    def __init__(self, fs, path: str):
        self.f = fs.open(path, "rb", block_size=1 << 20)
        self.z = zipfile.ZipFile(self.f)

    def _header(self, name: str):
        info = self.z.getinfo(name)
        assert info.compress_type == 0, f"{name} is compressed"
        self.f.seek(info.header_offset)
        n, m = struct.unpack("<HH", self.f.read(30)[26:30])
        self.f.seek(info.header_offset + 30 + n + m)
        ver = npf.read_magic(self.f)
        shape, fo, dt = npf.read_array_header_1_0(self.f) if ver == (1, 0) else npf.read_array_header_2_0(self.f)
        assert not fo
        return self.f.tell(), shape, np.dtype(dt)

    def whole(self, name: str) -> np.ndarray:
        off, shape, dt = self._header(name)
        self.f.seek(off)
        return np.frombuffer(self.f.read(int(np.prod(shape)) * dt.itemsize), dtype=dt).reshape(shape)

    def rows(self, name: str, rows) -> np.ndarray:
        off, shape, dt = self._header(name)
        row_bytes = int(np.prod(shape[1:])) * dt.itemsize
        out = np.empty((len(rows), *shape[1:]), dtype=dt)
        for k, r in enumerate(rows):
            self.f.seek(off + int(r) * row_bytes)
            out[k] = np.frombuffer(self.f.read(row_bytes), dtype=dt).reshape(shape[1:])
        return out


def cif_xyz(path: Path) -> np.ndarray:
    """Cartesian coordinates of an mmCIF's atom_site loop, in file order (no gemmi in the hf-storage env)."""
    cols, xyz, in_loop = [], [], False
    for line in path.read_text().splitlines():
        if line.startswith("_atom_site."):
            cols.append(line.split(".", 1)[1].strip())
            in_loop = True
        elif in_loop and line.startswith(("ATOM", "HETATM")):
            f = line.split()
            xyz.append([float(f[cols.index(c)]) for c in ("Cartn_x", "Cartn_y", "Cartn_z")])
        elif in_loop and xyz and (line.startswith("#") or line.startswith("_") or line.startswith("loop_")):
            break
    return np.array(xyz)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", required=True)
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args()

    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    spec_path = a.root / "frames" / f"{a.target}.json"
    spec = json.loads(spec_path.read_text())
    out_dir = a.root / "cells" / a.target
    out_dir.mkdir(parents=True, exist_ok=True)

    # template: a local structure written from a known row; its atoms are the first rows of that row's coordinates
    marks = json.loads((LS / f"{a.target}_structures.json").read_text())["marks"]
    tmpl = next(m for m in marks if (LS / "structures" / f"{a.target}_{m['key']}.cif").is_file())
    tpath = LS / "structures" / f"{a.target}_{tmpl['key']}.cif"
    T = cif_xyz(tpath)
    tcell = REPO / tmpl["ident"]["cell"]
    X = RemoteNpz(fs, remote_path(tcell)).rows("coords.npy", [tmpl["ident"]["row"]])[0][: len(T)]
    err = float(np.abs(X - T).max())
    assert err < 2e-3, f"template {tpath.name} differs from its row by {err:.4f} A"
    print(f"template {tpath.name}: {len(T)} atoms, max |dx| to {tmpl['ident']['cell']} row {tmpl['ident']['row']} = {err:.4f} A")

    slim_cells = {}
    for m, cell in spec["cells"].items():
        rows = sorted({int(f["row"]) for f in spec["frames"] if f["method"] == m})
        if not rows:
            continue
        cell = Path(cell)
        cell = REPO / cell.relative_to(REPO / ".claude/worktrees/score-tempering-v2") if ".claude/worktrees" in str(cell) else cell
        out = out_dir / f"{m}.npz"
        if out.is_file() and np.array_equal(np.load(out)["row"], rows):
            print(f"{m}: {len(rows)} rows already fetched")
            slim_cells[m] = str(out)
            continue
        R = RemoteNpz(fs, remote_path(cell))
        names = [str(x) for x in R.whole("cv_names.npy")]
        rnd = R.whole("sample_times.npy").astype(int)
        u, first = np.unique(rnd, return_index=True)
        walker = np.arange(len(rnd)) - first[np.searchsorted(u, rnd)]
        sel = np.load(ENER / a.target / m / "selection.npz")
        by_row = {int(r): i for i, r in enumerate(sel["term_row"])}
        cv = R.rows("sample_cvs.npy", rows)
        snames = [str(n) for n in sel["cv_names"]]
        for k, r in enumerate(rows):
            i = by_row[r]
            assert rnd[r] == sel["round"][i] and walker[r] == sel["walker"][i], f"{m} row {r}: round/walker mismatch"
            for j, n in enumerate(snames):
                assert abs(float(cv[k, names.index(n)]) - float(sel["cv"][i, j])) < 1e-4, f"{m} row {r}: {n} mismatch"
        xyz = R.rows("coords.npy", rows)[:, : len(T)].astype(np.float32)
        np.savez(out, row=np.array(rows), round=rnd[rows], walker=walker[rows], cv=cv, cv_names=np.array(names),
                 coords=xyz, source=remote_path(cell))
        print(f"{m}: {len(rows)} rows fetched and checked -> {out.name} ({out.stat().st_size / 1e6:.1f} MB)")
        slim_cells[m] = str(out)
    spec.update(slim=True, slim_cells=slim_cells, template=str(tpath))
    spec_path.write_text(json.dumps(spec, indent=1))


if __name__ == "__main__":
    main()
