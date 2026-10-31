#!/usr/bin/env python
"""Rebuild the coordinates of a damaged ``tps_terminal_ensemble.npz`` from the cell's intact ``state.pt``.

Until the fix of 31 Oct 2026 (``CheckpointRoundHooks.close`` and per-writer temporary names in
``fes_runner._save_terminal_ensemble_npz``), a cell run with ``TPS_ASYNC_CHECKPOINT=1`` exported its final ensemble
twice at once: the last generation's checkpoint export (uncompressed, on the checkpoint thread) and the end-of-run
export (compressed, on the main thread) wrote the same ``<npz>.tmp.npz``. The archive renamed into place kept the
uncompressed writer's directory and checksums, but a contiguous block of its ``coords.npy`` holds the other writer's
deflate stream: random bytes, so every row in it is garbage (a few dozen NaN atoms per row is only how random float32
bits show). The job log carries ``terminal ensemble export failed: [Errno 2] No such file or directory:
'...tps_terminal_ensemble.npz.tmp.npz'``; ``state.pt`` and ``samples.csv`` were written by one thread only and are
intact.

The repair streams ``replica0_terminals`` of the generation the archive was exported from (``terminal_export_status
.json``) into a new ``coords.npy`` with the original header, copies every other member byte for byte, and replaces the
archive only after checking that every member's CRC holds, every row is finite, every row outside the damaged block is
byte-identical to the old archive, and the stored round of each row matches ``replica0_samples``.

    PYTHONPATH=src:. python scripts/repair_terminal_ensemble.py outputs/eftu_switch_af3/eftu_gdp/opes_metad [...]
    PYTHONPATH=src:. python scripts/repair_terminal_ensemble.py --check-only <cell> [...]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np

NAME = "tps_terminal_ensemble.npz"
CHUNK = 2048  # rows per write (about 80 MB for EF-Tu)


def _data_offset(path: Path, info: zipfile.ZipInfo) -> int:
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        n, m = struct.unpack("<HH", f.read(30)[26:30])
    return info.header_offset + 30 + n + m


def coords_crc_ok(path: Path) -> bool:
    """Whether the stored ``coords.npy`` matches its CRC (the damaged archives fail exactly here)."""
    info = zipfile.ZipFile(path).getinfo("coords.npy")
    if info.compress_type != zipfile.ZIP_STORED:
        with zipfile.ZipFile(path) as zf, zf.open(info) as fh:
            try:
                while fh.read(1 << 26):
                    pass
            except zipfile.BadZipFile:
                return False
        return True
    crc, left = 0, info.compress_size
    with open(path, "rb") as f:
        f.seek(_data_offset(path, info))
        while left:
            b = f.read(min(left, 1 << 26))
            crc, left = zlib.crc32(b, crc), left - len(b)
    return crc == info.CRC


def _old_coords(path: Path):
    """Memory map of the old ``coords.npy`` and its raw header bytes."""
    from numpy.lib import format as npf

    info = zipfile.ZipFile(path).getinfo("coords.npy")
    off = _data_offset(path, info)
    with open(path, "rb") as f:
        f.seek(off)
        ver = npf.read_magic(f)
        shape, fortran, dtype = (npf.read_array_header_1_0 if ver == (1, 0) else npf.read_array_header_2_0)(f)
        body = f.tell()
        f.seek(off)
        header = f.read(body - off)
    assert not fortran and np.dtype(dtype) == np.float32, (fortran, dtype)
    return np.memmap(path, dtype=np.float32, mode="r", offset=body, shape=shape), header


def repair(cell: Path, *, check_only: bool = False) -> dict:
    import torch

    from tps_cofolding.evaluation.tps.oneopes_fes import samples_to_arrays
    from tps_cofolding.evaluation.tps.terminal_ensemble_export import _replica0_samples

    cell = cell.resolve()
    npz = cell / NAME
    t0 = time.time()
    if coords_crc_ok(npz):
        return {"cell": str(cell), "status": "ok"}
    if check_only:
        return {"cell": str(cell), "status": "damaged"}
    status = json.loads((cell / "terminal_export_status.json").read_text())
    state_path = Path(status["state_path"])
    if not state_path.is_file():
        raise FileNotFoundError(f"{state_path} (restore it before repairing)")
    if zipfile.ZipFile(npz).getinfo("coords.npy").compress_type != zipfile.ZIP_STORED:
        # the end-of-run writer won the rename: no row can be compared in place; re-export the generation instead
        raise NotImplementedError(f"{npz}: damaged coords.npy is compressed; re-export it from {state_path}")
    old, header = _old_coords(npz)
    state = torch.load(state_path, map_location="cpu", weights_only=False, mmap=True)
    terms = state["replica0_terminals"]
    samples = state["replica0_samples"]
    n = len(terms)
    if n != old.shape[0] or tuple(terms[0].shape) != tuple(old.shape[1:]):
        raise ValueError(f"{cell}: state.pt holds {n} x {tuple(terms[0].shape)}, the archive {old.shape}")
    with np.load(npz) as z:
        times = z["sample_times"]
    rounds, _cv, _bias = samples_to_arrays(_replica0_samples(samples))
    if not np.array_equal(rounds, times):
        raise ValueError(f"{cell}: sample_times differ from replica0_samples")

    fd, tmp = tempfile.mkstemp(dir=cell, prefix=f"{NAME}.repair.", suffix=".tmp.npz")
    os.close(fd)
    tmp = Path(tmp)
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp, 0o666 & ~umask)  # mkstemp makes 0600
    differ = np.zeros(n, dtype=bool)
    try:
        with zipfile.ZipFile(npz) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as zout:
            ci = zin.getinfo("coords.npy")
            zi = zipfile.ZipInfo("coords.npy", date_time=ci.date_time)
            zi.compress_type = zipfile.ZIP_STORED
            with zout.open(zi, "w", force_zip64=True) as fh:
                fh.write(header)
                for k in range(0, n, CHUNK):
                    block = torch.stack([terms[i] for i in range(k, min(n, k + CHUNK))]).numpy()
                    block = np.ascontiguousarray(block, dtype=np.float32)
                    if not np.isfinite(block).all():
                        raise ValueError(f"{cell}: state.pt rows {k}-{k + len(block)} are not finite")
                    differ[k:k + len(block)] = (block != old[k:k + len(block)]).any(axis=(1, 2))
                    fh.write(block.tobytes())
            for info in zin.infolist():
                if info.filename == "coords.npy":
                    continue
                zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                zi.compress_type, zi.external_attr = info.compress_type, info.external_attr
                zout.writestr(zi, zin.read(info.filename))
        with zipfile.ZipFile(tmp) as zt:
            bad = zt.testzip()
            if bad is not None:
                raise ValueError(f"{tmp}: CRC fails on {bad}")
        rows = np.flatnonzero(differ)
        lo, hi = (int(rows.min()), int(rows.max())) if len(rows) else (None, None)
        # the damage is one contiguous byte block: every row inside it differs, none outside it
        if len(rows) and len(rows) != hi - lo + 1:
            raise ValueError(f"{cell}: changed rows are not one block ({len(rows)} rows in {lo}-{hi})")
        os.replace(tmp, npz)
    finally:
        tmp.unlink(missing_ok=True)
    rec = {"cell": str(cell), "status": "repaired", "state_path": str(state_path), "rows": n,
           "replaced_rows": [lo, hi], "n_replaced": int(len(rows)),
           "replaced_rounds": [float(times[lo]), float(times[hi])] if len(rows) else None,
           "size_bytes": npz.stat().st_size, "coords_crc32": zipfile.ZipFile(npz).getinfo("coords.npy").CRC,
           "note": "the damaged archive is not kept: outside the replaced rows it was byte-identical to this one",
           "repaired_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0)}
    (cell / "terminal_export_repair.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+", type=Path)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    fail = 0
    for c in a.cells:
        try:
            print(json.dumps(repair(c, check_only=a.check_only)), flush=True)
        except Exception as exc:  # noqa: BLE001
            fail = 1
            print(json.dumps({"cell": str(c), "status": "error", "error": repr(exc)}), flush=True)
    sys.exit(fail)


if __name__ == "__main__":
    main()
