#!/usr/bin/env python3
"""Build OF3-style MSAs for the TM_0287v2 transfer ladder on $SCRATCH.

Uses Greene's shared AlphaFold2 databases and the AF2 Singularity image
(jackhmmer + hhblits). Nothing is written under $HOME: caches, tmp, and
container HOME all live under /scratch/mh7373.

Per rung this writes::

    cache/of3p_msa/confornets/<id>/main/uniref90_hits.sto
    cache/of3p_msa/confornets/<id>/main/mgnify_hits.sto
    cache/of3p_msa/confornets/<id>/main/bfd_uniref_hits.a3m

``bfd_uniref_hits.a3m`` is HHblits against UniRef30 only (full BFD is
skipped to keep wall time reasonable). Templates are not searched.

Then patches ``data/of3p_queries/confornets/<id>.json`` with
``use_msas: true`` and ``main_msa_file_paths`` pointing at ``main/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from tps_cofolding.evaluation.confornet_transfer_ladder import load_ladder
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)

SCRATCH = Path("/scratch/mh7373")
AF2_SIF = Path("/share/apps/images/cuda11.4.2-cudnn8.2.4-devel-ubuntu20.04.3.sif")
AF2_OVERLAY = Path("/projects/work/public/apps/af2/2.3.2-20231225/alphafold-2.3.2.sqf")
AF2_DATA = Path("/projects/work/public/ml-datasets/af2")

UNIREF90_FASTA = "/alphafold-data/uniref90/uniref90.fasta"
MGNIFY_FASTA = "/alphafold-data/mgnify/mgy_clusters_2022_05.fa"
UNIREF30_PREFIX = "/alphafold-data/uniref30/UniRef30_2021_03"

SEARCH_SPECS = (
    ("uniref90_hits.sto", "jackhmmer", UNIREF90_FASTA),
    ("mgnify_hits.sto", "jackhmmer", MGNIFY_FASTA),
    ("bfd_uniref_hits.a3m", "hhblits", UNIREF30_PREFIX),
)

MIN_REAL_MSA_ROWS = 10
LADDER_IDS = (
    "TM_0287v2",
    "TT_C0976",
    "CYME_CMD148C_out",
    "wlaB_out",
    "P60338",
)


def _of3p_query_path(root: Path, tid: str) -> Path:
    return root / "data" / "of3p_queries" / "confornets" / f"{tid}.json"


def _msa_dir(root: Path, tid: str) -> Path:
    return root / "cache" / "of3p_msa" / "confornets" / tid


def scratch_runtime_dirs() -> dict[str, Path]:
    """Cache/tmp locations that must never land in $HOME."""
    dirs = {
        "home": SCRATCH / "tmp" / "af2-home",
        "tmp": SCRATCH / "tmp" / "ladder-msa",
        "singularity": SCRATCH / ".singularity",
        "singularity_tmp": SCRATCH / "tmp" / "singularity",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def write_query_fasta(path: Path, tid: str, sequence: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f">{tid}\n{sequence}\n", encoding="utf-8")
    return path


def count_sto_sequences(path: Path) -> int:
    """Count aligned sequences. Prefer ``#=GS`` headers; they come first.

    Jackhmmer Stockholm files can be >1 GB. Do not scan the alignment
    block just to decide whether the file is real.
    """
    n = 0
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#=GS "):
                n += 1
            elif line.startswith("#"):
                continue
            elif not line.strip() or line.startswith("//"):
                if n:
                    break
            else:
                # Alignment rows (id + sequence). Unique ids, stop early.
                parts = line.split()
                if len(parts) >= 2:
                    n += 1
                    if n >= 10_000:
                        break
    return n


def count_a3m_sequences(path: Path) -> int:
    n = 0
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                n += 1
                if n >= 10_000:
                    break
    return n


def _sto_is_complete(path: Path) -> bool:
    size = path.stat().st_size
    if size < 256:
        return False
    with path.open("rb") as fh:
        head = fh.read(32)
        if not head.startswith(b"# STOCKHOLM"):
            return False
        fh.seek(max(0, size - 4096))
        tail = fh.read()
    return b"\n//" in tail or tail.strip().endswith(b"//")


def count_msa_rows(path: Path) -> int:
    if not path.is_file() or path.stat().st_size <= 0:
        return 0
    if path.suffix.lower() == ".sto" or path.name.endswith(".sto.partial"):
        if _sto_is_complete(path):
            n = count_sto_sequences(path)
            return n if n > 0 else 1
        return 0
    return count_a3m_sequences(path)


def is_real_msa(path: Path, *, min_rows: int = MIN_REAL_MSA_ROWS) -> bool:
    if not path.is_file():
        return False
    if path.suffix.lower() == ".sto" or path.name.endswith(".sto.partial"):
        return _sto_is_complete(path) and path.stat().st_size >= 1024
    return count_msa_rows(path) >= int(min_rows)


def af2_bind_args() -> list[str]:
    return [
        "--bind",
        str(SCRATCH),
        "--bind",
        f"{AF2_DATA / 'uniref90'}:/alphafold-data/uniref90:ro",
        "--bind",
        f"{AF2_DATA / 'mgnify'}:/alphafold-data/mgnify:ro",
        "--bind",
        f"{AF2_DATA / 'uniref30-2021_03'}:/alphafold-data/uniref30:ro",
    ]


def jackhmmer_cmd(query_fasta: Path, database: str, sto_out: Path, n_cpu: int) -> str:
    return (
        f"jackhmmer -o /dev/null -A {sto_out} --noali "
        f"--F1 0.0005 --F2 0.00005 --F3 0.0000005 "
        f"--incE 0.0001 -E 0.0001 --cpu {int(n_cpu)} -N 1 "
        f"{query_fasta} {database}"
    )


def hhblits_cmd(query_fasta: Path, database: str, a3m_out: Path, n_cpu: int) -> str:
    return (
        f"hhblits -i {query_fasta} -cpu {int(n_cpu)} -oa3m {a3m_out} "
        f"-o /dev/null -n 3 -e 0.001 -maxfilt 100000 "
        f"-min_prefilter_hits 1000 -maxseq 1000000 -realign_max 100000 "
        f"-d {database}"
    )


def run_in_af2_container(inner_cmd: str, *, tmpdir: Path) -> None:
    if not AF2_SIF.is_file():
        raise FileNotFoundError(f"AF2 singularity image missing: {AF2_SIF}")
    if not AF2_OVERLAY.is_file():
        raise FileNotFoundError(f"AF2 overlay missing: {AF2_OVERLAY}")
    runtime = scratch_runtime_dirs()
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env["SINGULARITY_CACHEDIR"] = str(runtime["singularity"])
    env["APPTAINER_CACHEDIR"] = str(runtime["singularity"])
    env["SINGULARITY_TMPDIR"] = str(runtime["singularity_tmp"])
    env["APPTAINER_TMPDIR"] = str(runtime["singularity_tmp"])
    env["TMPDIR"] = str(tmpdir)
    wrapped = (
        "unset -f which; "
        "export PYTHONNOUSERSITE=1; "
        "if [[ -e /ext3/env.sh ]]; then source /ext3/env.sh; fi; "
        f"export HOME={runtime['home']}; "
        f"export TMPDIR={tmpdir}; "
        "export XDG_CACHE_HOME=/scratch/mh7373/tps-cofolding/.cache/xdg; "
        f"{inner_cmd}"
    )
    cmd = [
        "singularity",
        "exec",
        "--overlay",
        f"{AF2_OVERLAY}:ro",
        *af2_bind_args(),
        str(AF2_SIF),
        "bash",
        "-lc",
        wrapped,
    ]
    logger.info("running AF2 tool: %s", inner_cmd)
    subprocess.run(cmd, check=True, env=env, cwd=str(SCRATCH))


def search_one(
    query_fasta: Path,
    dest: Path,
    filename: str,
    tool: str,
    database: str,
    *,
    n_cpu: int,
    force: bool,
    tmpdir: Path,
) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / filename
    tmp = out.with_suffix(out.suffix + ".partial")
    if not force:
        if out.is_file() and is_real_msa(out):
            logger.info("reusing %s (%d rows)", out, count_msa_rows(out))
            return out
        if tmp.is_file() and is_real_msa(tmp):
            tmp.replace(out)
            logger.info("promoted complete partial %s (%d rows)", out, count_msa_rows(out))
            return out
    tmp.unlink(missing_ok=True)
    if tool == "jackhmmer":
        inner = jackhmmer_cmd(query_fasta, database, tmp, n_cpu)
    elif tool == "hhblits":
        inner = hhblits_cmd(query_fasta, database, tmp, n_cpu)
    else:
        raise ValueError(f"unknown tool {tool}")
    run_in_af2_container(inner, tmpdir=tmpdir)
    if not is_real_msa(tmp):
        raise RuntimeError(
            f"{tool} wrote a stub MSA at {tmp} (n={count_msa_rows(tmp)})"
        )
    tmp.replace(out)
    logger.info("wrote %s (%d rows)", out, count_msa_rows(out))
    return out


def write_query_msa_json(root: Path, tid: str, main_dir: Path) -> Path:
    from scripts.prep_confornet_transfer_ladder_of3p_msa import _repo_rel

    rel = _repo_rel(root, main_dir)
    payload = {
        "queries": {
            tid: {
                "chains": [{"main_msa_file_paths": [rel]}],
                "use_msas": True,
            }
        }
    }
    out = _msa_dir(root, tid) / "query_msa.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def wire_of3p_query(root: Path, tid: str, sequence: str, main_dir: Path) -> Path:
    from scripts.prep_confornet_transfer_ladder_of3p_msa import (
        _repo_rel,
        write_of3p_query,
    )

    return write_of3p_query(root, tid, sequence, [_repo_rel(root, main_dir)])


def load_sequence(root: Path, tid: str) -> str:
    from scripts.prep_confornet_transfer_ladder_of3p_msa import load_rung_sequence

    query = f"data/of3p_queries/confornets/{tid}.json"
    return load_rung_sequence(root, tid, query)


def search_rung(
    root: Path,
    tid: str,
    *,
    n_cpu: int | None = None,
    force: bool = False,
    searches: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    n_cpu = default_n_cpu() if n_cpu is None or int(n_cpu) < 1 else int(n_cpu)
    seq = load_sequence(root, tid)
    out_dir = _msa_dir(root, tid)
    main_dir = out_dir / "main"
    tmpdir = scratch_runtime_dirs()["tmp"] / tid
    tmpdir.mkdir(parents=True, exist_ok=True)
    fasta = write_query_fasta(out_dir / "query.fasta", tid, seq)
    wanted = set(searches) if searches else {spec[0] for spec in SEARCH_SPECS}
    written: list[str] = []
    for filename, tool, database in SEARCH_SPECS:
        if filename not in wanted:
            continue
        path = search_one(
            fasta,
            main_dir,
            filename,
            tool,
            database,
            n_cpu=n_cpu,
            force=force,
            tmpdir=tmpdir,
        )
        written.append(str(path))
    if not any(is_real_msa(main_dir / name) for name, _, _ in SEARCH_SPECS):
        raise RuntimeError(f"{tid}: no real MSA files in {main_dir}")
    write_query_msa_json(root, tid, main_dir)
    a3m = main_dir / "bfd_uniref_hits.a3m"
    # Prefer the compact UniRef30 a3m for OF3 featurization. The jackhmmer
    # Stockholm files can be tens of GB; OF3 subsamples them anyway.
    wire_path = a3m if a3m.is_file() and is_real_msa(a3m) else main_dir
    query = wire_of3p_query(root, tid, seq, wire_path)
    meta = {
        "target_id": tid,
        "seq_len": len(seq),
        "main_dir": str(main_dir),
        "query_json": str(query),
        "files": {
            name: count_msa_rows(main_dir / name)
            for name, _, _ in SEARCH_SPECS
            if (main_dir / name).is_file()
        },
    }
    (out_dir / "search_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("%s: wired %s files=%s", tid, query, meta["files"])
    return meta


def default_n_cpu() -> int:
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm:
        return max(1, int(slurm))
    return max(1, len(os.sched_getaffinity(0)))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rungs", nargs="*", default=None, help="Subset of target_ids")
    parser.add_argument("--n-cpu", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--searches",
        nargs="*",
        default=None,
        help="Subset of output filenames (default: all three)",
    )
    args = parser.parse_args()

    if Path.home() == Path("/home/mh7373"):
        # Refuse to dump AF2/singularity state into the 30k-inode home quota.
        os.environ.setdefault("XDG_CACHE_HOME", str(SCRATCH / "tps-cofolding" / ".cache" / "xdg"))
        os.environ.setdefault("TMPDIR", str(SCRATCH / "tmp" / "ladder-msa"))

    root = repo_root()
    wanted = set(args.rungs) if args.rungs else set(LADDER_IDS)
    rungs = [r for r in load_ladder() if r.target_id in wanted]
    if not rungs:
        raise SystemExit("no rungs selected")
    n_cpu = int(args.n_cpu or default_n_cpu())
    logger.info("scratch-only AF2 MSA search n_cpu=%d rungs=%s", n_cpu, [r.target_id for r in rungs])
    for rung in rungs:
        search_rung(
            root,
            rung.target_id,
            n_cpu=n_cpu,
            force=bool(args.force),
            searches=tuple(args.searches) if args.searches else None,
        )
    return 0


if __name__ == "__main__":
    # Allow ``from scripts.prep_... import ...`` when launched as a file.
    repo = Path(__file__).resolve().parents[1]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    if str(repo / "src") not in sys.path:
        sys.path.insert(0, str(repo / "src"))
    raise SystemExit(main())
