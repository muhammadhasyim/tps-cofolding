"""Boltz-2 preprocessing of the model inputs into the prepared structures the campaigns read.

For every campaign under ``--campaigns`` (default ``reproduce/campaigns``) the triple ``system.boltz_yaml``,
``system.boltz_prep_dir`` and ``study.topo_npz`` names a model input in ``reproduce/inputs/boltz`` and the folder its
preprocessing goes to. This script runs Boltz's own ``check_inputs`` and ``process_inputs`` (heavy atoms, the
alignment named in the input, no alignment server) on each distinct pair, exactly as a run does on its first start
(``tps_cofolding.backends.boltz2.inference.build_boltz_inference_session``), into

    <out>/<group>/boltz_prep_<stem>/processed/{manifest.json, structures/, msa/, records/, constraints/, mols/, ...}

with ``<out>`` defaulting to ``reproduce/data/boltz_prep`` and ``<group>`` the part of ``boltz_prep_dir`` below it
(``torchmd``, ``pilot``, ``hero``, ``mdd``, ``twosite``, ``rnp``, ``eftu_switch/<condition>``). Where a campaign's
``study.topo_npz`` lies in another folder of the same group (the p38alpha matrix cells read ``mdd/1a9u``, which in
the working repository is a link to ``mdd/boltz_prep_1a9u``), a relative link of that name is made. For the EF-Tu
input study it also writes ``eftu_switch/systems.json``, the atom count of every chain of each condition (the
numbers ``reproduce/generators/eftu_inputs.py`` uses).

Preprocessing runs on the CPU; it needs Boltz-2's chemical component dictionary and molecule folder (``ccd.pkl``,
``mols/``) under ``--cache`` (default ``$BOLTZ_CACHE`` or ``~/.boltz``; when they are missing Boltz downloads its
model files there). Run it from the repository root, where the alignment paths of the inputs resolve:

    python -m reproduce.prepare.boltz_prep                       # every input the campaigns name
    python -m reproduce.prepare.boltz_prep --only chignolin 1a9u --out /tmp/prep
    python -m reproduce.prepare.boltz_prep --list                # the jobs, without running them

``compare`` lists the files of two prepared folders whose arrays differ (``.npz``), whose JSON differs, or which
only one side has:

    python -m reproduce.prepare.boltz_prep compare /tmp/prep/torchmd/boltz_prep_chignolin \\
        reproduce/data/boltz_prep/torchmd/boltz_prep_chignolin
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
PREP_PREFIX = "reproduce/data/boltz_prep/"
INPUT_PREFIX = "reproduce/inputs/boltz/"
#: The EF-Tu input conditions in the order of ``systems.json``.
EFTU_CONDITIONS = ("eftu_apo", "eftu_gnp", "eftu_gdp", "eftu_ternary", "eftu_aurodox")


@dataclass(frozen=True)
class Job:
    stem: str
    boltz_yaml: str  # as the campaign names it
    group: str  # below reproduce/data/boltz_prep
    links: tuple[str, ...] = ()  # other run-folder names under the group that campaigns read

    @property
    def run_dir(self) -> str:
        return f"{self.group}/boltz_prep_{self.stem}"


def jobs(campaigns: Path) -> list[Job]:
    """The distinct (input, prep folder) pairs the campaigns name, sorted by group and stem."""
    found: dict[tuple[str, str], set[str]] = {}
    inputs: dict[tuple[str, str], str] = {}
    for path in sorted(Path(campaigns).glob("*/*.yaml")):
        doc = yaml.safe_load(path.read_text())
        system, study = doc.get("system") or {}, doc.get("study") or {}
        boltz_yaml, prep_dir = system.get("boltz_yaml"), system.get("boltz_prep_dir")
        if not boltz_yaml or not prep_dir:
            continue
        if not str(prep_dir).startswith(PREP_PREFIX):
            raise ValueError(f"{path}: boltz_prep_dir {prep_dir!r} is outside {PREP_PREFIX}")
        stem = Path(boltz_yaml).stem
        group = str(prep_dir)[len(PREP_PREFIX):].strip("/")
        key = (group, stem)
        inputs[key] = str(boltz_yaml)
        links = found.setdefault(key, set())
        topo = str(study.get("topo_npz") or "")
        if topo:
            run = Path(topo).parents[2]  # <run>/processed/structures/<stem>.npz
            rel = str(run)[len(PREP_PREFIX):] if str(run).startswith(PREP_PREFIX) else ""
            if not rel.startswith(group + "/"):
                raise ValueError(f"{path}: topo_npz {topo!r} is not in the prep folder {prep_dir!r}")
            name = rel[len(group) + 1:]
            if name != f"boltz_prep_{stem}":
                links.add(name)
    return [Job(k[1], inputs[k], k[0], tuple(sorted(found[k]))) for k in sorted(found)]


def _cache_dir(cache: Path | None) -> Path:
    if cache is not None:
        return Path(cache)
    return Path(os.environ.get("BOLTZ_CACHE") or Path.home() / ".boltz")


def prepare(job: Job, *, inputs: Path, out: Path, cache: Path) -> Path:
    """Boltz preprocessing of one input (skipped when its manifest is already complete)."""
    from boltz.main import check_inputs, process_inputs

    from tps_cofolding.backends.boltz2.glycans import install_glycan_parsing
    from tps_cofolding.backends.boltz2.inference import _boltz_prep_manifest_ready, _finalize_boltz_prep
    from tps_cofolding.backends.boltz2.inference import boltz_input_with_located_files
    from tps_cofolding.backends.boltz2.sampling_assets import ensure_boltz2_sampling_assets

    yaml_path = Path(inputs) / Path(job.boltz_yaml).name
    run_dir = Path(out) / job.run_dir
    cache.mkdir(parents=True, exist_ok=True)
    ensure_boltz2_sampling_assets(cache)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not _boltz_prep_manifest_ready(run_dir, boltz_all_atom=False):
        install_glycan_parsing()
        data = check_inputs(boltz_input_with_located_files(yaml_path, run_dir))
        process_inputs(
            data=data, out_dir=run_dir, ccd_path=cache / "ccd.pkl", mol_dir=cache / "mols",
            msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy", use_msa_server=False,
            boltz2=True, preprocessing_threads=1,
        )
        _finalize_boltz_prep(run_dir, boltz_all_atom=False)
    for name in job.links:
        link = Path(out) / job.group / name
        if not link.exists():
            link.symlink_to(f"boltz_prep_{job.stem}", target_is_directory=True)
    return run_dir


def eftu_systems(out: Path) -> Path:
    """``eftu_switch/systems.json``: model input, prep folder, prepared structure and chain atom counts per condition."""
    from tps_cofolding.io.boltz_npz_export import load_topo

    root = Path(out) / "eftu_switch"
    record = {}
    present = {p.name for p in root.iterdir() if p.is_dir()}
    for cond in [c for c in EFTU_CONDITIONS if c in present] + sorted(present - set(EFTU_CONDITIONS)):
        run = next((root / cond).glob("boltz_prep_*"))
        stem = run.name.removeprefix("boltz_prep_")
        topo = run / "processed" / "structures" / f"{stem}.npz"
        structure, _ = load_topo(topo)
        chains = {str(ch["name"]): {"mol_type": int(ch["mol_type"]), "atoms": int(ch["atom_num"]),
                                    "first_atom": int(ch["atom_idx"])} for ch in structure.chains}
        record[cond] = {"yaml": f"{INPUT_PREFIX}{stem}.yaml", "prep_dir": f"{PREP_PREFIX}eftu_switch/{cond}",
                        "topo_npz": f"{PREP_PREFIX}eftu_switch/{cond}/{run.name}/processed/structures/{stem}.npz",
                        "chains": chains, "atoms": sum(c["atoms"] for c in chains.values())}
    path = root / "systems.json"
    path.write_text(json.dumps(record, indent=1))
    return path


def compare(a: Path, b: Path) -> list[str]:
    """Files of two prepared folders that differ: arrays of ``.npz``, parsed ``.json``, bytes otherwise."""
    problems: list[str] = []
    files_a = {p.relative_to(a) for p in Path(a).rglob("*") if p.is_file()}
    files_b = {p.relative_to(b) for p in Path(b).rglob("*") if p.is_file()}
    for rel in sorted(files_a ^ files_b):
        problems.append(f"only in {'first' if rel in files_a else 'second'}: {rel}")
    for rel in sorted(files_a & files_b):
        pa, pb = Path(a) / rel, Path(b) / rel
        if pa.suffix == ".npz":
            # Boltz writes some fields as object arrays; the two folders compared are ones the user built
            za, zb = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
            if sorted(za.files) != sorted(zb.files):
                problems.append(f"{rel}: keys {sorted(za.files)} != {sorted(zb.files)}")
                continue
            for key in za.files:
                x, y = za[key], zb[key]
                if x.dtype == object or y.dtype == object:
                    same = x.shape == y.shape and x.tolist() == y.tolist()
                else:
                    same = x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
                if not same:
                    problems.append(f"{rel}[{key}] differs")
        elif pa.suffix == ".json":
            if json.loads(pa.read_text()) != json.loads(pb.read_text()):
                problems.append(f"{rel} differs")
        elif pa.read_bytes() != pb.read_bytes():
            problems.append(f"{rel} differs (bytes)")
    return problems


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["compare"]:
        ap = argparse.ArgumentParser(description="compare two prepared folders")
        ap.add_argument("first", type=Path)
        ap.add_argument("second", type=Path)
        a = ap.parse_args(argv[1:])
        problems = compare(a.first, a.second)
        print("\n".join(problems) if problems else "identical")
        return 1 if problems else 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaigns", type=Path, default=ROOT / "reproduce" / "campaigns")
    ap.add_argument("--inputs", type=Path, default=ROOT / "reproduce" / "inputs" / "boltz")
    ap.add_argument("--out", type=Path, default=ROOT / "reproduce" / "data" / "boltz_prep")
    ap.add_argument("--cache", type=Path, default=None, help="Boltz-2 cache with ccd.pkl and mols/")
    ap.add_argument("--only", nargs="+", default=None, help="input stems to prepare")
    ap.add_argument("--list", action="store_true", help="print the jobs and stop")
    args = ap.parse_args(argv)
    todo = [j for j in jobs(args.campaigns) if args.only is None or j.stem in args.only]
    for job in todo:
        line = f"{job.boltz_yaml} -> {job.run_dir}" + (f" (+ link {', '.join(job.links)})" if job.links else "")
        print(line, flush=True)
        if not args.list:
            prepare(job, inputs=args.inputs, out=args.out, cache=_cache_dir(args.cache))
    if not args.list and any(j.group.startswith("eftu_switch/") for j in todo):
        print("wrote", eftu_systems(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
