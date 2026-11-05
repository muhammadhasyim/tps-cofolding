"""Score one shard of a condition's frame list with the restrained AMBER protocol (OBC2), on CUDA.

Each frame is scored in the protein-only scope and, for complexes, the assembly scope
(:func:`scripts.analysis.eftu_pooled_mbar.amber_restrained.score_frames`: guarded hydrogen minimization, heavy atoms
restrained at 25 kJ/mol/Å², restraint-free single point, with cached System and persistent Contexts per template and
scope). Every ``sens_every``-th frame also gets the 10 and 50 kJ/mol/Å² sensitivity. Results append to
``amber_strings/results/<cond>/shard_<i>.jsonl``, one line per frame, and frames already there are skipped, so a
requeued task resumes.

Usage (inside a GPU job)::

    python -m scripts.analysis.eftu_pooled_mbar.amber_strings_job --cond apo --shard 0 --n-shards 8 [--platform CUDA]

``--rescore-assembly TAG`` re-scores only the assembly scope of frames whose assembly result does not carry
``assembly_protocol == TAG`` (after a fix to the assembly system); each new line copies the frame's earlier ok
protein result, and frames without one get both scopes. The reader keeps the last line per frame.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.analysis.eftu_pooled_mbar.cells import OUT


class SlimTerminal:
    """The rows of one cell that route_coords.py fetched from the archive (``"slim": true`` frame lists), indexed by
    their terminal-ensemble row like :class:`Terminal`."""

    def __init__(self, path: Path, template: Path):
        z = np.load(path)
        self._at = {int(r): i for i, r in enumerate(z["row"])}
        self.round = dict(zip(map(int, z["row"]), map(int, z["round"])))
        self.walker = dict(zip(map(int, z["row"]), map(int, z["walker"])))
        self._xyz = z["coords"]
        self.template = Path(template)

    def coords(self, rows) -> np.ndarray:
        return np.asarray(self._xyz[[self._at[int(r)] for r in rows]], dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cond", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--n-shards", type=int, required=True)
    ap.add_argument("--platform", default="CUDA")
    ap.add_argument("--limit", type=int, default=0, help="score at most this many frames (timing tests)")
    ap.add_argument("--sens-every", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=25, help="frames per score_frames batch within each method")
    ap.add_argument("--tag", default="", help="output-file tag, so jobs sharded differently never share a file")
    ap.add_argument("--root", type=Path, default=OUT / "amber_strings",
                    help="holds frames/<cond>.json and results/<cond>/ (route_frames.py writes other roots)")
    ap.add_argument("--rescore-assembly", default="", metavar="TAG",
                    help="re-score the assembly scope of frames whose assembly_protocol is not TAG")
    a = ap.parse_args()

    from scripts.analysis.eftu_pooled_mbar.amber_restrained import score_frames
    from scripts.progress_report.render_paper_insets import Terminal

    spec = json.loads((a.root / "frames" / f"{a.cond}.json").read_text())
    frames = spec["frames"][a.shard::a.n_shards]
    out = a.root / "results" / a.cond / f"shard_{a.tag}{a.shard:03d}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    def scored() -> set[tuple[str, int]]:
        # a frame counts as done only if every scope scored; rejected frames are retried (their old line stays,
        # the reader keeps the last line per frame). Any shard file counts: frame lists are rebuilt as strings
        # change, and wrap steps and array tasks shard the same list differently.
        keys = set()
        for shard_file in sorted(out.parent.glob("shard_*.jsonl")):
            for line in shard_file.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if all(isinstance(r.get(sc), dict) and r[sc].get("status") == "ok" for sc in
                       (["protein_amber"] + ([] if a.cond == "apo" else ["assembly_amber"]))) and (
                        not a.rescore_assembly or r["assembly_amber"].get("assembly_protocol") == a.rescore_assembly):
                    keys.add((r["method"], r["row"]))
        return keys

    def protein_done() -> dict[tuple[str, int], dict]:
        prot = {}
        for shard_file in sorted(out.parent.glob("shard_*.jsonl")):
            for line in shard_file.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(r.get("protein_amber"), dict) and r["protein_amber"].get("status") == "ok":
                    prot[(r["method"], r["row"])] = r["protein_amber"]
        return prot

    done = scored()
    import openmm as mm

    mm.Platform.getPlatformByName(a.platform)  # fail now, not as one rejected line per frame
    terms: dict[str, Terminal] = {}
    scopes = ["protein_amber"] + ([] if a.cond == "apo" else ["assembly_amber"])
    if a.rescore_assembly and a.cond == "apo":
        raise SystemExit("--rescore-assembly needs a condition with an assembly scope")

    # Group pending frames by method so each method's template mmCIF and scopes stay warm in cache
    by_method: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    n_queued = 0
    for i, f in enumerate(frames):
        key = (f["method"], int(f["row"]))
        if key in done:
            continue
        if a.limit and n_queued >= a.limit:
            break
        by_method[f["method"]].append((i, f))
        n_queued += 1

    n = 0
    t0 = time.time()
    batch_sz = max(1, int(a.batch_size))
    with out.open("a") as fh:
        for m, m_items in by_method.items():
            if m not in terms:
                terms[m] = (SlimTerminal(Path(spec["slim_cells"][m]), Path(spec["template"])) if spec.get("slim")
                            else Terminal(Path(spec["cells"][m])))
            t = terms[m]
            for b_start in range(0, len(m_items), batch_sz):
                done = scored()  # another job may have scored these meanwhile
                batch = [x for x in m_items[b_start : b_start + batch_sz] if (m, int(x[1]["row"])) not in done]
                if not batch:
                    continue
                rows = []
                batch_sens = []
                for orig_i, f in batch:
                    row_idx = int(f["row"])
                    if "round" in f and (
                        int(t.round[row_idx]) != int(f["round"]) or int(t.walker[row_idx]) != int(f["walker"])
                    ):
                        raise RuntimeError(
                            f"{m} row {row_idx}: terminal file holds round {int(t.round[row_idx])} walker "
                            f"{int(t.walker[row_idx])}, the frame list expects {f['round']}/{f['walker']}"
                        )
                    rows.append(row_idx)
                    batch_sens.append((10.0, 50.0) if (orig_i % a.sens_every == 0) else ())

                coords_arr = t.coords(rows)
                batch_xyz = [np.asarray(coords_arr[k], dtype=np.float64) for k in range(len(rows))]
                scope_results: dict[str, list[dict]] = {}
                prev = protein_done() if a.rescore_assembly else {}
                need_protein = not a.rescore_assembly or any((m, r) not in prev for r in rows)
                for scope in (scopes if need_protein else ["assembly_amber"]):
                    res_list = score_frames(
                        t.template,
                        batch_xyz,
                        scope=scope,
                        platform=a.platform,
                        k_sensitivity_list=batch_sens,
                    )
                    for r_sc in res_list:
                        if "CUDA_ERROR" in str(r_sc.get("reason", "")):  # the platform, not the frame: stop here
                            raise SystemExit(f"[{a.cond} shard {a.shard}] {r_sc['reason']}")
                    scope_results[scope] = res_list

                for k, (_orig_i, f) in enumerate(batch):
                    row_idx = rows[k]
                    rec = {
                        "method": m,
                        "row": row_idx,
                        "round": int(t.round[row_idx]),
                        "walker": int(t.walker[row_idx]),
                        "sources": f["sources"],
                    }
                    for scope in scopes:
                        rec[scope] = scope_results[scope][k] if scope in scope_results else prev[(m, row_idx)]
                    fh.write(json.dumps(rec, default=float) + "\n")
                    fh.flush()
                    n += 1
                    if n % 25 == 0:
                        print(f"[{a.cond} shard {a.shard}] {n} frames, {(time.time() - t0) / n:.1f} s/frame", flush=True)
    print(f"[{a.cond} shard {a.shard}] done: {n} new frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
