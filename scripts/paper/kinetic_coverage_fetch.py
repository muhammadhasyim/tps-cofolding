"""Fetch the frozen-snapshot sample tables (samples.csv: round and every dumped CV per sample) of a few cells from the
Hugging Face cold tier into this folder, leaving the tiered tree untouched: download each tar-shard pack once, extract
only the members needed, delete the pack.

    HF_HOME=/scratch/mh7373/.huggingface /scratch/mh7373/tools/hf-storage/bin/python scripts/paper/kinetic_coverage_fetch.py
"""
import json, shutil, tarfile, collections
from pathlib import Path
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parents[2] / "outputs/analysis/scaling_laws/kinetic_20261109"
B = Path("/scratch/mh7373/tps-cofolding/outputs/analysis/matrix_freeze_20261020")
CELLS = [("ablation_5x11_af3", "cryptic", m) for m in ("iid", "opes_metad", "opes_explore")] \
    + [("ablation_5x11_af3", "mek1", m) for m in ("iid", "opes_metad", "opes_explore")] \
    + [("ablation_5x11_af3", "1a9u", "iid"), ("ablation_5x11_af3_nofreeze", "1a9u", "opes_metad"),
       ("ablation_5x11_af3_nofreeze", "1a9u", "opes_explore")] \
    + [("ablation_5x11_af3", "chignolin", m) for m in ("iid", "opes_metad", "opes_explore")]
packs = collections.defaultdict(list)
for root, t, m in CELLS:
    out = HERE / "samples" / f"{t}__{m}.csv"
    if out.is_file():
        continue
    src = B / root / t / m / "samples.csv"
    if src.is_file():
        shutil.copyfile(src, out); print("copied local", t, m, flush=True); continue
    rec = src.with_name("samples.csv.hf-archive.json")
    if not rec.is_file():
        print("no receipt", t, m, flush=True); continue
    j = json.loads(rec.read_text())
    packs[(j["repo_id"], j["revision"], j["remote_path"])].append((j["local_member"], out))
tmp = HERE / "restore_tmp"
for (repo, rev, remote), members in packs.items():
    print("downloading", remote[-24:], "for", [o.name for _, o in members], flush=True)
    p = Path(hf_hub_download(repo_id=repo, filename=remote, repo_type="dataset", revision=rev, local_dir=tmp))
    with tarfile.open(p) as tar:
        for member, out in members:
            with tar.extractfile(member) as s, out.open("wb") as o:
                shutil.copyfileobj(s, o)
            print("  extracted", out.name, out.stat().st_size // 10**6, "MB", flush=True)
    p.unlink()
shutil.rmtree(tmp, ignore_errors=True)
print("done", flush=True)
