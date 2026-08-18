#!/usr/bin/env python3
"""Build official ConforNets membrane batches for TM_0287v2.

Default MSA is the ColabFold a3m from ``align-msa-server`` (see
``scripts/fetch_tm0287v2_colabfold_msa.py``). The old local AF2
``bfd_uniref_hits.a3m`` is kept only behind ``--allow-af2-msa``. That file
has no species tags, so OF3's ``max_seq_per_species=600`` caps the batch at
~610 rows and the paper 1024-row MSA redraw never happens.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TARGET_ID = "TM_0287v2"
STATE_REFS = ("4Q4A_B", "6QV1_B")
DEFAULT_ASSETS = Path("/scratch/mh7373/confornet_assets")
MIN_COLABFOLD_ROWS = 1024
# ColabFold API headers are not UniProt tr|...|_SPECIES/start-end, so OF3's
# default max_seq_per_species=600 treats them as one species and keeps ~600
# rows. Raise the cap so the 1024-row embedder redraw has a real pool.
COLABFOLD_MAX_SEQ_PER_SPECIES = 16384
A3M_CANDIDATES = (
    Path(
        "/scratch/mh7373/worktrees/tps-cofolding-ladder-of3p-fes"
        "/cache/of3p_msa/confornets/TM_0287v2/main/bfd_uniref_hits.a3m"
    ),
    Path(
        "/scratch/mh7373/tps-cofolding"
        "/cache/of3p_msa/confornets/TM_0287v2/main/bfd_uniref_hits.a3m"
    ),
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def ensure_usalign(root: Path) -> Path | None:
    """Copy the compiled USalign binary into this checkout if missing."""
    dest = root / "third_party" / "confornets" / "packages" / "USalign"
    if dest.is_file() and dest.stat().st_size > 1000:
        return dest
    candidates = (
        Path("/scratch/mh7373/tps-cofolding/third_party/confornets/packages/USalign"),
        root.parent.parent / "tps-cofolding" / "third_party" / "confornets" / "packages" / "USalign",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    for src in candidates:
        if src.is_file() and src.stat().st_size > 1000:
            shutil.copy2(src, dest)
            dest.chmod(0o755)
            logger.info("copied USalign %s -> %s", src, dest)
            return dest
    logger.warning("USalign binary not found; official evaluate.py will fail until it is compiled")
    return None


def count_a3m_sequences(path: Path) -> int:
    n = 0
    with Path(path).open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                n += 1
    return n


def count_colabfold_npz_rows(path: Path) -> int:
    import numpy as np

    payload = np.load(Path(path), allow_pickle=True)
    if "colabfold_main" not in payload.files:
        raise ValueError(f"{path} has no colabfold_main array")
    obj = payload["colabfold_main"].item()
    if not isinstance(obj, dict) or "msa" not in obj:
        raise ValueError(f"{path} colabfold_main is not an MSA dict")
    msa = obj["msa"]
    if getattr(msa, "ndim", 0) != 2:
        raise ValueError(f"{path} MSA has shape {getattr(msa, 'shape', None)}")
    return int(msa.shape[0])


def official_colabfold_query_msa(root: Path) -> Path | None:
    path = root / "cache" / "of3p_msa" / "confornets" / TARGET_ID / "query_msa.json"
    if path.is_file():
        return path.resolve()
    return None


def colabfold_a3m_candidates(root: Path) -> list[Path]:
    cache = root / "cache" / "of3p_msa" / "confornets" / TARGET_ID
    return [
        cache / "main" / "colabfold_main.a3m",
        cache / "msa" / "main" / "colabfold_main.a3m",
        *sorted(cache.glob("**/colabfold_main.a3m")),
        *sorted(cache.glob("**/*colabfold*.a3m")),
    ]


def resolve_colabfold_a3m(explicit: Path | None, root: Path, *, min_rows: int) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"ColabFold a3m not found: {path}")
    else:
        path = None
        for cand in colabfold_a3m_candidates(root):
            if cand.is_file() and cand.stat().st_size > 1024:
                path = cand.resolve()
                break
        if path is None:
            raise FileNotFoundError(
                "ColabFold a3m missing. Run "
                "scripts/fetch_tm0287v2_colabfold_msa.py first, or pass --a3m. "
                "Looked at:\n"
                + "\n".join(f"  {p}" for p in colabfold_a3m_candidates(root))
            )
    n = count_a3m_sequences(path)
    if n < int(min_rows):
        raise RuntimeError(
            f"{path} has {n} sequences; need >= {min_rows} so OF3 can redraw "
            "1024 MSA rows each diversity step"
        )
    return path


def resolve_a3m(explicit: Path | None, root: Path) -> Path:
    if explicit is not None:
        path = explicit.expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"TM_0287v2 a3m not found: {path}")
        return path.resolve()
    candidates = [
        root / "cache" / "of3p_msa" / "confornets" / TARGET_ID / "main" / "bfd_uniref_hits.a3m",
        *A3M_CANDIDATES,
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 1024:
            return path.resolve()
    raise FileNotFoundError(
        "TM_0287v2 UniRef30 a3m not found. Pass --a3m. Looked at:\n"
        + "\n".join(f"  {p}" for p in candidates)
    )


def load_source_query(root: Path) -> dict[str, Any]:
    src = (
        root
        / "third_party"
        / "confornets"
        / "assets"
        / "membrane"
        / "test_cases"
        / TARGET_ID
        / "query"
        / f"{TARGET_ID}.json"
    )
    if not src.is_file():
        raise FileNotFoundError(f"missing official query {src}")
    return json.loads(src.read_text(encoding="utf-8"))


def sequence_from_query(payload: dict[str, Any]) -> str:
    for chain in payload.get("chains") or []:
        seq = chain.get("sequence")
        if seq:
            return str(seq)
    raise ValueError("official TM_0287v2 query has no protein sequence")


def build_query_msa(sequence: str, a3m: Path) -> dict[str, Any]:
    """OF3 inference-query payload after MSA, for ``save_batches``."""
    return {
        "seeds": [42],
        "queries": {
            TARGET_ID: {
                "chains": [
                    {
                        "molecule_type": "protein",
                        "chain_ids": ["A"],
                        "sequence": sequence,
                        "main_msa_file_paths": [str(a3m)],
                    }
                ],
                "use_msas": True,
            }
        },
    }


def stage_membrane_assets(root: Path, assets_dir: Path) -> Path:
    """Copy TM_0287v2-only membrane assets + config.yaml into ``assets_dir``."""
    src_assets = root / "third_party" / "confornets" / "assets"
    src_tc = src_assets / "membrane" / "test_cases" / TARGET_ID
    if not src_tc.is_dir():
        raise FileNotFoundError(f"missing official test case {src_tc}")
    dest_mem = assets_dir / "membrane"
    dest_tc = dest_mem / "test_cases" / TARGET_ID
    dest_tc.parent.mkdir(parents=True, exist_ok=True)
    if dest_tc.exists():
        shutil.rmtree(dest_tc)
    shutil.copytree(src_tc, dest_tc)
    (dest_mem / "references.csv").write_text(
        "test_case,pdbidchain_i,pdbidchain_j\n"
        f"{TARGET_ID},{STATE_REFS[0]},{STATE_REFS[1]}\n",
        encoding="utf-8",
    )
    shutil.copy2(src_assets / "config.yaml", assets_dir / "config.yaml")
    return dest_mem


def write_query_files(dest_mem: Path, sequence: str, a3m: Path) -> tuple[Path, Path]:
    query = {"seeds": [42], "queries": {TARGET_ID: load_source_query_from_staged(dest_mem)}}
    query_path = dest_mem / "query.json"
    query_path.write_text(json.dumps(query, indent=2) + "\n", encoding="utf-8")
    msa_payload = build_query_msa(sequence, a3m)
    msa_path = dest_mem / "query_msa.json"
    msa_path.write_text(json.dumps(msa_payload, indent=2) + "\n", encoding="utf-8")
    return query_path, msa_path


def load_source_query_from_staged(dest_mem: Path) -> dict[str, Any]:
    src = dest_mem / "test_cases" / TARGET_ID / "query" / f"{TARGET_ID}.json"
    return json.loads(src.read_text(encoding="utf-8"))


def featurize_batches(
    query_msa: Path,
    batch_dir: Path,
    confornets_root: Path,
    *,
    max_seq_per_species: int | None = None,
) -> Path:
    if str(confornets_root) not in sys.path:
        sys.path.insert(0, str(confornets_root))
    from openfold3.core.data.framework.data_module import DataModule, DataModuleConfig
    from openfold3.core.data.pipelines.preprocessing.template import (
        TemplatePreprocessorSettings,
    )
    from openfold3.projects.of3_all_atom.config.dataset_config_components import (
        MSASettings,
        TemplateSettings,
    )
    from openfold3.projects.of3_all_atom.config.dataset_configs import (
        InferenceDatasetSpec,
        InferenceJobConfig,
    )
    from openfold3.projects.of3_all_atom.config.inference_query_format import (
        InferenceQuerySet,
    )
    from tqdm import tqdm
    import torch

    query_set = InferenceQuerySet.from_json(query_msa)
    msa_kwargs = {}
    if max_seq_per_species is not None:
        msa_kwargs["max_seq_per_species"] = int(max_seq_per_species)
    cfg = InferenceJobConfig(
        query_set=query_set,
        seeds=[42],
        msa=MSASettings(**msa_kwargs),
        template=TemplateSettings(),
        template_preprocessor_settings=TemplatePreprocessorSettings(mode="predict"),
    )
    batch_dir.mkdir(parents=True, exist_ok=True)
    dm = DataModule(
        DataModuleConfig(
            datasets=[InferenceDatasetSpec(config=cfg)],
            batch_size=1,
            num_workers=0,
        ),
    )
    dm.setup()
    written: Path | None = None
    for batch in tqdm(dm.predict_dataloader(), desc="batch"):
        qid = batch.get("query_id", [TARGET_ID])[0]
        if isinstance(qid, bytes):
            qid = qid.decode()
        out = batch_dir / f"{qid}.pt"
        torch.save(batch, out)
        written = out
    if written is None or not written.is_file():
        raise RuntimeError(f"save_batches did not write a batch under {batch_dir}")
    return written


def verify_batch(
    batch_path: Path,
    confornets_root: Path,
    *,
    min_msa_rows: int | None = None,
) -> None:
    if str(confornets_root) not in sys.path:
        sys.path.insert(0, str(confornets_root))
    import torch

    from confornet.data import PredictionQuery

    query = PredictionQuery.from_batch_file(batch_path, device=torch.device("cpu"))
    if not query.sequence:
        raise RuntimeError(f"{batch_path} loaded with empty sequence")
    msa = query.batch.get("msa")
    n_msa = int(msa.shape[1]) if msa is not None and hasattr(msa, "shape") else 0
    logger.info(
        "loaded %s sequence_len=%d msa_rows=%d",
        batch_path,
        len(query.sequence),
        n_msa,
    )
    if min_msa_rows is not None and n_msa < int(min_msa_rows):
        raise RuntimeError(
            f"{batch_path} has {n_msa} MSA rows; need >= {min_msa_rows} for 1024-row redraw"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=None, help="Repository root")
    p.add_argument(
        "--assets-dir",
        type=Path,
        default=DEFAULT_ASSETS,
        help="Scratch ConforNets assets-dir (not the git tree)",
    )
    p.add_argument(
        "--a3m",
        type=Path,
        default=None,
        help="Explicit a3m. Default looks for ColabFold colabfold_main.a3m",
    )
    p.add_argument(
        "--msa-source",
        choices=("colabfold", "af2"),
        default="colabfold",
        help="colabfold is the official redrawable MSA; af2 is the old local hhblits file",
    )
    p.add_argument(
        "--allow-af2-msa",
        action="store_true",
        help="Same as --msa-source af2 (shallow, no 1024-row redraw)",
    )
    p.add_argument(
        "--min-msa-rows",
        type=int,
        default=MIN_COLABFOLD_ROWS,
        help="Refuse ColabFold MSAs shallower than this (default 1024)",
    )
    p.add_argument(
        "--query-msa-json",
        type=Path,
        default=None,
        help="Official align-msa-server query_msa.json (npz paths). Overrides --a3m.",
    )
    p.add_argument(
        "--skip-featurize",
        action="store_true",
        help="Write query_msa.json only; do not run OF3 save_batches",
    )
    p.add_argument(
        "--skip-verify",
        action="store_true",
        help="Do not load the written .pt with PredictionQuery",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    root = (args.root or repo_root()).resolve()
    assets_dir = args.assets_dir.resolve()
    source = "af2" if args.allow_af2_msa else str(args.msa_source)
    dest_mem = stage_membrane_assets(root, assets_dir)
    ensure_usalign(root)
    query_msa_json = args.query_msa_json
    if query_msa_json is None and source == "colabfold":
        query_msa_json = official_colabfold_query_msa(root)
    if query_msa_json is not None:
        query_msa_json = query_msa_json.expanduser().resolve()
        if not query_msa_json.is_file():
            raise FileNotFoundError(query_msa_json)
        payload = json.loads(query_msa_json.read_text(encoding="utf-8"))
        npz_paths = []
        for chain in (payload.get("queries") or {}).get(TARGET_ID, {}).get("chains") or []:
            raw = chain.get("main_msa_file_paths") or []
            if isinstance(raw, str):
                raw = [raw]
            npz_paths.extend(raw)
        n_raw = 0
        for p in npz_paths:
            path = Path(p)
            if path.suffix == ".npz":
                n_raw = max(n_raw, count_colabfold_npz_rows(path))
        if n_raw < int(args.min_msa_rows):
            raise SystemExit(
                f"{query_msa_json} ColabFold npz has {n_raw} rows; "
                f"need >= {args.min_msa_rows}"
            )
        msa_path = dest_mem / "query_msa.json"
        shutil.copy2(query_msa_json, msa_path)
        logger.info(
            "msa_source=colabfold_npz query_msa=%s n_sequences=%d",
            query_msa_json,
            n_raw,
        )
    elif source == "colabfold":
        a3m = resolve_colabfold_a3m(args.a3m, root, min_rows=int(args.min_msa_rows))
        sequence = sequence_from_query(load_source_query(root))
        _, msa_path = write_query_files(dest_mem, sequence, a3m)
        logger.info("msa_source=colabfold a3m=%s n_sequences=%d", a3m, count_a3m_sequences(a3m))
    else:
        a3m = resolve_a3m(args.a3m, root)
        if a3m.suffix.lower() != ".a3m":
            raise SystemExit(f"refusing non-a3m MSA {a3m}; do not pass Stockholm files")
        logger.warning(
            "using AF2 a3m %s; OF3 will cap species-less MSAs at ~600 rows",
            a3m,
        )
        sequence = sequence_from_query(load_source_query(root))
        _, msa_path = write_query_files(dest_mem, sequence, a3m)
        logger.info("msa_source=af2 a3m=%s n_sequences=%d", a3m, count_a3m_sequences(a3m))
    if args.skip_featurize:
        return 0
    confornets_root = root / "third_party" / "confornets"
    old_batch = dest_mem / "batch" / f"{TARGET_ID}.pt"
    backup = dest_mem / "batch" / f"{TARGET_ID}.af2.pt"
    if old_batch.is_file() and not backup.is_file():
        shutil.copy2(old_batch, backup)
        logger.info("backed up previous batch to %s", backup)
    species_cap = COLABFOLD_MAX_SEQ_PER_SPECIES if source == "colabfold" else None
    batch_path = featurize_batches(
        msa_path,
        dest_mem / "batch",
        confornets_root,
        max_seq_per_species=species_cap,
    )
    logger.info("wrote %s", batch_path)
    if not args.skip_verify:
        verify_batch(
            batch_path,
            confornets_root,
            min_msa_rows=int(args.min_msa_rows) if source == "colabfold" else None,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
