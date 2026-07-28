#!/usr/bin/env python3
"""Idempotent download of multi-model checkpoints (OF3p, Protenix, ConforMix, DeCAF).

Uses plain HTTPS + huggingface_hub (no aws/hf CLIs required). Logs size and
sha256 for each artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Repo-relative defaults (never env-var dependent for our launch path).
OF3P_CACHE = ROOT / ".cache" / "openfold"
PROTENIX_ROOT = ROOT / ".cache" / "protenix"


def _sha256(path: Path, *, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _log(msg: str) -> None:
    print(f"[fetch-weights] {msg}", flush=True)


def _download_https(url: str, dest: Path) -> Path:
    import shutil
    import subprocess

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        _log(f"exists: {dest} ({dest.stat().st_size} bytes, sha256={_sha256(dest)[:16]}…)")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".partial")
    _log(f"downloading {url} -> {dest}")
    # Prefer curl (system CA bundle) — conda/pixi Python often fails SSL verify
    # against some S3 / regional hosts.
    curl = shutil.which("curl")
    if curl:
        subprocess.run(
            [curl, "-fL", "--retry", "3", "-o", str(tmp), url],
            check=True,
        )
    else:
        try:
            import certifi
            import ssl

            ctx = ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(url, context=ctx) as resp, tmp.open("wb") as out:  # noqa: S310
                shutil.copyfileobj(resp, out)
        except Exception:
            urllib.request.urlretrieve(url, tmp)  # noqa: S310
    tmp.replace(dest)
    _log(f"wrote {dest} ({dest.stat().st_size} bytes, sha256={_sha256(dest)[:16]}…)")
    return dest


def fetch_of3p(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    url = "https://openfold3-data.s3.amazonaws.com/openfold3-parameters/of3-p2-155k.pt"
    dest = cache / "of3-p2-155k.pt"
    _download_https(url, dest)
    # Pointer file consumed by some openfold3 helpers.
    (cache / "ckpt_root").write_text(str(cache.resolve()) + "\n", encoding="utf-8")
    return dest


def fetch_protenix(root: Path) -> Path:
    ckpt_dir = root / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    name = "protenix_base_default_v1.0.0.pt"
    url = (
        "https://protenix.tos-cn-beijing.volces.com/checkpoint/"
        "protenix_base_default_v1.0.0.pt"
    )
    dest = ckpt_dir / name
    _download_https(url, dest)
    return dest


def fetch_protenix_common(root: Path) -> Path:
    """Download Protenix ``common/`` inference cache into ``{root}/common``."""
    common = root / "common"
    common.mkdir(parents=True, exist_ok=True)
    # Marker checked by doctor --strict.
    marker = common / ".tps_inference_cache_ok"
    assets = {
        "components.cif": (
            "https://protenix.tos-cn-beijing.volces.com/common/components.cif"
        ),
        "components.cif.rdkit_mol.pkl": (
            "https://protenix.tos-cn-beijing.volces.com/common/"
            "components.cif.rdkit_mol.pkl"
        ),
        "obsolete_release_date.csv": (
            "https://protenix.tos-cn-beijing.volces.com/common/"
            "obsolete_release_date.csv"
        ),
        "clusters-by-entity-40.txt": (
            "https://protenix.tos-cn-beijing.volces.com/common/"
            "clusters-by-entity-40.txt"
        ),
    }
    # Prefer Protenix's own URL table when importable (keeps names in sync).
    try:
        sys.path.insert(0, str(ROOT / "third_party" / "Protenix"))
        from protenix.web_service.dependency_url import URL  # type: ignore

        for key, fname in (
            ("ccd_components_file", "components.cif"),
            ("ccd_components_rdkit_mol_file", "components.cif.rdkit_mol.pkl"),
            ("obsolete_release_data_csv", "obsolete_release_date.csv"),
            ("pdb_cluster_file", "clusters-by-entity-40.txt"),
        ):
            if key in URL:
                assets[fname] = URL[key]
    except Exception as exc:  # noqa: BLE001
        _log(f"using hardcoded Protenix common URLs ({exc})")

    for fname, url in assets.items():
        _download_https(url, common / fname)
    marker.write_text("ok\n", encoding="utf-8")
    _log(f"Protenix common cache ready: {common}")
    return common


def fetch_conformix(cache: Path) -> tuple[Path, Path]:
    cache.mkdir(parents=True, exist_ok=True)
    ckpt = cache / "boltz1_conf.ckpt"
    ccd = cache / "ccd.pkl"
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub required for ConforMix weights; "
            "pip install huggingface_hub or use the default pixi env"
        ) from exc

    if not ckpt.is_file():
        _log("downloading boltz1_conf.ckpt from boltz-community/boltz-1")
        path = hf_hub_download(
            repo_id="boltz-community/boltz-1",
            filename="boltz1_conf.ckpt",
            local_dir=str(cache),
        )
        Path(path).replace(ckpt) if Path(path) != ckpt else None
        _log(f"wrote {ckpt} ({ckpt.stat().st_size} bytes)")
    else:
        _log(f"exists: {ckpt}")

    if not ccd.is_file():
        # Prefer symlink to the DeCAF/Boltz CCD already on disk.
        for candidate in (
            ROOT / ".cache" / "decaf" / "ccd.pkl",
            ROOT / ".cache" / "boltz" / "ccd.pkl",
        ):
            if candidate.is_file():
                ccd.symlink_to(candidate.resolve())
                _log(f"symlinked ccd.pkl -> {candidate}")
                break
        else:
            _log("downloading ccd.pkl from boltz-community/boltz-1")
            path = hf_hub_download(
                repo_id="boltz-community/boltz-1",
                filename="ccd.pkl",
                local_dir=str(cache),
            )
            if Path(path) != ccd:
                Path(path).replace(ccd)
    else:
        _log(f"exists: {ccd}")
    return ckpt, ccd


def verify_decaf(cache: Path) -> Path:
    ckpt = cache / "decaf_ckpt.ckpt"
    if not ckpt.is_file():
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise SystemExit(
                f"DeCAF checkpoint missing at {ckpt} and huggingface_hub unavailable"
            ) from exc
        _log("downloading decaf_ckpt.ckpt from genesisml/decaf")
        path = hf_hub_download(
            repo_id="genesisml/decaf",
            filename="decaf_ckpt.ckpt",
            local_dir=str(cache),
        )
        if Path(path) != ckpt:
            Path(path).replace(ckpt)
    _log(f"DeCAF ok: {ckpt} ({ckpt.stat().st_size} bytes)")
    return ckpt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stacks",
        nargs="+",
        default=["of3p", "protenix", "conformix", "decaf"],
        choices=["of3p", "protenix", "conformix", "decaf", "all"],
        help="Which weight stacks to fetch",
    )
    args = parser.parse_args(argv)
    stacks = set(args.stacks)
    if "all" in stacks:
        stacks = {"of3p", "protenix", "conformix", "decaf"}

    if "of3p" in stacks:
        fetch_of3p(OF3P_CACHE)
    if "protenix" in stacks:
        fetch_protenix(PROTENIX_ROOT)
        fetch_protenix_common(PROTENIX_ROOT)
    if "conformix" in stacks:
        fetch_conformix(ROOT / ".cache" / "boltz1")
    if "decaf" in stacks:
        verify_decaf(ROOT / ".cache" / "decaf")

    _log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
