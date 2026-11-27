"""Avoid unrelated downloads when a Boltz-2 sampling cache is prepared."""
from pathlib import Path


def ensure_boltz2_sampling_assets(cache: Path) -> None:
    # The upstream helper also downloads unused affinity weights and the
    # original molecule tarball, even if extracted molecules already exist.
    if (cache / "boltz2_conf.ckpt").is_file() and (cache / "mols").is_dir():
        return
    from boltz.main import download_boltz2

    download_boltz2(cache)
