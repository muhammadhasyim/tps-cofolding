"""Fetch and validate ColabFold / MMseqs2 MSAs for Boltz YAML ``msa:`` paths."""

from __future__ import annotations

from pathlib import Path

from tps_cofolding._deprecation import warn_deprecated

warn_deprecated(
    "tps_cofolding.data.msa_fetch",
    replacement="precomputed MSA files referenced by existing Boltz YAML",
)

DEFAULT_MSA_SERVER_URL = "https://api.colabfold.com"
# Stub files are ``>query\\nSEQ\\n`` (~2 lines / 1 sequence).
MIN_REAL_MSA_SEQUENCES = 10


def count_a3m_sequences(path: Path) -> int:
    """Count FASTA/A3M records (``>`` headers) in *path*."""
    n = 0
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                n += 1
    return n


def is_stub_msa(path: Path, *, min_sequences: int = MIN_REAL_MSA_SEQUENCES) -> bool:
    """Return True if *path* is missing or has fewer than *min_sequences* records."""
    if not path.is_file() or path.stat().st_size <= 0:
        return True
    return count_a3m_sequences(path) < int(min_sequences)


def require_real_msa(
    path: Path,
    *,
    min_sequences: int = MIN_REAL_MSA_SEQUENCES,
) -> int:
    """Raise if *path* is a stub; return sequence count otherwise."""
    n = count_a3m_sequences(path) if path.is_file() else 0
    if n < int(min_sequences):
        raise RuntimeError(
            f"MSA at {path} looks like a stub (n_sequences={n} < {min_sequences}). "
            "Fetch a real ColabFold MSA first, e.g.\n"
            "  pixi run python scripts/fetch_boltz_msa_server.py --boltz-yaml <yaml>\n"
            "Do not point Boltz at a query-only .a3m: that disables the MSA server.",
        )
    return n


def fetch_colabfold_msa(
    sequence: str,
    out_a3m: Path,
    *,
    work_dir: Path,
    host_url: str = DEFAULT_MSA_SERVER_URL,
    use_env: bool = True,
    min_sequences: int = MIN_REAL_MSA_SEQUENCES,
) -> int:
    """Fetch an unpaired MSA via ColabFold API and write ``out_a3m``.

    Returns the number of sequences written.
    """
    seq = str(sequence).strip().upper()
    if not seq or any(c not in "ACDEFGHIKLMNPQRSTVWYBXZJUO" for c in seq):
        raise ValueError(f"invalid protein sequence (len={len(seq)})")

    from boltz.data.msa.mmseqs2 import run_mmseqs2

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(work_dir / "unpaired")
    a3m_list = run_mmseqs2(
        [seq],
        prefix,
        use_env=bool(use_env),
        use_pairing=False,
        host_url=str(host_url),
    )
    if not a3m_list or not str(a3m_list[0]).strip():
        raise RuntimeError(f"MSA server returned empty result for {out_a3m}")
    text = str(a3m_list[0]).strip() + "\n"
    # Normalize first header to >query for readability (Boltz accepts any header).
    lines = text.splitlines()
    if lines and lines[0].startswith(">"):
        lines[0] = ">query"
        text = "\n".join(lines) + "\n"
    out_a3m = Path(out_a3m)
    out_a3m.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_a3m.with_suffix(".tmp.a3m")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out_a3m)
    return require_real_msa(out_a3m, min_sequences=min_sequences)


def msa_path_from_boltz_yaml(
    boltz_yaml: Path,
    *,
    repo_root: Path | None = None,
) -> tuple[str, Path]:
    """Return ``(sequence, msa_path)`` for the first protein chain in a Boltz YAML."""
    import yaml

    from tps_cofolding.paths import repo_root as default_repo_root

    root = Path(repo_root) if repo_root is not None else default_repo_root()
    data = yaml.safe_load(boltz_yaml.read_text(encoding="utf-8")) or {}
    for entry in data.get("sequences") or []:
        protein = entry.get("protein") if isinstance(entry, dict) else None
        if not isinstance(protein, dict):
            continue
        seq = str(protein.get("sequence") or "").strip()
        msa_key = protein.get("msa")
        if not seq:
            raise ValueError(f"missing protein sequence in {boltz_yaml}")
        if not msa_key:
            raise ValueError(
                f"{boltz_yaml} has no protein.msa path; add one or use use_msa_server "
                "without a stub file",
            )
        msa_path = Path(msa_key) if Path(msa_key).is_absolute() else root / msa_key
        return seq, msa_path
    raise ValueError(f"no protein entry in {boltz_yaml}")


__all__ = [
    "DEFAULT_MSA_SERVER_URL",
    "MIN_REAL_MSA_SEQUENCES",
    "count_a3m_sequences",
    "fetch_colabfold_msa",
    "is_stub_msa",
    "msa_path_from_boltz_yaml",
    "require_real_msa",
]
