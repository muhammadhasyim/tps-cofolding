"""Round 4 WS13: pool CV name resolution."""

from __future__ import annotations

from tps_cofolding.data.pool_cv_config import resolve_sampler_eval_cv_names


def test_resolve_sampler_eval_cv_names_skips_blank_explicit_entries() -> None:
    """Bug: blank opes.bias_cv entries were kept as empty strings."""
    resolved = resolve_sampler_eval_cv_names(
        opes_cv_names=(" ", " ligand_contacts ", ""),
        mlip_backend="amber_gb_cuda",
    )
    assert resolved == ("ligand_contacts",)


def test_resolve_sampler_eval_cv_names_falls_back_when_explicit_all_blank() -> None:
    resolved = resolve_sampler_eval_cv_names(
        opes_cv_names=(" ", ""),
        mlip_backend="amber_gb_cuda",
    )
    assert resolved == ("ligand_rmsd", "ligand_contacts")
