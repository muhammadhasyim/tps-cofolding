"""Boltz-2 confidence CVs route through tps_cofolding.cvs.model_chemistry without legacy refusal."""
from __future__ import annotations

from tps_cofolding.campaign.cvs import _pocket_plddt_factory_kwargs
from tps_cofolding.cvs.model_chemistry import session_cv_names


def test_pocket_plddt_is_accepted_as_session_cv() -> None:
    assert _pocket_plddt_factory_kwargs(None, ["rg", "pocket_plddt"]) == {}
    assert session_cv_names(["rg", "pocket_plddt", "confidence_score", "boltz_affinity"]) == [
        "pocket_plddt",
        "confidence_score",
        "boltz_affinity",
    ]


def test_other_cv_lists_need_no_confidence_arguments() -> None:
    assert _pocket_plddt_factory_kwargs(None, ["rg", "ligand_rmsd"]) == {}
