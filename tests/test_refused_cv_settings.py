"""Settings that need the confidence rescoring, which this release does not include, are refused by name."""
from __future__ import annotations

import pytest

from tps_cofolding.campaign.cvs import _pocket_plddt_factory_kwargs


def test_pocket_plddt_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="pocket_plddt"):
        _pocket_plddt_factory_kwargs(None, ["rg", "pocket_plddt"])


def test_other_cv_lists_need_no_confidence_arguments() -> None:
    assert _pocket_plddt_factory_kwargs(None, ["rg", "ligand_rmsd"]) == {}
