"""Which CV columns a run stored, and landscapes of the model along named dump CVs.

Reweights collected samples to ``p_model`` (score/noise tempering or plain
explore bias) and estimates 1-D / 2-D landscapes along any CV
columns stored on the samples — including physical
descriptors (ligand–pocket distance, orientation, contacts) that are not the
OPES bias axes.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import yaml

from tps_cofolding.io.cv_dump import parse_dump_cvs, stored_replica0_cv_names
from tps_cofolding.enhanced.from_campaign import composite_cv_names_for_bias, resolve_bias_config_from_campaign

__all__ = [
    "load_campaign_dict",
    "resolve_cv_column",
    "stored_cv_names_from_campaign",
]


def load_campaign_dict(path: str | Any) -> dict[str, Any]:
    """Load a study campaign YAML into a plain dict."""
    from pathlib import Path

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"campaign YAML must be a mapping: {path}")
    return raw


def stored_cv_names_from_campaign(campaign: Mapping[str, Any]) -> list[str]:
    """CV column order of the sample vectors of a run of ``campaign``."""
    bias_cfg = resolve_bias_config_from_campaign(dict(campaign))
    study = campaign.get("study") or {}
    fes = study.get("fes") if isinstance(study, Mapping) else {}
    dump = parse_dump_cvs(fes if isinstance(fes, dict) else {})
    explore_aux = (campaign.get("bias") or {}).get("aux_cvs") or ()
    aux_cvs = tuple(str(c) for c in explore_aux)
    return stored_replica0_cv_names(
        composite_cv_names_for_bias(bias_cfg),
        aux_cvs,
        dump_cvs=dump,
    )


def resolve_cv_column(
    cv_name: str,
    stored_cv_names: Sequence[str],
    *,
    sample_cv_len: int,
) -> int:
    """Map a CV name to a column index; fail if missing or out of range."""
    names = [str(n) for n in stored_cv_names]
    if cv_name not in names:
        raise KeyError(
            f"CV {cv_name!r} not in stored sample columns {names}",
        )
    idx = int(names.index(cv_name))
    if idx < 0 or idx >= int(sample_cv_len):
        raise IndexError(
            f"CV {cv_name!r} -> column {idx} but samples only have "
            f"{sample_cv_len} column(s) {names}",
        )
    return idx


