"""Conditioning of a model session: the identity, and the hook by which a perturbation of the input features runs
before the trunk."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "ConditioningPerturbation",
    "IdentityConditioning",
    "apply_feats_perturbation",
    "perturbation_from_id",
]


@runtime_checkable
class ConditioningPerturbation(Protocol):
    """Mutate a session / feats so the trunk/SDE sees a perturbed conditioning ``c``."""

    conditioning_id: str

    def perturb(self, session: Any) -> Any:
        """Return a (possibly cloned) session with perturbed conditioning."""
        ...

    def perturb_feats(self, feats: dict[str, Any]) -> dict[str, Any]:
        """Return a deep-copied feats dict with MSA / pair features mutated."""
        ...


@dataclass(frozen=True)
class IdentityConditioning:
    """No-op: full MSA, identity trunk latents."""

    conditioning_id: str = "full_msa"

    def perturb(self, session: Any) -> Any:
        return session

    def perturb_feats(self, feats: dict[str, Any]) -> dict[str, Any]:
        return copy.deepcopy(feats)


def apply_feats_perturbation(
    feats: dict[str, Any],
    perturbation: ConditioningPerturbation | None,
) -> dict[str, Any]:
    """Apply a feats-level perturbation, or deep-copy if ``None``/identity."""
    if perturbation is None:
        return copy.deepcopy(feats)
    if hasattr(perturbation, "perturb_feats"):
        return perturbation.perturb_feats(feats)
    # Fallback for protocol objects that only implement session.perturb
    return copy.deepcopy(feats)


def perturbation_from_id(conditioning_id: str) -> ConditioningPerturbation:
    """Parse a conditioning_id string into a perturbation object."""
    cid = str(conditioning_id).strip().lower()
    if cid in ("", "full_msa", "none", "identity", "boltz2"):
        return IdentityConditioning()
    if cid.startswith(("shallow_msa", "afsample3", "msa_column_mask")):
        raise ValueError(
            f"conditioning_id {conditioning_id!r} names an MSA perturbation, which this release does not include; "
            "the supported conditioning is 'full_msa'"
        )
    raise ValueError(f"unknown conditioning_id: {conditioning_id!r}")


