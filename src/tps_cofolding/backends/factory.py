"""Backend factory: session + kernel + capability for cofolding models."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

from tps_cofolding.backends.atom_layout import LayoutRemappingKernel, backend_to_boltz_permutation
from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel
from tps_cofolding.evaluation.tps.reverse_sde_kernel import ScoreTemperingReverseSDEKernel

BackendName = Literal["boltz2", "decaf_boltz1", "protenix", "of3p"]

__all__ = [
    "BackendName",
    "build_tps_kernel_from_session",
    "capability_for_session",
    "maybe_wrap_layout_remap",
]


def capability_for_session(session: object, backend: BackendName) -> CofoldBackendCapability:
    """Infer capability metadata from a loaded eval session."""
    if backend == "boltz2":
        bundle = session.bundle  # type: ignore[attr-defined]
        n_atoms = int(bundle.atom_mask.shape[-1])
        return CofoldBackendCapability(
            name="boltz2",
            n_atoms=n_atoms,
            has_explicit_hydrogens=getattr(bundle, "all_atom_topology", None) is not None,
        )
    if backend == "decaf_boltz1":
        inner = getattr(session, "session", session)
        cap = getattr(inner, "capability", None) or getattr(session, "capability", None)
        if cap is not None:
            return cap
        n_atoms = int(getattr(inner, "n_atoms", getattr(session, "n_atoms", 0)))
        return CofoldBackendCapability(
            name="decaf_boltz1",
            n_atoms=n_atoms,
            has_explicit_hydrogens=False,
        )
    if backend == "protenix":
        cap = getattr(session, "capability", None)
        if cap is not None:
            return cap
        n_atoms = int(getattr(session, "n_atoms", 0))
        return CofoldBackendCapability(
            name="protenix",
            n_atoms=n_atoms,
            has_explicit_hydrogens=False,
        )
    if backend == "of3p":
        cap = getattr(session, "capability", None)
        if cap is not None:
            return cap
        n_atoms = int(getattr(session, "n_atoms", 0))
        return CofoldBackendCapability(
            name="of3p",
            n_atoms=n_atoms,
            has_explicit_hydrogens=False,
        )
    raise ValueError(f"unknown backend: {backend!r}")


def maybe_wrap_layout_remap(
    kernel: TPSForwardKernel,
    *,
    backend_keys: Sequence[tuple[str, int, str]] | None,
    boltz_keys: Sequence[tuple[str, int, str]] | None,
) -> TPSForwardKernel:
    """Wrap ``kernel`` with a Boltz-order remapper when keys differ.

    Raises if keys are required but missing (non-Boltz backends must supply them).
    """
    if backend_keys is None or boltz_keys is None:
        return kernel
    perm = backend_to_boltz_permutation(backend_keys, boltz_keys)
    if np.array_equal(perm, np.arange(len(perm))):
        return kernel
    return LayoutRemappingKernel(inner=kernel, permutation=perm)  # type: ignore[return-value]


def _use_reverse_sde(session: object) -> bool:
    if bool(getattr(session, "use_reverse_sde", False)):
        return True
    cfg = getattr(session, "cfg", None) or {}
    return bool(cfg.get("use_reverse_sde", False))


def build_tps_kernel_from_session(
    session: object,
    backend: BackendName,
    *,
    n_sde_steps: int | None = None,
    boltz_atom_keys: Sequence[tuple[str, int, str]] | None = None,
    require_layout: bool | None = None,
) -> TPSForwardKernel:
    """Construct a :class:`TPSForwardKernel` for the requested cofolding backend.

    Non-Boltz backends are wrapped with :class:`LayoutRemappingKernel` when
    ``session.backend_atom_keys`` and ``boltz_atom_keys`` (or
    ``session.boltz_atom_keys``) are both available. Missing keys raise when
    ``require_layout`` is True (default for reverse-SDE / ``TPS_STRICT_LAYOUT``).
    """
    from tps_cofolding.backends.atom_layout import strict_layout_enabled

    kernel: TPSForwardKernel
    if backend == "boltz2":
        bundle = session.bundle  # type: ignore[attr-defined]
        if _use_reverse_sde(session):
            from tps_cofolding.evaluation.tps.boltz_reverse_sde_kernel import (
                BoltzReverseSDEKernel,
            )

            kernel = BoltzReverseSDEKernel(bundle.core, n_steps=n_sde_steps)
        else:
            kernel = BoltzHeunKernel(bundle.core, n_steps=n_sde_steps)
        return kernel

    if backend == "decaf_boltz1":
        if _use_reverse_sde(session):
            kernel = ScoreTemperingReverseSDEKernel(session, n_steps=n_sde_steps)
        else:
            from tps_cofolding.backends.decaf.kernel import DeCAFKernel

            inner = getattr(session, "session", session)
            kernel = DeCAFKernel(inner, n_steps=n_sde_steps)  # type: ignore[arg-type]
    elif backend == "protenix":
        if _use_reverse_sde(session):
            kernel = ScoreTemperingReverseSDEKernel(session, n_steps=n_sde_steps)
        else:
            from tps_cofolding.backends.protenix.kernel import ProtenixKernel

            kernel = ProtenixKernel(session, n_steps=n_sde_steps)  # type: ignore[arg-type]
    elif backend == "of3p":
        if _use_reverse_sde(session):
            kernel = ScoreTemperingReverseSDEKernel(session, n_steps=n_sde_steps)
        else:
            from tps_cofolding.backends.of3p.kernel import OF3pKernel

            kernel = OF3pKernel(session, n_steps=n_sde_steps)  # type: ignore[arg-type]
    else:
        raise ValueError(f"unknown backend: {backend!r}")

    if require_layout is None:
        require_layout = bool(_use_reverse_sde(session) or strict_layout_enabled())

    backend_keys = getattr(session, "backend_atom_keys", None)
    boltz_keys = boltz_atom_keys or getattr(session, "boltz_atom_keys", None)
    if backend_keys is None or boltz_keys is None:
        if require_layout:
            raise RuntimeError(
                f"backend={backend!r} requires session.backend_atom_keys and "
                "boltz_atom_keys for layout remapping; refusing identity fallback "
                "that would silently corrupt CVs. Attach keys at session build time."
            )
        return kernel
    return maybe_wrap_layout_remap(
        kernel, backend_keys=backend_keys, boltz_keys=boltz_keys
    )
