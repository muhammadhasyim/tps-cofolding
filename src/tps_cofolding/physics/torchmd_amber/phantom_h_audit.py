"""Audit TorchMD Amber bakes for inventory hydrogen slots with phantom parameters.

Phantom H slots are inventory hydrogens that failed Boltz→OpenMM mapping at bake
time and received neutral defaults (charge=0, epsilon=0, no bonded terms).

After the Glu/Asp ionized-variant bake fix, CCD inventory slots HE2 (GLU) and
HD2 (ASP) are expected policy phantoms: present in Boltz inventory but absent
from ff14SB ionized templates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from tps_cofolding.io.atom_naming import is_hydrogen_atom_name

# Inventory H atom names with no ff14SB ionized-template counterpart (pH 7 policy).
EXPECTED_POLICY_PHANTOM_H_BY_ATOM: dict[str, frozenset[str]] = {
    "HE2": frozenset({"GLU", "GLH"}),
    "HD2": frozenset({"ASP", "ASH"}),
}


def is_expected_policy_phantom_hydrogen(
    key: tuple[str, int, str],
    *,
    residue_names: dict[tuple[str, int], str] | None = None,
) -> bool:
    """Return True when *key* is a known Glu/Asp carboxylate policy phantom slot."""
    chain, resseq, aname = key
    atom = str(aname).strip().upper()
    allowed_res = EXPECTED_POLICY_PHANTOM_H_BY_ATOM.get(atom)
    if allowed_res is None:
        return False
    if residue_names is None:
        # HE2/HD2 only appear on Glu/Asp in standard protein CCD inventory.
        return True
    res_name = str(residue_names.get((str(chain), int(resseq)), "")).strip().upper()
    return res_name in allowed_res


@dataclass(frozen=True)
class PhantomHydrogenReport:
    """Per-target phantom hydrogen audit summary."""

    target_name: str
    artifact_path: str
    n_boltz: int
    n_h_inventory: int
    n_phantom_h: int
    n_expected_policy_phantom_h: int
    phantom_keys: tuple[tuple[str, int, str], ...]
    phantom_without_bonded: tuple[tuple[str, int, str], ...]
    unexpected_phantom_keys: tuple[tuple[str, int, str], ...]

    @property
    def n_unexpected_phantom_h(self) -> int:
        return len(self.unexpected_phantom_keys)

    @property
    def ok(self) -> bool:
        return self.n_unexpected_phantom_h == 0


def _bonded_atom_indices(bonded: Any) -> set[int]:
    """Collect Boltz indices participating in any bonded interaction."""
    indices: set[int] = set()
    for attr in ("bond_i", "bond_j", "ang_i", "ang_j", "ang_k", "tor_i", "tor_j", "tor_k", "tor_l"):
        tensor = getattr(bonded, attr, None)
        if tensor is None or not hasattr(tensor, "numel") or tensor.numel() == 0:
            continue
        indices.update(int(x) for x in tensor.detach().cpu().tolist())
    return indices


def audit_phantom_hydrogens_from_params(
    params: Any,
    atom_keys: Sequence[tuple[str, int, str]] | None = None,
    *,
    target_name: str = "",
    artifact_path: str = "",
    charge_tol: float = 1e-8,
    epsilon_tol: float = 1e-12,
    residue_names: dict[tuple[str, int], str] | None = None,
) -> PhantomHydrogenReport:
    """Inspect baked :class:`TorchAmberGBParams` for phantom inventory H slots."""
    keys = tuple(atom_keys) if atom_keys is not None else tuple(
        params.metadata.get("atom_keys") or ()
    )
    n_boltz = int(params.n_boltz)
    if keys and len(keys) != n_boltz:
        raise ValueError(
            f"atom_keys length {len(keys)} != params.n_boltz {n_boltz}"
        )

    boltz_to_omm = np.asarray(params.boltz_to_omm, dtype=np.int64).reshape(-1)
    if boltz_to_omm.shape[0] < n_boltz:
        raise ValueError(
            f"boltz_to_omm length {boltz_to_omm.shape[0]} < n_boltz {n_boltz}"
        )

    charge = params.nonbonded.charge_e.detach().cpu().numpy().reshape(-1)
    epsilon = params.nonbonded.epsilon_kj.detach().cpu().numpy().reshape(-1)
    bonded_indices = _bonded_atom_indices(params.bonded)

    phantom_keys: list[tuple[str, int, str]] = []
    phantom_no_bond: list[tuple[str, int, str]] = []
    unexpected_phantom_keys: list[tuple[str, int, str]] = []
    n_expected_policy = 0
    n_h = 0
    for i in range(n_boltz):
        if keys:
            if not is_hydrogen_atom_name(str(keys[i][2])):
                continue
            n_h += 1
            key: tuple[str, int, str] = keys[i]
        else:
            zero_charge = abs(float(charge[i])) <= charge_tol
            zero_eps = float(epsilon[i]) <= epsilon_tol
            if not (zero_charge and zero_eps):
                continue
            n_h += 1
            key = ("?", -1, f"slot_{i}")

        unmapped = int(boltz_to_omm[i]) < 0
        zero_charge = abs(float(charge[i])) <= charge_tol
        zero_eps = float(epsilon[i]) <= epsilon_tol
        is_phantom = unmapped or (zero_charge and zero_eps)
        if not is_phantom:
            continue
        phantom_keys.append(key)
        if is_expected_policy_phantom_hydrogen(key, residue_names=residue_names):
            n_expected_policy += 1
        else:
            unexpected_phantom_keys.append(key)
        if i not in bonded_indices:
            phantom_no_bond.append(key)

    return PhantomHydrogenReport(
        target_name=target_name,
        artifact_path=artifact_path,
        n_boltz=n_boltz,
        n_h_inventory=n_h,
        n_phantom_h=len(phantom_keys),
        n_expected_policy_phantom_h=n_expected_policy,
        phantom_keys=tuple(phantom_keys),
        phantom_without_bonded=tuple(phantom_no_bond),
        unexpected_phantom_keys=tuple(unexpected_phantom_keys),
    )


def validate_no_phantom_hydrogens(
    params: Any,
    atom_keys: Sequence[tuple[str, int, str]] | None = None,
    *,
    target_name: str = "",
    artifact_path: str = "",
    residue_names: dict[tuple[str, int], str] | None = None,
) -> None:
    """Raise ``ValueError`` when any unexpected inventory H slot has phantom FF params."""
    report = audit_phantom_hydrogens_from_params(
        params,
        atom_keys,
        target_name=target_name,
        artifact_path=artifact_path,
        residue_names=residue_names,
    )
    if report.ok:
        return
    sample = ", ".join(
        f"{c}:{r}:{a}" for c, r, a in report.unexpected_phantom_keys[:8]
    )
    suffix = "..." if len(report.unexpected_phantom_keys) > 8 else ""
    raise ValueError(
        f"TorchMD Amber bake for {target_name or 'artifact'} has "
        f"{report.n_unexpected_phantom_h} unexpected phantom hydrogen slot(s) "
        f"({report.n_expected_policy_phantom_h} expected Glu/Asp policy phantoms). "
        f"Examples: {sample}{suffix}. "
        f"Rebuild the torch_amber artifact with aligned all_atom_topology."
    )


__all__ = [
    "EXPECTED_POLICY_PHANTOM_H_BY_ATOM",
    "PhantomHydrogenReport",
    "audit_phantom_hydrogens_from_params",
    "is_expected_policy_phantom_hydrogen",
    "validate_no_phantom_hydrogens",
]
