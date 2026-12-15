"""Canonical Boltz atom-order layout fingerprinting and remapping.

All TPS CVs and ``native_x1`` caches are indexed by position in Boltz
``AllAtomTopology.atom_keys`` order ``(chain_id, resseq, atom_name)``. Non-Boltz
backends emit coordinates in their own order; this module builds a strict
permutation into Boltz order and wraps kernels so every frame is remapped
before CVs / PDB / ensemble export see the path.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath

__all__ = [
    "AtomKey",
    "LayoutRemappingKernel",
    "STRICT_LAYOUT_ENV",
    "assert_layout_keys_match",
    "backend_to_boltz_permutation",
    "layout_fingerprint",
    "layout_sidecar_path",
    "permute_coords",
    "read_layout_sidecar",
    "set_strict_layout_override",
    "strict_layout_enabled",
    "write_layout_sidecar",
]

AtomKey = tuple[str, int, str]
STRICT_LAYOUT_ENV = "TPS_STRICT_LAYOUT"

# CLI / study override (``None`` = use default True for non-Boltz safety).
_STRICT_LAYOUT_OVERRIDE: bool | None = None


def set_strict_layout_override(value: bool | None) -> None:
    """Set process-wide strict-layout override from OneOPES CLI / study."""
    global _STRICT_LAYOUT_OVERRIDE
    _STRICT_LAYOUT_OVERRIDE = value


def strict_layout_enabled(*, default: bool = True) -> bool:
    """Whether layout remapping / sidecars are required.

    Precedence: CLI/study override via :func:`set_strict_layout_override`, else
    ``default`` (True for non-Boltz launch safety). ``TPS_STRICT_LAYOUT`` is
    not required for launch.
    """
    if _STRICT_LAYOUT_OVERRIDE is not None:
        return bool(_STRICT_LAYOUT_OVERRIDE)
    # Legacy env still honored when explicitly set; otherwise use default.
    if STRICT_LAYOUT_ENV in os.environ:
        raw = os.environ.get(STRICT_LAYOUT_ENV, "").strip().lower()
        return raw in {"1", "true", "yes", "on"}
    return bool(default)


def _normalize_key(key: Sequence[Any]) -> AtomKey:
    if len(key) < 3:
        raise ValueError(f"atom key must be (chain, resseq, atom_name); got {key!r}")
    chain = str(key[0]).strip()
    resseq = int(key[1])
    name = str(key[2]).strip().upper()
    return chain, resseq, name


def layout_fingerprint(atom_keys: Sequence[AtomKey] | Sequence[Sequence[Any]]) -> str:
    """Stable SHA-256 of the canonical atom-key sequence."""
    norm = [_normalize_key(k) for k in atom_keys]
    payload = json.dumps(norm, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def backend_to_boltz_permutation(
    backend_keys: Sequence[AtomKey] | Sequence[Sequence[Any]],
    boltz_keys: Sequence[AtomKey] | Sequence[Sequence[Any]],
) -> np.ndarray:
    """Return permutation ``p`` such that ``coords_boltz[i] = coords_backend[p[i]]``.

    Raises
    ------
    RuntimeError
        If any Boltz key is missing from the backend inventory (no partial maps).
    """
    backend_norm = [_normalize_key(k) for k in backend_keys]
    boltz_norm = [_normalize_key(k) for k in boltz_keys]
    index_by_key: dict[AtomKey, int] = {}
    for i, key in enumerate(backend_norm):
        # First occurrence wins; duplicates are rare and ambiguous.
        index_by_key.setdefault(key, i)
    missing: list[AtomKey] = []
    perm: list[int] = []
    for key in boltz_norm:
        idx = index_by_key.get(key)
        if idx is None:
            missing.append(key)
        else:
            perm.append(idx)
    if missing:
        preview = ", ".join(repr(k) for k in missing[:8])
        more = f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""
        raise RuntimeError(
            "backend atom inventory cannot map into Boltz layout; refusing "
            "identity fallback that would silently corrupt CVs. Missing keys: "
            f"{preview}{more}"
        )
    return np.asarray(perm, dtype=np.int64)


def permute_coords(
    coords: torch.Tensor | np.ndarray,
    permutation: np.ndarray | Sequence[int],
) -> torch.Tensor | np.ndarray:
    """Apply atom permutation on the second-to-last axis of ``(..., N, 3)``."""
    perm = np.asarray(permutation, dtype=np.int64)
    if isinstance(coords, np.ndarray):
        if coords.ndim < 2:
            raise ValueError(f"coords must be (..., N, 3); got shape {coords.shape}")
        return coords[..., perm, :]
    if coords.ndim < 2:
        raise ValueError(f"coords must be (..., N, 3); got shape {tuple(coords.shape)}")
    idx = torch.as_tensor(perm, device=coords.device, dtype=torch.long)
    return coords.index_select(dim=-2, index=idx)


def layout_sidecar_path(native_x1_path: Path | str) -> Path:
    """Sidecar JSON path next to a ``*_native_x1.npz`` cache."""
    path = Path(native_x1_path)
    # foo_native_x1.npz -> foo_native_x1.layout.json
    return path.with_suffix(".layout.json") if path.suffix == ".npz" else Path(str(path) + ".layout.json")


def write_layout_sidecar(
    native_x1_path: Path | str,
    atom_keys: Sequence[AtomKey] | Sequence[Sequence[Any]],
    *,
    source: str = "",
) -> Path:
    """Write ``{fingerprint, n_atoms, source}`` next to a native cache."""
    path = layout_sidecar_path(native_x1_path)
    payload = {
        "fingerprint": layout_fingerprint(atom_keys),
        "n_atoms": len(list(atom_keys)),
        "source": str(source),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def read_layout_sidecar(native_x1_path: Path | str) -> dict[str, Any] | None:
    """Return sidecar dict or ``None`` if absent."""
    path = layout_sidecar_path(native_x1_path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def assert_layout_keys_match(
    *,
    expected_fingerprint: str,
    actual_keys: Sequence[AtomKey] | Sequence[Sequence[Any]],
    context: str,
) -> None:
    """Raise if fingerprints disagree (always hard-fail)."""
    actual = layout_fingerprint(actual_keys)
    if actual != expected_fingerprint:
        raise RuntimeError(
            f"atom-layout fingerprint mismatch ({context}): "
            f"expected={expected_fingerprint[:16]}… actual={actual[:16]}…"
        )


@dataclass
class LayoutRemappingKernel:
    """Wrap a :class:`TPSForwardKernel` and permute every frame into Boltz order."""

    inner: Any
    permutation: np.ndarray

    @property
    def device(self) -> torch.device:
        return self.inner.device

    @property
    def n_steps(self) -> int:
        return int(self.inner.n_steps)

    def _inverse_permutation(self) -> np.ndarray:
        inv = np.empty_like(self.permutation)
        inv[self.permutation] = np.arange(self.permutation.size, dtype=np.int64)
        return inv

    def _remap_path(self, path: TPSPath) -> TPSPath:
        traj = permute_coords(path.trajectory, self.permutation)
        assert isinstance(traj, torch.Tensor)
        # Stored noise increments are per atom, so they follow the trajectory
        # into Boltz order; generate_suffix maps overrides back.
        step_eps = path.step_eps
        if step_eps is not None:
            step_eps = permute_coords(step_eps, self.permutation)
        step_tilt_dir = path.step_tilt_dir
        if step_tilt_dir is not None:
            step_tilt_dir = permute_coords(step_tilt_dir, self.permutation)
        return TPSPath(
            trajectory=traj,
            sigmas=path.sigmas,
            step_eps=step_eps,
            step_noise_var=path.step_noise_var,
            step_rot=path.step_rot,
            step_trans=path.step_trans,
            step_quat=path.step_quat,
            step_aug_identity=path.step_aug_identity,
            step_logw=path.step_logw,
            step_score_linear=path.step_score_linear,
            step_score_quadratic=path.step_score_quadratic,
            step_eps_quadratic=path.step_eps_quadratic,
            step_noise_dof=path.step_noise_dof,
            step_tilt_logw=path.step_tilt_logw,
            step_tilt_dir=step_tilt_dir,
            step_tilt_shift=path.step_tilt_shift,
            step_noise_scale=path.step_noise_scale,
            step_shell_quadratic=path.step_shell_quadratic,
            step_virial=path.step_virial,
        )

    def generate_path(self, **kwargs: Any) -> TPSPath:
        return self._remap_path(self.inner.generate_path(**kwargs))

    def generate_suffix(self, x_k: torch.Tensor, start_step: int, **kwargs: Any) -> TPSPath:
        # Incoming coordinates are already in Boltz order (from a prior remap
        # or from a Boltz-native path). Invert the permutation for the backend.
        inv = self._inverse_permutation()
        x_backend = permute_coords(x_k, inv)
        assert isinstance(x_backend, torch.Tensor)
        overrides = kwargs.get("step_eps_override")
        if overrides is not None:
            kwargs["step_eps_override"] = [permute_coords(eps, inv) for eps in overrides]
        # The prefix velocity is a per-atom field like the coordinates; the
        # rigid augmentations are atom-independent and pass through.
        velocity = kwargs.get("prefix_velocity")
        if velocity is not None:
            kwargs["prefix_velocity"] = permute_coords(velocity, inv)
        return self._remap_path(
            self.inner.generate_suffix(x_backend, start_step, **kwargs)
        )

    def score_tempering_log_weight(self, path: TPSPath, score_scale: float) -> float:
        fn = getattr(self.inner, "score_tempering_log_weight", None)
        if fn is None:
            raise AttributeError(
                "inner kernel does not implement score_tempering_log_weight"
            )
        return float(fn(path, score_scale))
