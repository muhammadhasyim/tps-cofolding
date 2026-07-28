"""Level-A/B conditioning perturbations for the TPS perturbation ladder.

Perturbations mutate a feature batch *before* the reverse-SDE / trunk runs.
They are not themselves ``SamplerCore`` backends — they wrap a chassis
(OF3p / Boltz) conditioning object.

Boltz-2 MSA layout (post-collate, ``B`` batch dim)::

    msa, msa_mask, msa_paired, has_deletion, deletion_value : (B, N_MSA, N_RES)
    deletion_mean : (B, N_RES)
    profile       : (B, N_RES, num_tokens)

MSA depth axis is dim 1. Residue axis is the last dim of ``msa``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch

__all__ = [
    "ConditioningPerturbation",
    "ConforNetPhi",
    "IdentityConditioning",
    "MSAColumnMask",
    "ShallowMSA",
    "apply_feats_perturbation",
    "boltz_unk_token_id",
    "log_path_density_under",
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


def boltz_unk_token_id() -> int:
    """Return Boltz protein UNK token id (22), falling back if boltz is absent."""
    try:
        from boltz.data import const as boltz_const

        return int(boltz_const.token_ids["UNK"])
    except Exception:  # noqa: BLE001
        return 22


@dataclass(frozen=True)
class IdentityConditioning:
    """No-op: full MSA, identity trunk latents."""

    conditioning_id: str = "full_msa"

    def perturb(self, session: Any) -> Any:
        return session

    def perturb_feats(self, feats: dict[str, Any]) -> dict[str, Any]:
        return copy.deepcopy(feats)


@dataclass(frozen=True)
class ShallowMSA:
    """Subsample MSA rows to ``max_rows`` (default 8)."""

    max_rows: int = 8
    conditioning_id: str = "shallow_msa"

    def __post_init__(self) -> None:
        if self.max_rows < 1:
            raise ValueError(f"max_rows must be >= 1, got {self.max_rows}")
        object.__setattr__(
            self,
            "conditioning_id",
            f"shallow_msa_{int(self.max_rows)}",
        )

    def perturb(self, session: Any) -> Any:
        sess = _clone_session(session)
        batch = _get_batch(sess)
        if batch is None:
            return sess
        _set_batch(sess, self.perturb_feats(batch))
        return sess

    def perturb_feats(self, feats: dict[str, Any]) -> dict[str, Any]:
        return _subsample_msa_rows(copy.deepcopy(feats), self.max_rows)


@dataclass(frozen=True)
class MSAColumnMask:
    """AFsample3-style MSA column masking: replace residue columns with UNK."""

    mask_prob: float = 0.2
    seed: int = 0
    gap_token: int | None = None  # None → Boltz UNK (22)
    conditioning_id: str = "msa_column_mask"

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.mask_prob) <= 1.0):
            raise ValueError(f"mask_prob must be in [0,1], got {self.mask_prob}")
        if self.gap_token is None:
            object.__setattr__(self, "gap_token", boltz_unk_token_id())
        object.__setattr__(
            self,
            "conditioning_id",
            f"afsample3_p{self.mask_prob:g}_s{int(self.seed)}",
        )

    def perturb(self, session: Any) -> Any:
        sess = _clone_session(session)
        batch = _get_batch(sess)
        if batch is None:
            return sess
        _set_batch(sess, self.perturb_feats(batch))
        return sess

    def perturb_feats(self, feats: dict[str, Any]) -> dict[str, Any]:
        return _mask_msa_columns(
            copy.deepcopy(feats),
            mask_prob=float(self.mask_prob),
            seed=int(self.seed),
            gap_token=int(self.gap_token if self.gap_token is not None else boltz_unk_token_id()),
        )


@dataclass(frozen=True)
class ConforNetPhi:
    """Apply a ConforNet channel-wise affine transform on pre-Pairformer ``z``.

    ``ckpt`` may be a path to a state-dict with keys ``weight`` / ``bias`` of
    shape ``(C,)`` applied as ``z' = weight * z + bias`` on the channel axis.
    Production use requires a real checkpoint; ``allow_identity=True`` keeps
    the identity path for unit tests only.
    """

    ckpt: str | Path | None = None
    conditioning_id: str = "confornet_phi"
    allow_identity: bool = False

    def __post_init__(self) -> None:
        if self.ckpt is not None:
            object.__setattr__(
                self,
                "conditioning_id",
                f"confornet_{Path(self.ckpt).stem}",
            )
        elif not self.allow_identity:
            raise ValueError(
                "ConforNetPhi requires ckpt=... in production; pass "
                "allow_identity=True only for unit tests"
            )

    def perturb(self, session: Any) -> Any:
        sess = _clone_session(session)
        if self.ckpt is None:
            return sess
        cond = getattr(sess, "conditioning", None)
        if cond is None:
            return sess
        z = getattr(cond, "z", None)
        if z is None:
            z = getattr(cond, "pair_z", None)
        if z is None or not torch.is_tensor(z):
            return sess
        z_new = _apply_channel_affine(z, self.ckpt)
        new_cond = copy.copy(cond)
        if hasattr(new_cond, "z"):
            try:
                object.__setattr__(new_cond, "z", z_new)
            except Exception:  # noqa: BLE001
                setattr(new_cond, "z", z_new)
        elif hasattr(new_cond, "pair_z"):
            try:
                object.__setattr__(new_cond, "pair_z", z_new)
            except Exception:  # noqa: BLE001
                setattr(new_cond, "pair_z", z_new)
        try:
            object.__setattr__(sess, "conditioning", new_cond)
        except Exception:  # noqa: BLE001
            setattr(sess, "conditioning", new_cond)
        return sess

    def perturb_feats(self, feats: dict[str, Any]) -> dict[str, Any]:
        # ConforNet acts on trunk z, not MSA feats; feats pass through.
        return copy.deepcopy(feats)

    def apply_to_z(self, z: torch.Tensor) -> torch.Tensor:
        """Apply the channel affine to a trunk pair embedding ``z``."""
        if self.ckpt is None:
            return z
        return _apply_channel_affine(z, self.ckpt)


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


def perturbation_from_id(
    conditioning_id: str,
    *,
    confornet_ckpt: str | Path | None = None,
    allow_confornet_identity: bool = False,
) -> ConditioningPerturbation:
    """Parse a conditioning_id string into a perturbation object."""
    cid = str(conditioning_id).strip().lower()
    if cid in ("", "full_msa", "none", "identity", "boltz2"):
        return IdentityConditioning()
    if cid.startswith("shallow_msa"):
        parts = cid.split("_")
        rows = 8
        if parts[-1].isdigit():
            rows = int(parts[-1])
        return ShallowMSA(max_rows=rows)
    if cid.startswith("afsample3") or cid.startswith("msa_column_mask"):
        # afsample3_p0.2_s0
        p = 0.2
        seed = 0
        for tok in cid.split("_"):
            if tok.startswith("p") and tok[1:]:
                try:
                    p = float(tok[1:])
                except ValueError:
                    pass
            if tok.startswith("s") and tok[1:].isdigit():
                seed = int(tok[1:])
        return MSAColumnMask(mask_prob=p, seed=seed)
    if cid.startswith("confornet"):
        if confornet_ckpt is None and not allow_confornet_identity:
            raise ValueError(
                "confornet model_id requires confornet_ckpt=... "
                "(or allow_confornet_identity=True for unit tests only)"
            )
        return ConforNetPhi(
            ckpt=confornet_ckpt,
            allow_identity=bool(allow_confornet_identity),
        )
    raise ValueError(f"unknown conditioning_id: {conditioning_id!r}")


def log_path_density_under(
    path: Any,
    *,
    score_fn: Any,
    conditioning_session: Any,
    score_scale: float = 1.0,
) -> float:
    """Exact path log-density under conditioning ``c`` (Level A/B cross-eval).

    Costs ``L`` denoiser calls. ``score_fn(x, sigma, session) -> score`` must
    evaluate the model score under the given conditioning session.

    For Gaussian reverse-SDE steps with base mean ``mu = x + h s``:

        log P(x_{j+1}|x_j) = -||x_{j+1} - mu||^2 / (2h) + const

    Constants cancel in replica-exchange ratios, so we return the sum of
    quadratic terms only (up to an additive path-independent offset).
    """
    del score_scale  # gamma handled by ScoreTempering elsewhere
    traj = path.trajectory
    sigmas = path.sigmas
    n_steps = int(traj.shape[0]) - 1
    total = 0.0
    for j in range(n_steps):
        sigma_j = float(sigmas[j].item())
        sigma_jp1 = float(sigmas[j + 1].item())
        h = sigma_j * sigma_j - sigma_jp1 * sigma_jp1
        if h <= 0.0:
            continue
        x_j = traj[j]
        x_jp1 = traj[j + 1]
        s = score_fn(x_j, sigma_j, conditioning_session)
        mu = x_j + h * s
        r = x_jp1 - mu
        total += float((-0.5 / h) * (r * r).sum().item())
    return total


# ---------------------------------------------------------------------------
# Batch helpers (OF3p / Boltz feature dicts)
# ---------------------------------------------------------------------------


_MSA_DEPTH_KEYS = (
    "msa",
    "msa_mask",
    "msa_paired",
    "has_deletion",
    "deletion_value",
    "deletion",  # alternate key name in some featurizers
)


def _clone_session(session: Any) -> Any:
    """Shallow-copy session and deep-copy conditioning so perturbations don't alias."""
    sess = copy.copy(session)
    cond = getattr(sess, "conditioning", None)
    if cond is not None:
        new_cond = copy.copy(cond)
        batch = getattr(new_cond, "batch", None)
        if batch is not None:
            try:
                object.__setattr__(new_cond, "batch", copy.deepcopy(batch))
            except Exception:  # noqa: BLE001
                setattr(new_cond, "batch", copy.deepcopy(batch))
        try:
            object.__setattr__(sess, "conditioning", new_cond)
        except Exception:  # noqa: BLE001
            setattr(sess, "conditioning", new_cond)
    elif hasattr(sess, "batch"):
        try:
            object.__setattr__(sess, "batch", copy.deepcopy(sess.batch))
        except Exception:  # noqa: BLE001
            setattr(sess, "batch", copy.deepcopy(getattr(sess, "batch")))
    return sess


def _get_batch(session: Any) -> Any | None:
    cond = getattr(session, "conditioning", None)
    if cond is not None and hasattr(cond, "batch"):
        return cond.batch
    # OF3p: session.core.conditioning.batch
    core = getattr(session, "core", None)
    if core is not None:
        core_cond = getattr(core, "conditioning", None)
        if core_cond is not None and hasattr(core_cond, "batch"):
            return core_cond.batch
    # Boltz eval session: network_condition_kwargs["feats"]
    nck = getattr(session, "network_condition_kwargs", None)
    if isinstance(nck, dict) and "feats" in nck:
        return nck["feats"]
    bundle = getattr(session, "bundle", None)
    if bundle is not None:
        core = getattr(bundle, "core", None)
        if core is not None:
            nck = getattr(core, "network_condition_kwargs", None)
            if isinstance(nck, dict) and "feats" in nck:
                return nck["feats"]
    return getattr(session, "batch", None)


def _set_batch(session: Any, batch: Any) -> None:
    cond = getattr(session, "conditioning", None)
    if cond is not None and hasattr(cond, "batch"):
        try:
            object.__setattr__(cond, "batch", batch)
        except Exception:  # noqa: BLE001
            setattr(cond, "batch", batch)
        return
    core = getattr(session, "core", None)
    if core is not None:
        core_cond = getattr(core, "conditioning", None)
        if core_cond is not None and hasattr(core_cond, "batch"):
            try:
                object.__setattr__(core_cond, "batch", batch)
            except Exception:  # noqa: BLE001
                setattr(core_cond, "batch", batch)
            return
    setattr(session, "batch", batch)


def _msa_depth_axis(t: torch.Tensor) -> int | None:
    """Return the MSA-depth axis for a depth-indexed tensor, or None if N/A.

    Layouts:
    - (N_MSA, N_RES)           → axis 0
    - (B, N_MSA, N_RES)        → axis 1
    - (B, N_MSA, N_RES, ...)   → axis 1
    """
    if t.ndim < 2:
        return None
    if t.ndim == 2:
        return 0
    # Batched: (B, N_MSA, ...)
    return 1


def _subsample_msa_rows(batch: Any, max_rows: int) -> Any:
    """Subsample MSA feature tensors along the sequence-depth axis.

    Does **not** truncate residue-indexed tensors (``profile``, ``deletion_mean``).
    After slicing depth tensors, recomputes ``profile`` / ``deletion_mean`` from
    the remaining MSA rows when possible.
    """
    if not isinstance(batch, dict):
        return batch
    out = dict(batch)
    for key in _MSA_DEPTH_KEYS:
        if key not in out or not torch.is_tensor(out[key]):
            continue
        t = out[key]
        axis = _msa_depth_axis(t)
        if axis is None:
            continue
        if t.shape[axis] > max_rows:
            out[key] = t.narrow(axis, 0, max_rows).contiguous()
    _recompute_msa_derived(out)
    return out


def _mask_msa_columns(
    batch: Any,
    *,
    mask_prob: float,
    seed: int,
    gap_token: int,
) -> Any:
    if not isinstance(batch, dict) or "msa" not in batch:
        return batch
    out = dict(batch)
    msa = out["msa"]
    if not torch.is_tensor(msa):
        return out
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    # Mask along residue axis (last dim)
    L = int(msa.shape[-1])
    col_mask = torch.rand(L, generator=g) < float(mask_prob)
    msa_new = msa.clone()
    msa_new[..., col_mask] = int(gap_token)
    out["msa"] = msa_new
    _recompute_msa_derived(out)
    return out


def _recompute_msa_derived(batch: dict[str, Any]) -> None:
    """Refresh ``profile`` / ``deletion_mean`` from current ``msa`` / deletions."""
    msa = batch.get("msa")
    if not torch.is_tensor(msa):
        return
    # msa: (..., N_MSA, N_RES) integer tokens
    try:
        from boltz.data import const as boltz_const

        n_tokens = int(boltz_const.num_tokens)
    except Exception:  # noqa: BLE001
        n_tokens = 33
    needs_profile = "profile" in batch and torch.is_tensor(batch["profile"])
    if needs_profile:
        # Skip when MSA values are out of token range (unit-test fixtures).
        if int(msa.max().item()) < n_tokens and int(msa.min().item()) >= 0:
            one_hot = torch.nn.functional.one_hot(
                msa.long(), num_classes=n_tokens
            ).float()
            # Mean over MSA depth → profile (..., N_RES, C)
            depth_axis = -3 if one_hot.ndim >= 4 else 0
            batch["profile"] = one_hot.mean(dim=depth_axis)

    del_key = "deletion_value" if "deletion_value" in batch else "deletion"
    deletion = batch.get(del_key)
    if torch.is_tensor(deletion) and "deletion_mean" in batch:
        # deletion: (..., N_MSA, N_RES) → mean over depth
        d_axis = _msa_depth_axis(deletion)
        if d_axis is not None:
            batch["deletion_mean"] = deletion.float().mean(dim=d_axis)
    if torch.is_tensor(deletion) and "has_deletion" in batch:
        batch["has_deletion"] = (deletion != 0).to(dtype=batch["has_deletion"].dtype)


def _apply_channel_affine(z: torch.Tensor, ckpt: str | Path) -> torch.Tensor:
    state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    weight = state["weight"].to(dtype=z.dtype, device=z.device)
    bias = state["bias"].to(dtype=z.dtype, device=z.device)
    c = int(z.shape[-1])
    if int(weight.numel()) != c or int(bias.numel()) != c:
        raise ValueError(
            f"ConforNetPhi ckpt channel mismatch: z[..., {c}] vs "
            f"weight={int(weight.numel())} bias={int(bias.numel())} "
            f"from {ckpt}. Regenerate with ensure_default_confornet_ckpt(channels={c})."
        )
    return z * weight.view(*([1] * (z.ndim - 1)), -1) + bias.view(
        *([1] * (z.ndim - 1)), -1
    )
