"""OF3p trunk loading adapter (openfold3 / confornet-dependent).

Production path:
1. Featurize ``query_json`` via ``confornet.preprocess.save_batches``
2. Load OF3 via ``confornet.core.of3.load_model``
3. Run trunk via ``confornet.core.trunk.run_trunk_with_confornet``
4. Bind ``model.diffusion_module`` as a denoise_net matching
   :meth:`OF3pSamplerCore.call_denoiser`
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import torch

from tps_cofolding.backends.of3p.denoiser_accel import (
    OF3pAccelConfig,
    OF3pDenoiserAccel,
)
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning
from tps_cofolding.io.atom_key_topology import atom_key_topology_from_atom_array

logger = logging.getLogger(__name__)

__all__ = [
    "atom_keys_from_of3p_atom_array",
    "diffusion_conditioning_kwargs",
    "expand_batch_sample_axis",
    "load_of3p_trunk_and_conditioning",
    "widened_diffusion_conditioning_kwargs",
]

#: Batch entries that carry no OF3 sample axis and must not be widened.
#: OpenFold3's own ``model.py`` special-cases the same feature when it creates
#: the axis with ``unsqueeze(1)``.
_NO_SAMPLE_AXIS_KEYS = frozenset({"ref_space_uid_to_perm"})

_TRUNK_CACHE: dict[
    tuple[str, str | None, str, str],
    tuple[Callable[..., torch.Tensor], OF3pConditioning, int],
] = {}


def _stable_cache_repr(value: Any) -> str:
    """Deterministic representation of nested loader configuration."""
    if isinstance(value, dict):
        items = sorted((str(key), _stable_cache_repr(val)) for key, val in value.items())
        return repr(items)
    if isinstance(value, (list, tuple)):
        return repr(tuple(_stable_cache_repr(val) for val in value))
    if isinstance(value, Path):
        return str(value.resolve())
    return repr(value)


def _trunk_cache_key(
    query_json: Path,
    checkpoint: Path | None,
    device: str,
    cfg: dict[str, Any] | None,
) -> tuple[str, str | None, str, str]:
    """Identity of an immutable loaded OF3p trunk and conditioning bundle."""
    return (
        str(query_json.resolve()),
        str(checkpoint.resolve()) if checkpoint is not None else None,
        str(device),
        _stable_cache_repr(cfg or {}),
    )


def expand_batch_sample_axis(
    batch: dict[str, Any],
    multiplicity: int,
) -> dict[str, Any]:
    """Widen the OF3 sample axis (dim 1) of every batch feature to ``m``.

    Reference layout only; the sampling path no longer uses it (see
    :func:`diffusion_conditioning_kwargs`). Kept so the parity probe can
    reproduce the pre-fix m-wide call.

    :func:`_prepare_diffusion_batch` gives each feature a size-1 sample axis,
    matching OpenFold3 inference. If the trunk conditioning is expanded to
    ``m`` walkers, the batch has to be too: ``relpos_complex`` reads
    ``residue_index``, ``asym_id`` and ``entity_id`` from it, and
    ``torch.cat([zij_trunk, relpos_zij], dim=-1)`` does not broadcast.

    Widening generically rather than by a key allowlist, because the atom
    attention encoder also consumes a long tail of ``ref_*`` features; an
    allowlist would silently miss one and fail deep inside the model.

    Parameters
    ----------
    batch :
        Diffusion batch with a size-1 sample axis at dim 1.
    multiplicity :
        Walkers per denoiser call.

    Returns
    -------
    dict
        A new mapping of ``expand``-ed views; the input is returned unchanged
        when ``multiplicity == 1``. ``expand`` does not copy, so widening to
        148 walkers costs no additional memory.

    Raises
    ------
    ValueError
        If ``multiplicity < 1``, or if a feature is already wider than the
        requested width (shrinking would silently drop walkers).
    """
    m = int(multiplicity)
    if m < 1:
        raise ValueError(f"multiplicity must be >= 1; got {multiplicity}")
    if m == 1:
        return batch

    out: dict[str, Any] = {}
    for key, value in batch.items():
        if key in _NO_SAMPLE_AXIS_KEYS or not isinstance(value, torch.Tensor):
            out[key] = value
            continue
        if value.dim() < 2:
            out[key] = value
            continue
        width = int(value.shape[1])
        if width == m:
            out[key] = value
        elif width == 1:
            out[key] = value.expand(value.shape[0], m, *value.shape[2:])
        else:
            raise ValueError(
                f"batch[{key!r}] has sample axis {width}, which cannot be "
                f"widened to {m}; shrinking would drop walkers",
            )
    return out


def diffusion_conditioning_kwargs(conditioning: OF3pConditioning) -> dict[str, Any]:
    """Diffusion-module keyword arguments, trunk tensors at sample width 1.

    Only ``xl_noisy`` (and ``t``) carry the ``m`` walkers; the batch features
    and the trunk conditioning stay at width 1 and broadcast, which is how
    OpenFold3's own sampler calls the module. Widening them instead makes
    ``DiffusionConditioning`` materialise ``m`` identical copies of the
    ``N_token^2`` pair representation and run its transitions ``m`` times per
    call -- the bulk of the OF3p denoiser's cost before this was changed.

    The batch and the conditioning must share a width (``torch.cat`` in
    ``DiffusionConditioning`` does not broadcast), so both are left at 1.
    """
    batch = conditioning.batch
    return {
        "batch": batch,
        "token_mask": batch["token_mask"],
        "atom_mask": batch["atom_mask"],
        "si_input": conditioning.s_inputs,
        "si_trunk": conditioning.s,
        "zij_trunk": conditioning.z,
    }


def widened_diffusion_conditioning_kwargs(
    conditioning: OF3pConditioning,
    multiplicity: int,
) -> dict[str, Any]:
    """The pre-fix layout: batch and trunk conditioning expanded to ``m``.

    Reference for the parity probe only. Every returned tensor is an
    ``expand``-ed view, but ``DiffusionConditioning`` materialises the pair
    representation ``m`` times from it.
    """
    m = int(multiplicity)
    if m < 1:
        raise ValueError(f"multiplicity must be >= 1; got {multiplicity}")
    batch = expand_batch_sample_axis(conditioning.batch, m)
    return {
        "batch": batch,
        "token_mask": batch["token_mask"],
        "atom_mask": batch["atom_mask"],
        "si_input": conditioning.s_inputs.expand(
            -1, m, *conditioning.s_inputs.shape[2:],
        ),
        "si_trunk": conditioning.s.expand(-1, m, *conditioning.s.shape[2:]),
        "zij_trunk": conditioning.z.expand(-1, m, *conditioning.z.shape[2:]),
    }


def atom_keys_from_of3p_atom_array(
    atom_array: Any,
    *,
    atom_mask: torch.Tensor | None = None,
) -> list[tuple[str, int, str]]:
    """Extract ``(chain_id, res_id, atom_name)`` in OF3 diffusion order."""
    n = int(len(atom_array))
    keep = [True] * n
    if atom_mask is not None:
        m = atom_mask.detach().cpu().reshape(-1)
        keep = [bool(m[i].item()) if i < m.numel() else False for i in range(n)]
    keys: list[tuple[str, int, str]] = []
    for i in range(n):
        if not keep[i]:
            continue
        keys.append(
            (
                str(atom_array.chain_id[i]),
                int(atom_array.res_id[i]),
                str(atom_array.atom_name[i]).strip().upper(),
            )
        )
    return keys


def _prepare_diffusion_batch(query: Any, device: torch.device) -> dict[str, Any]:
    """Match OpenFold3 / ConforNets inference layout (sample dim = 1)."""
    from openfold3.core.utils.tensor_utils import tensor_tree_map

    batch = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in query.batch.items()
    }
    ref_space_uid_to_perm = batch.pop("ref_space_uid_to_perm", None)
    batch = tensor_tree_map(lambda t: t.unsqueeze(1) if t.dim() > 0 else t, batch)
    if ref_space_uid_to_perm is not None:
        batch["ref_space_uid_to_perm"] = ref_space_uid_to_perm
    batch["atom_array"] = [query.atom_array]
    return batch


def _load_confornet(confornet_ckpt: Path, *, c_z: int, device: torch.device) -> Any:
    """Load a trained ConforNet affine (``x @ W^T + b`` on pair channel ``c_z``).

    Checkpoint holds ``{"W": (c_z, c_z), "b": (c_z,)}`` — the real ConforNets
    format, distinct from the diagonal ``{"weight", "bias"}`` placeholder used
    by the Boltz-2 ``confornet_phi`` chassis.
    """
    from confornet.core.confornet import ConforNet

    state = torch.load(confornet_ckpt, map_location=device)
    w = state["W"]
    if int(w.shape[-1]) != int(c_z):
        raise ValueError(
            f"ConforNet checkpoint {confornet_ckpt} has dim={w.shape[-1]}, "
            f"expected c_z={c_z} for this OF3p trunk"
        )
    net = ConforNet(int(c_z)).to(device)
    net.load_state_dict(state)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def load_of3p_trunk_and_conditioning(
    *,
    query_json: Path,
    checkpoint: Path | None,
    device: str,
    cfg: dict[str, Any] | None = None,
) -> tuple[Callable[..., torch.Tensor], OF3pConditioning, int]:
    """Return ``(denoise_fn, conditioning, n_atoms)`` for OF3p sampling."""
    cache_key = _trunk_cache_key(query_json, checkpoint, device, cfg)
    reuse_trunk = os.environ.get("TPS_OF3P_REUSE_TRUNK", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    if reuse_trunk and cache_key in _TRUNK_CACHE:
        logger.info("Reusing cached OF3p trunk for %s", query_json)
        return _TRUNK_CACHE[cache_key]
    try:
        import openfold3  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "openfold3 is required for OF3p trunk loading "
            "(pixi run -e of3p bootstrap-of3p)"
        ) from exc

    try:
        from confornet.core.of3 import load_model
        from confornet.core.trunk import ConforNetMode, run_trunk_with_confornet
        from confornet.data import PredictionQuery
        from confornet.preprocess import save_batches
    except ImportError as exc:
        raise ImportError(
            "confornet is required for OF3p trunk loading "
            "(pixi run -e of3p bootstrap-of3p)"
        ) from exc

    if checkpoint is None:
        raise ValueError("checkpoint is required for OF3p trunk loading")
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"OF3p checkpoint not found: {checkpoint}")

    cfg = dict(cfg or {})
    query_json = Path(query_json)
    if not query_json.is_file():
        raise FileNotFoundError(f"OF3p query JSON not found: {query_json}")

    dev = torch.device(device)
    if dev.type == "cuda":
        # Triton kernel launches (e.g. the SwiGLU activation used by the
        # diffusion conditioning module) resolve pointers against
        # torch.cuda.current_device(), not the tensor's own device index.
        # Without this, running on any non-default GPU (e.g. cuda:1) raises
        # "Pointer argument cannot be accessed from Triton (cpu tensor?)"
        # even though every tensor was moved to `dev` correctly.
        torch.cuda.set_device(dev)
    batch_cache = Path(cfg.get("batch_cache_dir", "")) if cfg.get("batch_cache_dir") else None
    if batch_cache is None:
        tmp_ctx: Any = tempfile.TemporaryDirectory(prefix="of3p_batch_")
        batch_dir = Path(tmp_ctx.__enter__())
    else:
        tmp_ctx = None
        batch_dir = Path(batch_cache)
        batch_dir.mkdir(parents=True, exist_ok=True)

    try:
        save_batches(query_json, batch_dir)
        batch_paths = sorted(batch_dir.glob("*.pt"))
        if not batch_paths:
            raise RuntimeError(f"No OF3 batches produced from {query_json}")
        query = PredictionQuery.from_batch_file(batch_paths[0], dev)

        model = load_model(str(checkpoint), None, dev)
        model.eval()
        diffusion_module = model.diffusion_module
        noise_cfg = model.config.architecture.noise_schedule
        sample_cfg = model.config.architecture.sample_diffusion
        num_recycles = int(
            cfg.get("num_recycles", model.config.architecture.shared.num_recycles)
        )

        trunk_batch = {
            k: v.to(dev) if isinstance(v, torch.Tensor) else v
            for k, v in query.batch.items()
        }
        confornet_ckpt = cfg.get("confornet_ckpt")
        confornet = None
        if confornet_ckpt is not None:
            c_z = int(model.config.architecture.pairformer.c_z)
            confornet = _load_confornet(Path(confornet_ckpt), c_z=c_z, device=dev)
            logger.info("Loaded real ConforNet affine from %s (c_z=%d)", confornet_ckpt, c_z)
        with torch.no_grad():
            si_input, si_trunk, zij_trunk = run_trunk_with_confornet(
                model,
                trunk_batch,
                confornet=confornet,
                mode=ConforNetMode.PAIR_PRE,
                num_recycles=num_recycles,
            )
            si_input = si_input.unsqueeze(1)
            si_trunk = si_trunk.unsqueeze(1)
            zij_trunk = zij_trunk.unsqueeze(1)

        diff_batch = _prepare_diffusion_batch(query, dev)
        n_atoms = int(query.batch["atom_mask"].shape[-1])
        # One layout serves the CVs and the structure dumps, so a dumped mmCIF
        # is labelled with the atoms the CVs scored.
        dump_topology = atom_key_topology_from_atom_array(
            query.atom_array, atom_mask=query.batch.get("atom_mask"),
        )
        atom_keys = list(dump_topology.atom_keys)

        cond = OF3pConditioning(
            batch=diff_batch,
            s_inputs=si_input,
            s=si_trunk,
            z=zij_trunk,
            n_atoms=n_atoms,
            gamma0=float(sample_cfg.gamma_0),
            gamma_min=float(sample_cfg.gamma_min),
            noise_scale_lambda=float(sample_cfg.noise_scale),
            step_scale_eta=float(sample_cfg.step_scale),
            sigma_data=float(noise_cfg.sigma_data),
            s_max=float(noise_cfg.s_max),
            s_min=float(noise_cfg.s_min),
            rho=float(noise_cfg.p),
        )
        # Attach layout metadata for factory remapping.
        cond.backend_atom_keys = atom_keys  # type: ignore[attr-defined]
        cond.backend_all_atom_topology = dump_topology  # type: ignore[attr-defined]

        accel_cfg = cfg.get("accel_config")
        if accel_cfg is None:
            accel_cfg = OF3pAccelConfig()
        elif not isinstance(accel_cfg, OF3pAccelConfig):
            raise TypeError(
                f"cfg['accel_config'] must be an OF3pAccelConfig; got "
                f"{type(accel_cfg).__name__}",
            )
        cached_module = None
        if accel_cfg.cache_conditioning:
            from tps_cofolding.backends.of3p.diffusion_cache import CachedOF3pDiffusion

            cached_module = CachedOF3pDiffusion(diffusion_module, cond)
        accel = OF3pDenoiserAccel(diffusion_module, accel_cfg, cached_module=cached_module)
        stale_cache_warned = False

        def denoise_net(
            *,
            x_noisy: torch.Tensor,
            t_hat_noise_level: torch.Tensor,
            conditioning: OF3pConditioning,
        ) -> torch.Tensor:
            nonlocal stale_cache_warned
            original_dtype = x_noisy.dtype
            x_work = accel.coords_for_module(x_noisy)
            xl_padded, t_padded, real_batch = accel.pad_batch(
                x_work, t_hat_noise_level,
            )
            uniform = (
                not isinstance(t_hat_noise_level, torch.Tensor)
                or int(t_hat_noise_level.numel()) == 1
            )
            xl = xl_padded.unsqueeze(0)
            t = accel.sigma_for_module(t_padded, uniform=uniform)

            use_cache = accel.uses_cached_conditioning
            if use_cache and not accel.cached_module.matches(conditioning):
                # A cloned or perturbed conditioning: the cache describes a
                # different trunk, so run the uncached module for this call.
                use_cache = False
                if not stale_cache_warned:
                    logger.warning(
                        "OF3p denoiser called with a conditioning the diffusion "
                        "cache was not built from; using the uncached module",
                    )
                    stale_cache_warned = True

            accel.mark_step()
            with (
                torch.no_grad(),
                accel.autocast(xl_padded.device.type),
                accel.matmul_precision(),
            ):
                if use_cache:
                    out = accel.active_module()(
                        xl_noisy=xl, t=t, **accel.forward_flags(),
                    )
                else:
                    module = (
                        accel.raw_module
                        if accel.uses_cached_conditioning
                        else accel.active_module()
                    )
                    out = module(
                        xl_noisy=xl,
                        t=t,
                        use_conditioning=True,
                        _mask_trans=True,
                        **diffusion_conditioning_kwargs(conditioning),
                        **accel.forward_flags(),
                    )
            if out.ndim == 4:
                out = out.squeeze(0)
            return accel.unpad(out, real_batch).to(dtype=original_dtype)

        # Diagnostics hook: lets compile_status() and the bf16/compile parity
        # probes reach the wrapper on a live session without reloading the trunk.
        denoise_net.accel = accel  # type: ignore[attr-defined]

        logger.info(
            "Loaded OF3p trunk from %s (n_atoms=%d, recycles=%d, compile=%s, "
            "dtype=%s, cached_conditioning=%s, matmul_precision=%s)",
            checkpoint,
            n_atoms,
            num_recycles,
            accel_cfg.compile_model,
            accel_cfg.inference_dtype,
            accel.uses_cached_conditioning,
            accel_cfg.matmul_precision,
        )
        loaded = (denoise_net, cond, n_atoms)
        if reuse_trunk:
            _TRUNK_CACHE[cache_key] = loaded
        return loaded
    finally:
        if tmp_ctx is not None:
            tmp_ctx.__exit__(None, None, None)
