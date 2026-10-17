"""Build chemistry-aware CVs from a sampler session, for the CV registry.

``cv_registry.build_cv`` resolves plain names through ``make_cv_function``,
which only sees indices and reference coordinates. The CVs in this package
also need the per-slot chemistry of the live tensor, so the study builder
calls :func:`prebuilt_cv_fns_for_session` once and passes the result as
``prebuilt_cv_fns``; ``build_cv`` returns those callables unchanged.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from tps_cofolding.physics.cv.amaro_energy import AMARO_CV_NAMES
from tps_cofolding.physics.cv.rdkit_exact.exact_cpu import EXACT_SUCOS_NAMES as PAPER_SUCOS_CV_NAMES
from tps_cofolding.physics.cv.sucos_pocket import SUCOS_CV_NAMES
from tps_cofolding.physics.cv.trna_pose import TRNA_CV_NAMES
from tps_cofolding.physics.cv.xtal_pose import XTAL_CV_NAMES, XTAL_SITE2_CV_NAMES, coded_xtal_code

logger = logging.getLogger(__name__)

__all__ = ["PAPER_SUCOS_CV_NAMES", "SESSION_CV_NAMES", "prebuilt_cv_fns_for_session", "session_cv_names"]

SESSION_CV_NAMES: tuple[str, ...] = (
    AMARO_CV_NAMES + SUCOS_CV_NAMES + PAPER_SUCOS_CV_NAMES + XTAL_CV_NAMES + XTAL_SITE2_CV_NAMES + TRNA_CV_NAMES
)


def session_cv_names(names: Sequence[str]) -> list[str]:
    """The subset of ``names`` this module builds (the fixed names, plus ``ligand_rmsd_<code>_xtal``)."""
    return [str(n) for n in names if str(n) in SESSION_CV_NAMES or coded_xtal_code(str(n)) is not None]


def _device_for(session: Any, campaign_cfg: dict[str, Any] | None) -> torch.device:
    for owner in (session, getattr(session, "bundle", None)):
        dev = getattr(owner, "device", None) if owner is not None else None
        if dev is not None:
            return torch.device(dev)
    system = (campaign_cfg or {}).get("system") or {}
    return torch.device(str(system.get("device", "cuda" if torch.cuda.is_available() else "cpu")))


def prebuilt_cv_fns_for_session(
    names: Sequence[str],
    session: Any,
    *,
    campaign_cfg: dict[str, Any] | None = None,
    n_live: int | None = None,
    reference_coords: np.ndarray | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """Callables for every session CV in ``names`` (empty when there are none).

    Parameters
    ----------
    names
        Full CV name list of the study (bias, dump and aux).
    session
        The kernel session (Boltz or OF3p); its topology labels the live slots.
    campaign_cfg
        Campaign mapping; ``study.amaro`` holds optional evaluator settings
        (``checkpoint``, ``hutchinson_probes``, ``max_atoms_per_call``, ``seed``).
    n_live
        Live row count including window padding.
    reference_coords
        Native live coordinates (Å, ``(n_live, 3)``) used for energy offsets and
        disulfide detection.
    device
        Defaults to the session device, then ``system.device``.
    """
    wanted = session_cv_names(names)
    if not wanted:
        return {}
    if session is None:
        raise ValueError(f"CVs {wanted} need a sampler session to label atoms")
    from tps_cofolding.physics.cv.live_atoms import (  # noqa: PLC0415
        live_atom_table_from_session,
    )

    table = live_atom_table_from_session(session, n_live=n_live)
    dev = torch.device(device) if device is not None else _device_for(session, campaign_cfg)
    ref = None
    if reference_coords is not None:
        ref = np.asarray(reference_coords, dtype=np.float64)
        if ref.ndim == 3:
            ref = ref[0]
        if int(ref.shape[0]) < table.n_live:
            pad = np.zeros((table.n_live - int(ref.shape[0]), 3), dtype=np.float64)
            ref = np.concatenate([ref, pad])
        ref = ref[: table.n_live]

    out: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}
    amaro_names = [n for n in wanted if n in AMARO_CV_NAMES]
    if amaro_names:
        from tps_cofolding.physics.cv.amaro_energy import (  # noqa: PLC0415
            make_amaro_cv_functions,
        )

        study = (campaign_cfg or {}).get("study") or {}
        cfg = dict(study.get("amaro") or {})
        if ref is None:
            logger.warning(
                "AMARO CVs %s: no native coordinates, so energies are the raw "
                "model output (arbitrary offset) and disulfides are not detected",
                amaro_names,
            )
        bias_cvs = {str(c) for c in (((campaign_cfg or {}).get("bias") or {}).get("cvs") or ())}
        # Dump-only by default: compute once per round at collection. A bias
        # CV must be evaluated wherever the sampler asks, so never skip those.
        collect_only = bool(cfg.get("collect_only", True)) and not (bias_cvs & set(amaro_names))
        out.update(
            make_amaro_cv_functions(
                table,
                amaro_names,
                device=dev,
                reference_coords=ref,
                collect_only=collect_only,
                checkpoint=cfg.get("checkpoint"),
                hutchinson_probes=int(cfg.get("hutchinson_probes", 4)),
                max_atoms_per_call=int(cfg.get("max_atoms_per_call", 1 << 12)),
                seed=int(cfg.get("seed", 0)),
                compile_model=bool(cfg.get("compile", False)),
            ),
        )
        logger.info(
            "AMARO CVs %s on %s: %d scored heavy atoms (collect_only=%s, compile=%s)",
            amaro_names, dev, int(table.is_protein.sum()), collect_only, bool(cfg.get("compile", False)),
        )
    sucos_names = [n for n in wanted if n in SUCOS_CV_NAMES]
    if sucos_names:
        out.update(_sucos_fns(sucos_names, table, campaign_cfg, dev))
    paper_names = [n for n in wanted if n in PAPER_SUCOS_CV_NAMES]
    if paper_names:
        out.update(_paper_sucos_fns(paper_names, table, campaign_cfg, dev))
    xtal_names = [n for n in wanted if n in XTAL_CV_NAMES + XTAL_SITE2_CV_NAMES or coded_xtal_code(n) is not None]
    if xtal_names:
        out.update(_xtal_fns(xtal_names, table, campaign_cfg, dev))
    trna_names = [n for n in wanted if n in TRNA_CV_NAMES]
    if trna_names:
        out.update(_trna_fns(trna_names, table, campaign_cfg, dev))
    return out


def _resolve_repo_path(raw: str) -> Any:
    from pathlib import Path  # noqa: PLC0415

    path = Path(str(raw))
    if not path.is_absolute():
        from tps_cofolding.paths import repo_root  # noqa: PLC0415

        path = repo_root() / path
    return path


def _xtal_fns(
    names: list[str],
    table: Any,
    campaign_cfg: dict[str, Any] | None,
    device: torch.device,
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """Crystal-pose CVs from ``study.xtal.reference`` (see build_xtal_reference.py).

    ``*_site2_xtal`` names are the same scores against ``study.xtal.reference_site2``,
    for a ligand the crystal shows at two sites; ``ligand_rmsd_<code>_xtal`` is the ligand RMSD of one
    ligand of several, against ``study.xtal.references[<code>]``.
    """
    coded = [n for n in names if coded_xtal_code(n) is not None]
    if coded:
        rest = [n for n in names if n not in coded]
        out = _xtal_fns(rest, table, campaign_cfg, device) if rest else {}
        for n in coded:
            fns = _xtal_fns_for(["ligand_rmsd_xtal"], table, campaign_cfg, device, key=f"references.{coded_xtal_code(n)}")
            out[n] = fns["ligand_rmsd_xtal"]
        return out
    site2 = [n for n in names if n in XTAL_SITE2_CV_NAMES]
    if site2:
        out = _xtal_fns([n for n in names if n not in site2], table, campaign_cfg, device) if len(site2) < len(names) else {}
        fns = _xtal_fns_for([n.replace("_site2_xtal", "_xtal") for n in site2], table, campaign_cfg, device, key="reference_site2")
        out.update({n: fns[n.replace("_site2_xtal", "_xtal")] for n in site2})
        return out
    return _xtal_fns_for(names, table, campaign_cfg, device, key="reference")


def _xtal_fns_for(
    names: list[str],
    table: Any,
    campaign_cfg: dict[str, Any] | None,
    device: torch.device,
    *,
    key: str,
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    from tps_cofolding.physics.cv.xtal_pose import (  # noqa: PLC0415
        XtalPoseEvaluator,
        load_xtal_reference,
        make_xtal_cv_functions,
    )

    study = (campaign_cfg or {}).get("study") or {}
    cfg = dict(study.get("xtal") or {})
    raw = cfg
    for part in key.split("."):  # "references.gnp" -> study.xtal.references.gnp
        raw = raw.get(part) if isinstance(raw, dict) else None
    if not raw:
        raise ValueError(
            f"CVs {names} need study.xtal.{key}: a crystal reference from "
            "scripts/build_xtal_reference.py",
        )
    path = _resolve_repo_path(raw)
    ref = load_xtal_reference(path)
    if ref.n_live > table.n_live:
        raise ValueError(
            f"{path} indexes {ref.n_live} live slots but the session has {table.n_live}",
        )
    evaluator = XtalPoseEvaluator(
        ref,
        device=device,
        rmsd_softmin_angstrom=float(cfg.get("rmsd_softmin_angstrom", 0.1)),
    )
    logger.info(
        "Crystal-pose CVs %s on %s: %s (%d ligand atoms, %d symmetries, %d site atoms)",
        names, device, path, int(ref.lig_idx.size), int(ref.perms.shape[0]), int(ref.site_idx.size),
    )
    return make_xtal_cv_functions(evaluator, names)


def _trna_fns(
    names: list[str],
    table: Any,
    campaign_cfg: dict[str, Any] | None,
    device: torch.device,
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """tRNA-pose CVs from ``study.xtal.trna_reference`` (see ``scripts/prep_eftu_switch.py refs``)."""
    from tps_cofolding.physics.cv.trna_pose import (  # noqa: PLC0415
        TrnaPoseEvaluator,
        load_trna_reference,
        make_trna_cv_functions,
    )

    study = (campaign_cfg or {}).get("study") or {}
    raw = (study.get("xtal") or {}).get("trna_reference")
    if not raw:
        raise ValueError(f"CVs {names} need study.xtal.trna_reference (scripts/prep_eftu_switch.py refs)")
    path = _resolve_repo_path(raw)
    ref = load_trna_reference(path)
    if ref.n_live > table.n_live:
        raise ValueError(f"{path} indexes {ref.n_live} live slots but the session has {table.n_live}")
    logger.info("tRNA-pose CVs %s on %s: %s (%d align, %d P, %d acceptor atoms)", names, device, path,
                int(ref.align_idx.size), int(ref.trna_idx.size), int(ref.acc_idx.size))
    return make_trna_cv_functions(TrnaPoseEvaluator(ref, device=device), names)


def _sucos_bundle_path(names: list[str], campaign_cfg: dict[str, Any] | None) -> tuple[Any, dict[str, Any]]:
    """``(path, study.sucos config)`` of the reference bundle the SuCOS CVs ``names`` read."""
    from pathlib import Path  # noqa: PLC0415

    study = (campaign_cfg or {}).get("study") or {}
    cfg = dict(study.get("sucos") or {})
    bundle_path = cfg.get("bundle")
    if not bundle_path:
        raise ValueError(
            f"CVs {names} need study.sucos.bundle: a reference bundle from "
            "scripts/build_sucos_reference_bundle.py",
        )
    path = Path(str(bundle_path))
    if not path.is_absolute():
        from tps_cofolding.paths import repo_root  # noqa: PLC0415

        path = repo_root() / path
    return path, cfg


def _paper_sucos_fns(
    names: list[str],
    table: Any,
    campaign_cfg: dict[str, Any] | None,
    device: torch.device,
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """The paper's exact Runs N' Poses score (``study.sucos.backend``: ``torch`` ports or ``rdkit`` on the CPU)."""
    from tps_cofolding.physics.cv.rdkit_exact.session import (  # noqa: PLC0415
        PaperSucosEvaluator,
        make_paper_sucos_cv_functions,
    )
    from tps_cofolding.physics.cv.sucos_reference import load_bundle  # noqa: PLC0415

    path, cfg = _sucos_bundle_path(names, campaign_cfg)
    bundle = load_bundle(path)
    evaluator = PaperSucosEvaluator(
        bundle,
        table,
        backend=str(cfg.get("backend", "torch")),
        max_preiters=int(cfg.get("max_preiters", 100)),
        max_postiters=int(cfg.get("max_postiters", 100)),
        workers=cfg.get("workers"),
    )
    logger.info(
        "Runs N' Poses exact CVs %s (backend %s) on %s: bundle %s (model %s, cutoff %s), %d references",
        names, evaluator.backend, device, path, bundle.get("model"), bundle.get("cutoff"), len(evaluator.ids),
    )
    return make_paper_sucos_cv_functions(evaluator, names)


def _sucos_fns(
    names: list[str],
    table: Any,
    campaign_cfg: dict[str, Any] | None,
    device: torch.device,
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """SuCOS-pocket callables from ``study.sucos.bundle`` (see build_sucos_reference_bundle.py)."""
    from pathlib import Path  # noqa: PLC0415

    from tps_cofolding.physics.cv.sucos_pocket import (  # noqa: PLC0415
        SucosPocketEvaluator,
        make_sucos_cv_functions,
    )
    from tps_cofolding.physics.cv.sucos_reference import (  # noqa: PLC0415
        SHAPE_RADIUS_SCALE,
        load_bundle,
        sucos_tensors_for_live_table,
    )

    study = (campaign_cfg or {}).get("study") or {}
    cfg = dict(study.get("sucos") or {})
    bundle_path = cfg.get("bundle")
    if not bundle_path:
        raise ValueError(
            f"CVs {names} need study.sucos.bundle: a reference bundle from "
            "scripts/build_sucos_reference_bundle.py",
        )
    path = Path(str(bundle_path))
    if not path.is_absolute():
        from tps_cofolding.paths import repo_root  # noqa: PLC0415

        path = repo_root() / path
    bundle = load_bundle(path)
    query, refs = sucos_tensors_for_live_table(
        bundle, table, radius_scale=float(cfg.get("radius_scale", SHAPE_RADIUS_SCALE)),
    )
    evaluator = SucosPocketEvaluator(
        query,
        refs,
        device=device,
        temperature=float(cfg.get("temperature", 0.01)),
        pocket_beta=float(cfg.get("pocket_beta", 10.0)),
        pocket_width=float(cfg.get("pocket_width", 0.25)),
        shape_align_steps=int(cfg.get("shape_align_steps", 40)),
        shape_align_lr=float(cfg.get("shape_align_lr", 0.05)),
    )
    logger.info(
        "SuCOS-pocket CVs %s on %s: bundle %s (model %s, cutoff %s), %d references",
        names, device, path, bundle.get("model"), bundle.get("cutoff"), evaluator.n_ref,
    )
    return make_sucos_cv_functions(evaluator, names)
