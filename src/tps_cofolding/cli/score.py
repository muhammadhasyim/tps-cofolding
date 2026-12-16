"""Implementation of ``tps-cofolding score``: post-hoc Boltz-2 confidence, affinity, trunk, and potential scoring."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Callable


def _resolve_ensemble_npz(source: Path) -> tuple[Path, Path]:
    """Return ``(ensemble_npz, default_output_dir)`` from a run folder or ``.npz`` file."""
    if source.is_dir():
        cand = source / "tps_terminal_ensemble.npz"
        if not cand.is_file():
            raise FileNotFoundError(
                f"Run folder {source} does not contain tps_terminal_ensemble.npz; pass an explicit .npz file",
            )
        return cand, source / "boltz_scores"
    if source.is_file():
        return source, source.parent / "boltz_scores"
    raise FileNotFoundError(f"Input {source} does not exist")


def _load_campaign_or_boltz_yaml(yaml_path: Path, *, method_override: str | None = None) -> dict[str, Any]:
    """Accept either a full campaign YAML (with ``system:``) or a direct Boltz-2 input YAML (with ``sequences:``)."""
    from tps_cofolding.campaign.load import load_yaml

    raw = load_yaml(yaml_path)
    if isinstance(raw, dict) and "sequences" in raw and "system" not in raw:
        sys_block: dict[str, Any] = {
            "boltz_yaml": str(yaml_path),
            "recycling_steps": 3,
            "diffusion_steps": 32,
        }
        if method_override is not None:
            sys_block["boltz_method"] = method_override
        return {"name": yaml_path.stem, "system": sys_block}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {yaml_path}")
    cfg = dict(raw)
    if method_override is not None:
        sys_mut = dict(cfg.get("system") or {})
        sys_mut["boltz_method"] = method_override
        cfg["system"] = sys_mut
    return cfg


def run_score_command(
    *,
    source: Path,
    yaml_input: Path,
    output: Path | None = None,
    batch_size: int = 8,
    max_frames: int | None = None,
    stride: int = 1,
    full_pae: bool = False,
    full_pde: bool = False,
    affinity: bool = False,
    binder_chain: str | None = None,
    affinity_mw_correction: bool = False,
    affinity_checkpoint: Path | None = None,
    distogram: bool = False,
    embeddings: bool = False,
    potentials: bool = False,
    write_mmcif_top: int = 0,
    method: str | None = None,
    device: str = "cpu",
    root: Path | None = None,
    echo: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Execute Boltz-2 post-hoc scoring on a run folder or coordinate ``.npz`` archive."""
    import numpy as np
    import torch

    from tps_cofolding.backends.boltz2.confidence import (
        build_confidence_network_kwargs,
        heavy_feats_for_bundle,
        project_live_coords_to_heavy,
        rescore_terminal_ensemble,
    )
    from tps_cofolding.backends.boltz2.properties import (
        compute_trunk_distogram_summary,
        evaluate_boltz2_potentials,
        save_trunk_embeddings_npz,
    )
    from tps_cofolding.backends.boltz2.session import build_boltz2_session
    from tps_cofolding.campaign import files as campaign_files

    yaml_resolved = campaign_files.existing_path(yaml_input, key="YAML", root=root)
    src_resolved = campaign_files.existing_path(source, key="SOURCE", root=root, campaign_file=yaml_resolved)
    ensemble_npz, default_out = _resolve_ensemble_npz(src_resolved)
    out_dir = campaign_files.output_path(output, root=root) if output is not None else default_out
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = _load_campaign_or_boltz_yaml(yaml_resolved, method_override=method)
    session = build_boltz2_session(
        yaml_resolved,
        out_dir=out_dir,
        device=device,
        cfg=cfg,
        multiplicity=1,
    )
    bundle = session.bundle
    heavy_feats = heavy_feats_for_bundle(bundle, bundle.network_kwargs)
    conf_net_kw = build_confidence_network_kwargs(
        bundle.model,
        heavy_feats,
        recycling_steps=session.recycling_steps,
        existing_network_kwargs=bundle.network_kwargs,
    )

    conf_npz = rescore_terminal_ensemble(
        ensemble_npz,
        out_dir / "confidence.npz",
        model=bundle.model,
        network_kwargs=conf_net_kw,
        bundle=bundle,
        batch_size=max(1, int(batch_size)),
        max_frames=max_frames,
        stride=max(1, int(stride)),
        include_pae=bool(full_pae),
        include_pde=bool(full_pde),
    )
    echo(f"wrote {conf_npz}")

    with np.load(conf_npz, allow_pickle=False) as z_conf:
        n_scored = int(z_conf["confidence_score"].shape[0])
        w_arr = (
            np.asarray(z_conf["weights"], dtype=np.float64)
            if "weights" in z_conf
            else (np.full(n_scored, 1.0 / n_scored, dtype=np.float64) if n_scored > 0 else np.zeros(0))
        )

        def _wmean(arr_name: str) -> float | None:
            if n_scored == 0 or arr_name not in z_conf:
                return None
            vals = np.asarray(z_conf[arr_name], dtype=np.float64)
            finite = np.isfinite(vals)
            if not finite.any():
                return None
            wf = w_arr[finite]
            ws = float(wf.sum())
            return float(np.sum(wf * vals[finite]) / ws) if ws > 0.0 else float(np.mean(vals[finite]))

        conf_summary = {
            "n_frames": n_scored,
            "weighted_confidence_score": _wmean("confidence_score"),
            "weighted_complex_plddt": _wmean("complex_plddt"),
            "weighted_mean_plddt": _wmean("mean_plddt"),
            "weighted_ptm": _wmean("ptm"),
            "weighted_iptm": _wmean("iptm"),
            "weighted_ligand_iptm": _wmean("ligand_iptm"),
            "weighted_complex_pde": _wmean("complex_pde"),
            "weighted_resolved_fraction": _wmean("resolved_fraction"),
        }
        conf_scores_vec = np.asarray(z_conf["confidence_score"], dtype=np.float64)
        plddt_mat = np.asarray(z_conf["plddt"], dtype=np.float32)

    files_written: dict[str, str] = {"confidence": conf_npz.name}
    summary: dict[str, Any] = {
        "source": str(ensemble_npz),
        "yaml": str(yaml_resolved),
        "confidence": conf_summary,
    }

    with np.load(ensemble_npz, allow_pickle=False) as z_ens:
        coords_raw = np.asarray(z_ens["coords"], dtype=np.float32)
    if max_frames is not None:
        coords_raw = coords_raw[: int(max_frames)]
    if int(stride) > 1:
        coords_raw = coords_raw[:: int(stride)]

    if int(write_mmcif_top) > 0 and n_scored > 0 and bundle.topo_npz is not None:
        from tps_cofolding.io.boltz_npz_export import load_topo
        from tps_cofolding.io.structure_text import boltz_coords_to_mmcif_string

        structure, n_struct = load_topo(bundle.topo_npz)
        heavy_coords = project_live_coords_to_heavy(
            torch.from_numpy(coords_raw), bundle=bundle, heavy_feats=heavy_feats,
        ).numpy()
        order = np.argsort(-np.nan_to_num(conf_scores_vec, nan=-1.0))[: int(write_mmcif_top)]
        struct_dir = out_dir / "structures"
        struct_dir.mkdir(parents=True, exist_ok=True)
        written_cifs: list[str] = []
        for rank_idx, frame_idx in enumerate(order, start=1):
            fi = int(frame_idx)
            plddt_scale100 = np.nan_to_num(plddt_mat[fi, :n_struct], nan=0.0) * 100.0
            cif_str = boltz_coords_to_mmcif_string(
                structure,
                heavy_coords[fi, :n_struct],
                plddts=plddt_scale100,
            )
            cif_path = struct_dir / f"top_{rank_idx:03d}_frame_{fi:05d}.cif"
            cif_path.write_text(cif_str, encoding="utf-8")
            written_cifs.append(str(cif_path.relative_to(out_dir)))
        files_written["top_structures_dir"] = "structures"
        summary["top_structures"] = written_cifs
        echo(f"wrote {len(written_cifs)} pLDDT-annotated mmCIF structure(s) under {struct_dir}")

    if embeddings or distogram:
        emb_path = save_trunk_embeddings_npz(
            out_dir / "embeddings.npz",
            network_kwargs=conf_net_kw,
            model=bundle.model,
            feats=heavy_feats,
            include_distogram=True,
        )
        files_written["embeddings"] = emb_path.name
        echo(f"wrote {emb_path}")
        if distogram and "pdistogram" in conf_net_kw:
            d_sum = compute_trunk_distogram_summary(conf_net_kw["pdistogram"], heavy_feats)
            dist_npz = out_dir / "distogram.npz"
            np.savez_compressed(
                dist_npz,
                bin_centers_angstrom=d_sum.bin_centers_angstrom,
                probabilities=d_sum.probabilities,
                expected_distance_angstrom=d_sum.expected_distance_angstrom,
                contact_probability=d_sum.contact_probability,
                entropy_nats=d_sum.entropy_nats,
                token_pad_mask=d_sum.token_pad_mask,
            )
            files_written["distogram"] = dist_npz.name
            echo(f"wrote {dist_npz}")

    if potentials and coords_raw.shape[0] > 0:
        pot_arrays = evaluate_boltz2_potentials(
            coords_raw,
            heavy_feats,
            bundle=bundle,
            batch_size=max(1, int(batch_size) * 4),
        )
        pot_npz = out_dir / "potentials.npz"
        np.savez_compressed(pot_npz, **pot_arrays)
        files_written["potentials"] = pot_npz.name
        summary["potentials"] = {
            k: float(np.nanmean(v)) if v.size else 0.0 for k, v in pot_arrays.items()
        }
        echo(f"wrote {pot_npz}")

    if affinity:
        from tps_cofolding.backends.boltz2.affinity import (
            CachedAffinityRunner,
            rescore_affinity_ensemble,
        )

        best_ref = None
        if coords_raw.shape[0] > 0:
            best_idx = int(np.argmax(np.nan_to_num(conf_scores_vec, nan=-1.0))) if n_scored > 0 else 0
            best_ref = coords_raw[best_idx]

        aff_ckpt_resolved = (
            campaign_files.existing_path(affinity_checkpoint, key="--affinity-checkpoint", root=root)
            if affinity_checkpoint is not None
            else None
        )
        aff_runner = CachedAffinityRunner.from_boltz_session(
            session,
            affinity_checkpoint=aff_ckpt_resolved,
            binder_chain=binder_chain,
            affinity_mw_correction=affinity_mw_correction,
            crop_reference_coords=best_ref,
            device=device,
        )
        aff_npz, aff_sum = rescore_affinity_ensemble(
            ensemble_npz,
            out_dir / "affinity.npz",
            runner=aff_runner,
            batch_size=max(1, int(batch_size) * 2),
            max_frames=max_frames,
            stride=max(1, int(stride)),
        )
        aff_json = out_dir / "affinity_summary.json"
        aff_json.write_text(json.dumps(asdict(aff_sum), indent=2) + "\n", encoding="utf-8")
        files_written["affinity"] = aff_npz.name
        files_written["affinity_summary"] = aff_json.name
        summary["affinity"] = asdict(aff_sum)
        echo(f"wrote {aff_npz}")
        echo(f"wrote {aff_json}")

    summary["files"] = files_written
    summary_path = out_dir / "score_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    echo(f"wrote {summary_path}")
    return summary
