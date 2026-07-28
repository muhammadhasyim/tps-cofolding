"""Confidence / PLI / pose-ranking analysis for terminal ensembles."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering

from tps_cofolding.backends.boltz.cv_pose import build_pose_cv_indexer
from tps_cofolding.evaluation.distribution_metrics import ensemble_rmsf
from tps_cofolding.io.boltz_npz_export import load_topo
from tps_cofolding.evaluation.tps.terminal_ensemble_export import (
    SAMPLES_PARQUET_FILENAME,
    TERMINAL_ENSEMBLE_FILENAME,
)

__all__ = [
    "ConfidencePliReport",
    "analyze_cell",
    "write_confidence_pli_report",
]


@dataclass(frozen=True)
class ConfidencePliReport:
    """Summary metrics and figure paths for one matrix cell."""

    cell_dir: Path
    target_tag: str
    model_tag: str
    q1: dict[str, Any]
    q2: dict[str, Any] | None
    q3: dict[str, Any] | None
    figure_paths: tuple[Path, ...]
    markdown_path: Path


def _pose_indexer(topo_npz: Path, reference_coords: np.ndarray):
    structure, _ = load_topo(topo_npz)
    return build_pose_cv_indexer(reference_coords, structure=structure)


def _resolve_cv_column(
    cv_names: Sequence[str] | None,
    sample_cvs: np.ndarray,
    name: str,
) -> np.ndarray | None:
    if cv_names is None:
        return None
    lowered = [str(n).strip().lower() for n in cv_names]
    target = name.strip().lower()
    if target not in lowered:
        return None
    idx = lowered.index(target)
    return sample_cvs[:, idx]


def _mean_mask(values: np.ndarray, mask: np.ndarray) -> float:
    sel = values[mask]
    if sel.size == 0:
        return float("nan")
    return float(np.nanmean(sel))


def _q1_confidence_vs_flexibility(
    coords: np.ndarray,
    residue_plddt: np.ndarray,
) -> dict[str, Any]:
    rmsf_res = ensemble_rmsf(coords)
    n = min(rmsf_res.shape[0], residue_plddt.shape[1])
    mean_plddt = np.nanmean(residue_plddt[:, :n], axis=0)
    rmsf = rmsf_res[:n]
    valid = np.isfinite(mean_plddt) & np.isfinite(rmsf)
    if valid.sum() < 3:
        return {
            "spearman_plddt_minus_rmsf": float("nan"),
            "n_residues": int(valid.sum()),
            "mean_rmsf": float(np.nanmean(rmsf[valid])) if valid.any() else float("nan"),
            "mean_plddt": float(np.nanmean(mean_plddt[valid])) if valid.any() else float("nan"),
        }
    rho, pval = spearmanr(mean_plddt[valid], -rmsf[valid])
    return {
        "spearman_plddt_minus_rmsf": float(rho),
        "spearman_p_value": float(pval),
        "n_residues": int(valid.sum()),
        "mean_rmsf": float(np.mean(rmsf[valid])),
        "mean_plddt": float(np.mean(mean_plddt[valid])),
    }


def _q2_pocket_dynamics(
    *,
    coords: np.ndarray,
    confidence_npz: Path,
    sample_cvs: np.ndarray,
    cv_names: Sequence[str] | None,
    topo_npz: Path,
    reference_coords: np.ndarray,
    samples_parquet: Path | None,
) -> dict[str, Any]:
    conf = np.load(confidence_npz)
    atom_plddt = np.asarray(conf["plddt"], dtype=np.float32)
    ligand_iptm = np.asarray(conf["ligand_iptm"], dtype=np.float32)
    clash = np.asarray(conf["clash_count"], dtype=np.float32)
    n = min(coords.shape[0], atom_plddt.shape[0])
    coords = coords[:n]
    atom_plddt = atom_plddt[:n]
    ligand_iptm = ligand_iptm[:n]
    clash = clash[:n]

    ligand_rmsd = _resolve_cv_column(cv_names, sample_cvs[:n], "ligand_rmsd")
    ligand_contacts = _resolve_cv_column(cv_names, sample_cvs[:n], "ligand_contacts")

    indexer = _pose_indexer(topo_npz, reference_coords)
    pocket_idx = indexer.pocket_heavy_idx
    lig_idx = indexer.ligand_idx
    pocket_plddt = np.asarray(
        [float(np.nanmean(frame[pocket_idx])) for frame in atom_plddt],
        dtype=np.float64,
    ) if pocket_idx.size else np.full(n, np.nan)
    ligand_plddt = np.asarray(
        [float(np.nanmean(frame[lig_idx])) for frame in atom_plddt],
        dtype=np.float64,
    ) if lig_idx.size else np.full(n, np.nan)

    if samples_parquet is not None and samples_parquet.is_file():
        try:
            import pandas as pd

            df = pd.read_parquet(samples_parquet)
            if "clash_count" in df.columns and len(df) >= n:
                clash = df["clash_count"].to_numpy(dtype=np.float64)[:n]
        except Exception:
            pass

    stats: dict[str, Any] = {
        "n_frames": int(n),
        "pocket_mean_plddt": float(np.nanmean(pocket_plddt)),
        "ligand_mean_plddt": float(np.nanmean(ligand_plddt)),
        "mean_ligand_iptm": float(np.nanmean(ligand_iptm)),
        "mean_clash_count": float(np.nanmean(clash)),
    }
    if ligand_rmsd is not None:
        stats["spearman_ligand_rmsd_clash"] = float(
            spearmanr(ligand_rmsd, clash, nan_policy="omit").statistic or math.nan,
        )
        stats["spearman_ligand_rmsd_pocket_plddt"] = float(
            spearmanr(ligand_rmsd, pocket_plddt, nan_policy="omit").statistic or math.nan,
        )
        stats["spearman_ligand_rmsd_ligand_iptm"] = float(
            spearmanr(ligand_rmsd, ligand_iptm, nan_policy="omit").statistic or math.nan,
        )
        bound = ligand_rmsd < 0.25
        if ligand_contacts is not None:
            bound = bound & (ligand_contacts > 5.0)
        stats["bound_fraction"] = float(np.mean(bound))
        stats["bound_mean_clash"] = _mean_mask(clash, bound)
        stats["unbound_mean_clash"] = _mean_mask(clash, ~bound)
    return stats


def _q3_pose_ranking(
    *,
    coords: np.ndarray,
    confidence_npz: Path,
    sample_cvs: np.ndarray,
    cv_names: Sequence[str] | None,
    topo_npz: Path,
    reference_coords: np.ndarray,
    max_clusters: int = 6,
) -> dict[str, Any]:
    conf = np.load(confidence_npz)
    ligand_iptm = np.asarray(conf["ligand_iptm"], dtype=np.float32)
    mean_plddt = np.asarray(conf["mean_plddt"], dtype=np.float32)
    n = min(coords.shape[0], ligand_iptm.shape[0])
    coords = coords[:n]
    ligand_iptm = ligand_iptm[:n]
    mean_plddt = mean_plddt[:n]

    indexer = _pose_indexer(topo_npz, reference_coords)
    lig_idx = indexer.ligand_idx
    if lig_idx.size == 0:
        return {"n_frames": int(n), "n_clusters": 0, "cluster_summary": []}

    lig_coords = coords[:, lig_idx, :]
    flat = lig_coords.reshape(n, -1)
    n_clusters = min(int(max_clusters), max(2, n // 20))
    clusterer = AgglomerativeClustering(n_clusters=n_clusters, linkage="average")
    labels = clusterer.fit_predict(flat)

    ligand_rmsd = _resolve_cv_column(cv_names, sample_cvs[:n], "ligand_rmsd")
    cluster_summary: list[dict[str, Any]] = []
    for cluster_id in sorted(set(labels.tolist())):
        mask = labels == cluster_id
        cluster_summary.append(
            {
                "cluster_id": int(cluster_id),
                "occupancy": float(mask.mean()),
                "mean_ligand_iptm": float(np.mean(ligand_iptm[mask])),
                "mean_plddt": float(np.mean(mean_plddt[mask])),
                "mean_ligand_rmsd": (
                    float(np.mean(ligand_rmsd[mask])) if ligand_rmsd is not None else float("nan")
                ),
                "n_frames": int(mask.sum()),
            },
        )
    cluster_summary.sort(key=lambda row: row["mean_ligand_iptm"], reverse=True)
    if ligand_rmsd is not None:
        bound_cluster = min(
            cluster_summary,
            key=lambda row: abs(row["mean_ligand_rmsd"]),
        )
        best_conf_cluster = cluster_summary[0]
        stats = {
            "n_frames": int(n),
            "n_clusters": int(n_clusters),
            "cluster_summary": cluster_summary,
            "bound_like_cluster": bound_cluster,
            "top_confidence_cluster": best_conf_cluster,
            "ranking_inverts_bound": bool(
                best_conf_cluster["cluster_id"] != bound_cluster["cluster_id"],
            ),
        }
        return stats
    return {
        "n_frames": int(n),
        "n_clusters": int(n_clusters),
        "cluster_summary": cluster_summary,
    }


def _plot_q1(out_dir: Path, residue_plddt: np.ndarray, coords: np.ndarray) -> Path:
    rmsf = ensemble_rmsf(coords)
    n = min(rmsf.shape[0], residue_plddt.shape[1])
    mean_plddt = np.nanmean(residue_plddt[:, :n], axis=0)
    fig, ax = plt.subplots(figsize=(6.0, 4.0), constrained_layout=True)
    ax.scatter(rmsf[:n], mean_plddt, s=12, alpha=0.7)
    ax.set_xlabel("RMSF (Å)")
    ax.set_ylabel("Mean terminal pLDDT")
    ax.set_title("Q1: flexibility vs confidence")
    path = out_dir / "q1_plddt_vs_rmsf.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_q2(
    out_dir: Path,
    ligand_rmsd: np.ndarray,
    pocket_plddt: np.ndarray,
    clash: np.ndarray,
) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(5.5, 4.0), constrained_layout=True)
    ax.scatter(ligand_rmsd, clash, s=10, alpha=0.5)
    ax.set_xlabel("ligand_rmsd")
    ax.set_ylabel("clash_count")
    ax.set_title("Q2: ligand motion vs clashes")
    path1 = out_dir / "q2_ligand_rmsd_vs_clash.png"
    fig.savefig(path1, dpi=160)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(5.5, 4.0), constrained_layout=True)
    ax2.scatter(ligand_rmsd, pocket_plddt, s=10, alpha=0.5)
    ax2.set_xlabel("ligand_rmsd")
    ax2.set_ylabel("pocket mean pLDDT")
    ax2.set_title("Q2: ligand motion vs pocket confidence")
    path2 = out_dir / "q2_ligand_rmsd_vs_pocket_plddt.png"
    fig2.savefig(path2, dpi=160)
    plt.close(fig2)
    return path1, path2


def analyze_cell(
    cell_dir: Path,
    *,
    confidence_npz: Path | None = None,
    topo_npz: Path | None = None,
    reference_coords: np.ndarray | None = None,
    target_tag: str = "target",
    model_tag: str = "model",
    report_dir: Path | None = None,
    is_pli: bool = False,
) -> ConfidencePliReport:
    """Analyze one completed matrix cell."""
    cell_dir = cell_dir.expanduser().resolve()
    ensemble_path = cell_dir / TERMINAL_ENSEMBLE_FILENAME
    if not ensemble_path.is_file():
        raise FileNotFoundError(ensemble_path)
    ens = np.load(ensemble_path)
    coords = np.asarray(ens["coords"], dtype=np.float64)
    sample_cvs = np.asarray(ens["sample_cvs"], dtype=np.float64) if "sample_cvs" in ens else None
    cv_names_raw = ens["cv_names"] if "cv_names" in ens else None
    cv_names = [str(x) for x in cv_names_raw.tolist()] if cv_names_raw is not None else None

    conf_path = confidence_npz
    if conf_path is None:
        matches = sorted(cell_dir.glob("confidence_*.npz"))
        conf_path = matches[0] if matches else None
    if conf_path is None or not conf_path.is_file():
        raise FileNotFoundError("confidence NPZ required for report (run posthoc_confidence.py)")

    conf = np.load(conf_path)
    residue_plddt = np.asarray(conf["residue_plddt"], dtype=np.float32)
    q1 = _q1_confidence_vs_flexibility(coords, residue_plddt)

    out = (report_dir or cell_dir / "confidence_pli_report").resolve()
    out.mkdir(parents=True, exist_ok=True)
    figures: list[Path] = [_plot_q1(out, residue_plddt, coords)]

    q2: dict[str, Any] | None = None
    q3: dict[str, Any] | None = None
    if is_pli and topo_npz is not None and reference_coords is not None and sample_cvs is not None:
        samples_parquet = cell_dir / SAMPLES_PARQUET_FILENAME
        q2 = _q2_pocket_dynamics(
            coords=coords,
            confidence_npz=conf_path,
            sample_cvs=sample_cvs,
            cv_names=cv_names,
            topo_npz=topo_npz,
            reference_coords=reference_coords,
            samples_parquet=samples_parquet if samples_parquet.is_file() else None,
        )
        q3 = _q3_pose_ranking(
            coords=coords,
            confidence_npz=conf_path,
            sample_cvs=sample_cvs,
            cv_names=cv_names,
            topo_npz=topo_npz,
            reference_coords=reference_coords,
        )
        ligand_rmsd = _resolve_cv_column(cv_names, sample_cvs, "ligand_rmsd")
        atom_plddt = np.asarray(conf["plddt"], dtype=np.float32)
        clash = np.asarray(conf["clash_count"], dtype=np.float32)
        indexer = _pose_indexer(topo_npz, reference_coords)
        pocket_plddt = np.asarray(
            [
                float(np.nanmean(frame[indexer.pocket_heavy_idx]))
                for frame in atom_plddt
            ],
            dtype=np.float64,
        )
        if ligand_rmsd is not None:
            figures.extend(_plot_q2(out, ligand_rmsd, pocket_plddt, clash))

    markdown_path = out / "summary.md"
    lines = [
        f"# Confidence / PLI report: {model_tag} / {target_tag}",
        "",
        "## Q1 — confidence vs flexibility",
        "",
        f"- Spearman(pLDDT, −RMSF): **{q1.get('spearman_plddt_minus_rmsf', float('nan')):.3f}**",
        f"- Residues used: {q1.get('n_residues', 0)}",
        "",
    ]
    if q2 is not None:
        lines.extend(
            [
                "## Q2 — pocket dynamics",
                "",
                f"- Mean pocket pLDDT: {q2.get('pocket_mean_plddt', float('nan')):.2f}",
                f"- Spearman(ligand_rmsd, clash_count): {q2.get('spearman_ligand_rmsd_clash', float('nan')):.3f}",
                f"- Spearman(ligand_rmsd, pocket pLDDT): {q2.get('spearman_ligand_rmsd_pocket_plddt', float('nan')):.3f}",
                f"- Bound fraction: {q2.get('bound_fraction', float('nan')):.3f}",
                "",
            ],
        )
    if q3 is not None:
        lines.extend(
            [
                "## Q3 — pose clusters vs ranking",
                "",
                f"- Clusters: {q3.get('n_clusters', 0)}",
                f"- Ranking inverts bound-like cluster: {q3.get('ranking_inverts_bound', False)}",
                "",
            ],
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "cell_dir": str(cell_dir),
        "target_tag": target_tag,
        "model_tag": model_tag,
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "figures": [str(p) for p in figures],
        "markdown": str(markdown_path),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return ConfidencePliReport(
        cell_dir=cell_dir,
        target_tag=target_tag,
        model_tag=model_tag,
        q1=q1,
        q2=q2,
        q3=q3,
        figure_paths=tuple(figures),
        markdown_path=markdown_path,
    )


def write_confidence_pli_report(
    cell_dir: Path,
    **kwargs: Any,
) -> ConfidencePliReport:
    """Public alias for :func:`analyze_cell`."""
    return analyze_cell(cell_dir, **kwargs)
