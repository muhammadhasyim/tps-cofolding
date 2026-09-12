#!/usr/bin/env python3
"""Plot r0 FES-box occupancy vs MC round for MEK1 OneOPES algorithm variants.

Occupancy is parsed from ``study.log`` lines emitted by ``fes_box_occupancy``.
Series with different ``n_bins`` (and thus different ``grid_max`` in the study YAML)
are not comparable and are plotted on separate panels.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt

from tps_cofolding.paths import repo_root

_OCC_RE = re.compile(
    r"Occupancy round=(\d+) r0=([\d.]+) all_rung=([\d.]+) n_bins=(\d+)"
)

# Hand-picked MEK1 runs (relative to repo ``logs/``). Auto-discovery adds the rest.
_CURATED: list[tuple[str, str]] = [
    ("MetaD reshuffle γ=25 (BARRIER 500)", "mek1_metad_reshuffle_g25_g400_r0x10/g25/study.log"),
    ("MetaD reshuffle γ=400 (BARRIER 500)", "mek1_metad_reshuffle_g25_g400_r0x10/g400/study.log"),
    ("Terminal-BE cv_be γ=25", "mek1_cv_be_metad_g25_g400_r0x10/g25/study.log"),
    ("Terminal-BE cv_be γ=400", "mek1_cv_be_metad_g25_g400_r0x10/g400/study.log"),
    ("OPES composite PT metad", "mek1_opes_composite_pt_v1/metad/study.log"),
    ("OPES composite PT explore", "mek1_opes_composite_pt_v1/explore/study.log"),
    ("Composite + steer metad", "mek1_opes_composite_pt_steer_v1/metad/study.log"),
    ("Composite + PG metad", "mek1_opes_composite_pt_pg_v1/metad/study.log"),
    ("Composite + MultiCV metad", "mek1_opes_composite_pt_pg_multicv_v1/metad/study.log"),
    ("Composite + MultiCV explore", "mek1_opes_composite_pt_pg_multicv_v1/explore/study.log"),
    ("PG split metad", "mek1_opes_composite_pt_pg_split_v1/metad/study.log"),
    ("FES survey 100 kBT metad", "mek1_fes_survey_100kbt/metad/study.log"),
    (
        "FES survey journal v3 metad",
        "mek1_fes_survey_100kbt_fixedsigma_pathweight_journal_v3/metad/study.log",
    ),
    ("Blog recovery metad (reshuffle 0.5)", "mek1_blog_recovery/metad/study.log"),
    (
        "Blog recovery pose CVs metad",
        "mek1_blog_recovery_pose_cvs/metad/study.log",
    ),
    (
        "Shoot-EDM per_group (tube scan)",
        "tube_mw_mek1_alpha_scan/a05_pace1_geom_pergroup_shoot_edm/study.log",
    ),
]

_GRID_HINT = {
    80: "ligand_rmsd ∈ [0, 2] nm (typical), 80 bins",
    20: "ligand_rmsd ∈ [0, 0.5] nm (legacy zoom), 20 bins",
}


@dataclass(frozen=True)
class OccupancySeries:
    label: str
    log_path: str
    rounds: list[int]
    r0: list[float]
    all_rung: list[float]
    n_bins: int

    @property
    def max_round(self) -> int:
        return self.rounds[-1] if self.rounds else 0


def parse_occupancy_log(path: Path, *, label: str | None = None) -> OccupancySeries | None:
    if not path.is_file():
        return None
    rounds: list[int] = []
    r0: list[float] = []
    all_rung: list[float] = []
    n_bins: int | None = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _OCC_RE.search(line)
        if not m:
            continue
        rnd, r0_v, all_v, nb = m.groups()
        rounds.append(int(rnd))
        r0.append(float(r0_v))
        all_rung.append(float(all_v))
        n_bins = int(nb)
    if not rounds or n_bins is None:
        return None
    auto_label = (
        path.relative_to(path.parents[2]).as_posix() if len(path.parents) >= 3 else path.name
    )
    return OccupancySeries(
        label=label or auto_label,
        log_path=str(path),
        rounds=rounds,
        r0=r0,
        all_rung=all_rung,
        n_bins=n_bins,
    )


def _log_has_occupancy(path: Path) -> bool:
    text = path.read_text(encoding="utf-8", errors="replace")
    if _OCC_RE.search(text[:200_000]):
        return True
    return _OCC_RE.search(text) is not None


def discover_mek1_logs(log_root: Path) -> list[Path]:
    out: list[Path] = []
    for path in sorted(log_root.rglob("study.log")):
        rel = path.relative_to(log_root).as_posix()
        is_mek1 = "mek1" in rel.lower() or any(
            tok in rel
            for tok in (
                "oneopes/mek1",
                "tube_mw_mek1",
                "ab_mek1",
                "init_fix_validate/mek1",
            )
        )
        if not is_mek1:
            continue
        if _log_has_occupancy(path):
            out.append(path)
    return out


def load_series(
    log_root: Path,
    *,
    curated_only: bool,
    discover_all: bool,
) -> dict[int, list[OccupancySeries]]:
    by_bins: dict[int, list[OccupancySeries]] = {}
    seen_paths: set[str] = set()

    def add(label: str, rel_log: str) -> None:
        path = log_root / rel_log
        key = str(path.resolve())
        if key in seen_paths:
            return
        series = parse_occupancy_log(path)
        if series is None:
            return
        seen_paths.add(key)
        tagged = OccupancySeries(
            label=label,
            log_path=series.log_path,
            rounds=series.rounds,
            r0=series.r0,
            all_rung=series.all_rung,
            n_bins=series.n_bins,
        )
        by_bins.setdefault(series.n_bins, []).append(tagged)

    for label, rel in _CURATED:
        add(label, rel)

    if discover_all and not curated_only:
        for path in discover_mek1_logs(log_root):
            key = str(path.resolve())
            if key in seen_paths:
                continue
            series = parse_occupancy_log(path)
            if series is None:
                continue
            seen_paths.add(key)
            auto_label = path.relative_to(log_root).as_posix().removesuffix("/study.log")
            tagged = OccupancySeries(
                label=auto_label,
                log_path=series.log_path,
                rounds=series.rounds,
                r0=series.r0,
                all_rung=series.all_rung,
                n_bins=series.n_bins,
            )
            by_bins.setdefault(series.n_bins, []).append(tagged)

    for nb in by_bins:
        by_bins[nb].sort(key=lambda s: (-s.max_round, s.label))
    return by_bins


def plot_panel(
    series_list: list[OccupancySeries],
    *,
    n_bins: int,
    out_png: Path,
    r0_threshold: float,
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 6))
    cmap = plt.get_cmap("tab20")
    for i, s in enumerate(series_list):
        ax.plot(
            s.rounds,
            s.r0,
            label=f"{s.label} (→r{s.max_round})",
            color=cmap(i % 20),
            linewidth=1.4,
            alpha=0.9,
        )
    ax.axhline(
        r0_threshold,
        color="0.35",
        linestyle="--",
        linewidth=1.0,
        label=f"r0 freeze threshold ({r0_threshold})",
    )
    hint = _GRID_HINT.get(n_bins, f"n_bins={n_bins}")
    ax.set_xlabel("MC round")
    ax.set_ylabel("r0 occupancy (fraction of occupied bins)")
    ax.set_title(f"MEK1 r0 occupancy vs round — {hint}")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=7,
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_manifest(by_bins: dict[int, list[OccupancySeries]], out_json: Path) -> None:
    payload = {
        str(n_bins): [
            {
                "label": s.label,
                "log_path": s.log_path,
                "max_round": s.max_round,
                "final_r0": s.r0[-1] if s.r0 else None,
                "final_all_rung": s.all_rung[-1] if s.all_rung else None,
            }
            for s in series_list
        ]
        for n_bins, series_list in sorted(by_bins.items())
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-root",
        type=Path,
        default=repo_root() / "logs",
        help="Root directory containing study.log files",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root() / "outputs/analysis/mek1_r0_occupancy_curves",
        help="Directory for PNG + manifest JSON",
    )
    parser.add_argument(
        "--curated-only",
        action="store_true",
        help="Plot only the curated algorithm list (default: curated + auto-discovered)",
    )
    parser.add_argument(
        "--no-discover",
        action="store_true",
        help="Do not auto-discover additional mek1 logs",
    )
    parser.add_argument(
        "--r0-threshold",
        type=float,
        default=0.75,
        help="Horizontal reference line (occupancy freeze threshold)",
    )
    parser.add_argument(
        "--series",
        action="append",
        default=[],
        metavar="LABEL:PATH",
        help="Explicit series (repeatable). PATH may be study.log or Slurm .err",
    )
    args = parser.parse_args()

    by_bins: dict[int, list[OccupancySeries]] = {}
    if args.series:
        for item in args.series:
            if ":" not in item:
                raise SystemExit(f"--series must be LABEL:PATH, got {item!r}")
            name, rel = item.split(":", 1)
            path = Path(rel)
            if not path.is_file():
                path = args.log_root / rel
            series = parse_occupancy_log(path, label=name.strip())
            if series is None:
                raise SystemExit(f"No occupancy lines in {path}")
            by_bins.setdefault(series.n_bins, []).append(series)
        for nb in by_bins:
            by_bins[nb].sort(key=lambda s: (-s.max_round, s.label))
    else:
        by_bins = load_series(
            args.log_root,
            curated_only=args.curated_only,
            discover_all=not args.no_discover and not args.curated_only,
        )
    if not by_bins:
        raise SystemExit("No occupancy series found.")

    for n_bins, series_list in sorted(by_bins.items()):
        out_png = args.out_dir / f"r0_occupancy_nbins{n_bins}.png"
        plot_panel(
            series_list,
            n_bins=n_bins,
            out_png=out_png,
            r0_threshold=args.r0_threshold,
        )
        print(f"wrote {out_png} ({len(series_list)} series)")

    manifest = args.out_dir / "r0_occupancy_series.json"
    write_manifest(by_bins, manifest)
    print(f"wrote {manifest}")


if __name__ == "__main__":
    main()
