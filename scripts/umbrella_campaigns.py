#!/usr/bin/env python3
"""Generate a ladder of fixed-window umbrella campaigns from an existing cell YAML.

Each window is the base campaign with ``bias.method: restraint`` on one scalar
CV, ``V(s) = 0.5 * kappa * (s - center)**2`` (``HarmonicUmbrellaBias``), and no
OPES-specific study machinery. Windows share the sampler, system, walker count
and move schedule of the base cell; only the restraint centre (and the seed)
change, so the set is analysed with MBAR over the windows
(``scripts/analyze_umbrella_mbar.py``).

    python scripts/umbrella_campaigns.py                       # 12 chignolin windows
    python scripts/umbrella_campaigns.py --n-windows 16 --lo 3.5 --hi 8.0 --kappa 40

Units are those of the CV (angstrom for chignolin) and ``bias.kbt`` (kJ/mol).
Neighbouring windows overlap when the window width ``sqrt(kbt / kappa)`` is
about half the centre spacing; ``suggest_kappa`` applies that rule.

The spring constant should follow the CV's own fluctuation scale, not a fixed
number: ``--kappa-from-dump`` takes the basin width along the CV from an
unbiased cell's CV dump (``replica0_cv_dump.json``), sets the window std to
that width and the centre spacing to ``--spacing-sigmas`` window stds. RMSD-like
CVs shrink their fluctuations as ~1/sqrt(N atoms), so this gives a larger
kappa for larger systems without any per-target constant.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_BASE = REPO / "data/campaigns/studies/ablation_5x11/oneopes_chignolin_opes_metad.yaml"
DEFAULT_OUT = REPO / "data/campaigns/studies/umbrella_chignolin"
DEFAULT_CV = "d_asp3n_gly7o"


def window_centers(lo: float, hi: float, n_windows: int) -> list[float]:
    """Evenly spaced restraint centres, both ends included."""
    if n_windows < 2:
        raise ValueError("an umbrella ladder needs at least two windows")
    if not hi > lo:
        raise ValueError(f"hi ({hi}) must exceed lo ({lo})")
    step = (hi - lo) / (n_windows - 1)
    return [round(lo + i * step, 6) for i in range(n_windows)]


def suggest_kappa(spacing: float, kbt: float, overlap_sigmas: float = 2.0) -> float:
    """Spring constant whose window std is ``spacing / overlap_sigmas``.

    A harmonic window has ``std = sqrt(kbt / kappa)``; ``overlap_sigmas = 2``
    puts neighbouring centres two standard deviations apart, which leaves the
    tails of adjacent windows overlapping. The underlying free-energy slope
    widens or shifts a window, so treat this as a starting value and read the
    MBAR overlap matrix.
    """
    if spacing <= 0.0 or kbt <= 0.0:
        raise ValueError("spacing and kbt must be positive")
    sigma = spacing / float(overlap_sigmas)
    return float(kbt) / (sigma * sigma)


def basin_sigma_from_dump(dump_path: Path, axis: int = 0) -> float:
    """Std of the CV along ``axis`` from a CV dump's unsmoothed 2-D density.

    ``density`` is stored ``[row = grid1][col = grid0]`` (``imshow`` order). The
    dump grid may crop the tails, so this is a lower bound on the std and the
    resulting kappa errs stiff.
    """
    d = json.loads(Path(dump_path).read_text())
    dens = [[float(v) for v in row] for row in d["density"]]
    grid = [float(v) for v in d["grid0" if axis == 0 else "grid1"]]
    if axis == 0:
        marg = [sum(dens[i][j] for i in range(len(dens))) for j in range(len(grid))]
    else:
        marg = [sum(row) for row in dens]
    total = sum(marg)
    if total <= 0.0:
        raise ValueError(f"{dump_path}: empty density")
    mean = sum(g * m for g, m in zip(grid, marg)) / total
    var = sum(m * (g - mean) ** 2 for g, m in zip(grid, marg)) / total
    return math.sqrt(var)


def kappa_from_sigma(sigma: float, kbt: float) -> float:
    """Spring constant giving a window of std ``sigma``: ``kbt / sigma**2``."""
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    return float(kbt) / (float(sigma) ** 2)


def build_window_yaml(
    base: Mapping[str, Any],
    *,
    index: int,
    center: float,
    kappa: float,
    cv: str = DEFAULT_CV,
    n_walkers: int | None = None,
    name_prefix: str = "umbrella_chignolin",
) -> dict[str, Any]:
    """Return the campaign dict for one window (``base`` is not modified)."""
    cfg = copy.deepcopy(dict(base))
    cfg["name"] = f"{name_prefix}_w{index:02d}"

    study = cfg.setdefault("study", {})
    study["seed"] = int(study.get("seed", 0)) + index
    # OPES-only freezing rules do not apply to a fixed restraint.
    study.setdefault("occupancy_freeze", {})["enabled"] = False
    study.setdefault("opes_convergence_freeze", {})["enabled"] = False
    fes = study.setdefault("fes", {})
    fes["reweight_cv"] = cv
    fes["estimators"] = ["per_replica"]

    kbt = float(cfg["bias"]["kbt"])
    cfg["bias"] = {
        "engine": "torch",
        "method": "restraint",
        "kbt": kbt,
        "pace": 1,
        "cvs": [cv],
        "params": {"at": float(center), "kappa": float(kappa)},
    }

    replicas = cfg.setdefault("replicas", {})
    replicas["bias_sharing"] = "per_group"
    if n_walkers is not None:
        for rung in replicas.get("configs", []):
            rung["n_walkers"] = int(n_walkers)
    return cfg


def write_ladder(
    base_path: Path,
    out_dir: Path,
    *,
    lo: float = 0.0,
    hi: float = 1.0,
    n_windows: int = 2,
    kappa: float | None = None,
    cv: str = DEFAULT_CV,
    n_walkers: int | None = None,
    centers: list[float] | None = None,
) -> list[Path]:
    """Write ``w00 .. w{n-1}`` YAMLs plus ``ladder.yaml`` (the analysis input)."""
    base = yaml.safe_load(base_path.read_text())
    kbt = float(base["bias"]["kbt"])
    centers = [float(c) for c in centers] if centers is not None else window_centers(lo, hi, n_windows)
    if len(centers) < 2:
        raise ValueError("an umbrella ladder needs at least two windows")
    spacing = min(b - a for a, b in zip(centers, centers[1:]))
    k = float(kappa) if kappa is not None else suggest_kappa(spacing, kbt)

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("oneopes_umbrella_chignolin_w*.yaml"):
        stale.unlink()
    paths: list[Path] = []
    for i, c in enumerate(centers):
        cfg = build_window_yaml(base, index=i, center=c, kappa=k, cv=cv, n_walkers=n_walkers)
        path = out_dir / f"oneopes_umbrella_chignolin_w{i:02d}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        paths.append(path)

    ladder = {
        "cv": cv,
        "kbt": kbt,
        "kappa": k,
        "base_yaml": str(base_path.relative_to(REPO)) if base_path.is_relative_to(REPO) else str(base_path),
        "windows": [
            {"index": i, "center": c, "yaml": paths[i].name, "output": f"w{i:02d}"}
            for i, c in enumerate(centers)
        ],
    }
    (out_dir / "ladder.yaml").write_text(yaml.safe_dump(ladder, sort_keys=False))
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--cv", default=DEFAULT_CV)
    ap.add_argument("--n-windows", type=int, default=None, help="default: derived from the window spacing")
    ap.add_argument("--lo", type=float, default=3.5, help="first window centre (CV units)")
    ap.add_argument("--hi", type=float, default=8.0, help="last window centre (CV units)")
    ap.add_argument("--centers", type=float, nargs="+", default=None, help="explicit window centres (overrides lo/hi)")
    ap.add_argument("--kappa", type=float, default=None, help="spring constant (overrides the other rules)")
    ap.add_argument("--kappa-from-dump", type=Path, default=None,
                    help="CV dump JSON of an unbiased cell; window std = its basin std along the CV")
    ap.add_argument("--spacing-sigmas", type=float, default=2.0,
                    help="centre spacing in window stds when kappa comes from a dump")
    ap.add_argument("--n-walkers", type=int, default=None, help="override walkers per window")
    args = ap.parse_args()

    base = yaml.safe_load(args.base.read_text())
    kbt = float(base["bias"]["kbt"])
    kappa = args.kappa
    n_windows = args.n_windows
    if kappa is None and args.kappa_from_dump is not None:
        sigma = basin_sigma_from_dump(args.kappa_from_dump)
        kappa = kappa_from_sigma(sigma, kbt)
        print(f"basin std along {args.cv}: {sigma:.4f} -> kappa {kappa:.1f}")
        if args.centers is None and n_windows is None:
            step = args.spacing_sigmas * sigma
            n_windows = max(2, int(math.ceil((args.hi - args.lo) / step)) + 1)
    if args.centers is None and n_windows is None:
        n_windows = 12

    paths = write_ladder(
        args.base,
        args.out,
        lo=args.lo,
        hi=args.hi,
        n_windows=n_windows or 2,
        kappa=kappa,
        cv=args.cv,
        n_walkers=args.n_walkers,
        centers=args.centers,
    )
    ladder = yaml.safe_load((args.out / "ladder.yaml").read_text())
    cs = [w["center"] for w in ladder["windows"]]
    std = math.sqrt(ladder["kbt"] / ladder["kappa"])
    print(f"wrote {len(paths)} windows to {args.out}")
    print(f"  centres {cs[0]}..{cs[-1]} (min spacing {min(b - a for a, b in zip(cs, cs[1:])):.3f}), "
          f"kappa {ladder['kappa']:.3f}, window std {std:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
