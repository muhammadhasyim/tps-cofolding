#!/usr/bin/env python3
"""Expand each system's score-tempering prod ladder to N rungs for the PT24 campaign.

The Particle Gibbs / standard PT24 campaign runs a finer replica ladder than the
8-rung publication track so adjacent rungs overlap more (better swap mixing) and
so the intra-job GPU batch is fully saturated. This generator does *not* retune
the physics: it copies each ``oneopes_{sys}_score_tempering_prod.yaml`` verbatim
and only resamples ``replicas.configs`` onto ``--n-rungs`` points by linear
interpolation of every per-rung numeric knob (``score_scale``, ``bias_scale``,
...). Endpoints are preserved exactly, so ``barrier``, ``biasfactor``, ``sigma``,
CVs, walls, seed and ``integrator: heun`` are untouched.

The sampler arm (standard Metropolis vs Particle Gibbs) is a launch-time CLI
override (``--shoot-mode`` / ``--n-particles``), so a single YAML per system
feeds both arms and both models.

Example::

    pixi run python scripts/generate_pt24_particle_gibbs_yamls.py --n-rungs 24
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import yaml

from tps_cofolding._deprecation import warn_deprecated

warn_deprecated(
    "scripts/generate_pt24_particle_gibbs_yamls.py",
    replacement="existing OneOPES campaign YAML under data/campaigns/studies/",
)

# System id -> source prod YAML stem (all under data/campaigns/studies/).
PROD_YAML_BY_SYSTEM: dict[str, str] = {
    "chignolin": "oneopes_chignolin_score_tempering_prod.yaml",
    "cryptic": "oneopes_cryptic_score_tempering_prod.yaml",
    "1a9u": "oneopes_mdd_1a9u_score_tempering_prod.yaml",
    "kinase": "oneopes_kinase_dfg_score_tempering_prod.yaml",
    "mek1": "oneopes_mek1_fzc_score_tempering_prod.yaml",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _interp_configs(
    configs: list[dict[str, Any]],
    n_rungs: int,
) -> list[dict[str, Any]]:
    """Resample a monotone rung ladder onto ``n_rungs`` linearly interpolated rungs.

    ``kbt`` is carried constant; every other numeric per-rung field present in
    the source is interpolated in source-index space so the cold (rung 0) and
    hot (rung -1) endpoints are reproduced exactly.
    """
    n0 = len(configs)
    if n0 < 2:
        raise ValueError(f"need >= 2 source rungs to interpolate; got {n0}")
    if n_rungs < 2:
        raise ValueError(f"--n-rungs must be >= 2; got {n_rungs}")

    kbt = float(configs[0]["kbt"])
    numeric_keys: list[str] = []
    for cfg in configs:
        for key, val in cfg.items():
            if key != "kbt" and isinstance(val, (int, float)) and key not in numeric_keys:
                numeric_keys.append(key)

    def _value_at(frac: float, key: str) -> float:
        x = frac * (n0 - 1)
        lo = int(math.floor(x))
        hi = min(lo + 1, n0 - 1)
        t = x - lo
        v_lo = float(configs[lo].get(key, 1.0))
        v_hi = float(configs[hi].get(key, 1.0))
        return v_lo + (v_hi - v_lo) * t

    out: list[dict[str, Any]] = []
    for j in range(n_rungs):
        frac = j / (n_rungs - 1)
        row: dict[str, Any] = {"kbt": kbt}
        for key in numeric_keys:
            row[key] = round(_value_at(frac, key), 6)
        out.append(row)
    return out


def _build_pt24_yaml(prod_path: Path, *, n_rungs: int) -> dict[str, Any]:
    campaign = yaml.safe_load(prod_path.read_text())
    if not isinstance(campaign, dict):
        raise ValueError(f"{prod_path} did not parse to a mapping")
    replicas = campaign.get("replicas")
    if not isinstance(replicas, dict) or "configs" not in replicas:
        raise ValueError(f"{prod_path} missing replicas.configs")
    configs = list(replicas["configs"])
    replicas["configs"] = _interp_configs(configs, n_rungs)
    replicas["exchange_interval"] = int(replicas.get("exchange_interval", 1))
    replicas["mode"] = str(replicas.get("mode", "score_tempering"))
    name = str(campaign.get("name", prod_path.stem))
    campaign["name"] = name.replace("_score_tempering_prod", "_score_tempering_pt24")
    return campaign


def _out_path(prod_path: Path, out_dir: Path) -> Path:
    stem = prod_path.name.replace("_score_tempering_prod", "_score_tempering_pt24")
    return out_dir / stem


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-rungs", type=int, default=24, help="Rungs per ladder (default 24)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output dir (default data/campaigns/studies)",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=list(PROD_YAML_BY_SYSTEM),
        help="System ids to generate (default: all five showcase systems)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = _repo_root()
    studies = root / "data" / "campaigns" / "studies"
    out_dir = args.out_dir or studies
    out_dir.mkdir(parents=True, exist_ok=True)

    header = (
        f"# PT24 finer score-tempering ladder ({args.n_rungs} rungs) for the\n"
        "# Particle Gibbs / standard TPS-OPES-PT campaign. Auto-generated from the\n"
        "# 8-rung prod YAML by linear interpolation of the rung ladder; barrier,\n"
        "# biasfactor, sigma, CVs, walls, seed and integrator=heun are unchanged.\n"
        "# The sampler arm (single vs particle_gibbs) is a --shoot-mode CLI override.\n"
        "# Regenerate: pixi run python scripts/generate_pt24_particle_gibbs_yamls.py\n"
    )

    written: list[Path] = []
    for system in args.systems:
        if system not in PROD_YAML_BY_SYSTEM:
            raise SystemExit(f"unknown system {system!r}; known: {sorted(PROD_YAML_BY_SYSTEM)}")
        prod_path = studies / PROD_YAML_BY_SYSTEM[system]
        if not prod_path.is_file():
            raise SystemExit(f"missing prod YAML: {prod_path}")
        campaign = _build_pt24_yaml(prod_path, n_rungs=args.n_rungs)
        dest = _out_path(prod_path, out_dir)
        body = yaml.safe_dump(campaign, sort_keys=False, default_flow_style=False)
        dest.write_text(header + body)
        n = len(campaign["replicas"]["configs"])
        hot = campaign["replicas"]["configs"][-1]["score_scale"]
        written.append(dest)
        print(f"{system}: {dest}  ({n} rungs, gamma_hot={hot})")

    print(f"wrote {len(written)} PT24 YAMLs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
