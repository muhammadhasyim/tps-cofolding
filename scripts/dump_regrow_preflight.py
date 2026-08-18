#!/usr/bin/env python3
"""Print the planned σ span and, if a CV dump exists, per-step Q.

Used to size ``guide_lambda`` and the log-σ window before a long Mode G run.
Does not require a GPU when only the campaign YAML is available.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--yaml",
        type=Path,
        default=Path("data/campaigns/studies/oneopes_cryptic_stochastic_heun_probe.yaml"),
    )
    parser.add_argument("--cv-dump", type=Path, default=None)
    args = parser.parse_args(argv)
    campaign = yaml.safe_load(args.yaml.read_text(encoding="utf-8"))
    adjoint = campaign.get("adjoint_sde") or {}
    rollout = campaign.get("rollout") or {}
    replicas = campaign.get("replicas") or {}
    configs = replicas.get("configs") or []
    print(f"yaml={args.yaml}")
    print(f"integrator={rollout.get('integrator')} n_sde_steps={rollout.get('n_sde_steps')}")
    print(
        "adjoint_sde "
        f"sigma_max={adjoint.get('sigma_max')} "
        f"sigma_min={adjoint.get('schedule_sigma_min')} "
        f"schedule_power={adjoint.get('schedule_power')}"
    )
    print(f"n_rungs={len(configs)}")
    if configs:
        print(
            f"gamma_span={configs[0].get('score_scale')} -> {configs[-1].get('score_scale')}"
        )
    print(f"regrow_exchange={json.dumps(replicas.get('regrow_exchange'), default=str)}")
    if args.cv_dump is not None and args.cv_dump.is_file():
        payload = json.loads(args.cv_dump.read_text(encoding="utf-8"))
        keys = [k for k in payload if "quadratic" in str(k).lower() or k.endswith("_Q")]
        print(f"cv_dump={args.cv_dump} quadratic_keys={keys[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
