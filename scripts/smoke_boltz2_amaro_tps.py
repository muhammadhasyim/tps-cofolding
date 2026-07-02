#!/usr/bin/env python3
"""Smoke test: Boltz-2 TPS loop with AMARO energy (short MC run)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.evaluation.tps.backend_setup import (
    build_boltzmann_energy_fn,
    build_eval_tps_kernel,
    capability_for_eval_session,
    resolve_cli_backend,
    assign_amaro_bead_types_from_boltz_feats,
)
from tps_cofolding.evaluation.tps.loop import run_tps
from tps_cofolding.paths import repo_root
from tps_cofolding.utils.runtime_env import configure_runtime_defaults


def main() -> None:
    configure_runtime_defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="chignolin")
    parser.add_argument("--yaml", type=Path, required=True, help="Eval campaign YAML")
    parser.add_argument(
        "--boltz-yaml",
        type=Path,
        default=None,
        help="Boltz input YAML (default: data/boltz_yamls/torchmd/<target>.yaml)",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/smoke_boltz2_amaro"))
    parser.add_argument("--n-mc-steps", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kbt", type=float, default=2.5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session

    root = repo_root()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    boltz_yaml = args.boltz_yaml or (
        root / "data" / "boltz_yamls" / "torchmd" / f"{args.target}.yaml"
    )
    if not boltz_yaml.is_file():
        raise FileNotFoundError(f"Boltz YAML not found: {boltz_yaml}")
    session = build_boltz_eval_session(
        args.yaml.resolve(),
        out_dir=out,
        device=args.device,
        cache=root / ".cache/boltz",
        boltz_yaml_override=boltz_yaml,
    )
    backend = resolve_cli_backend(backend="boltz2")
    kernel = build_eval_tps_kernel(session, backend, n_sde_steps=8)
    capability = capability_for_eval_session(session, backend)
    amaro_beads = assign_amaro_bead_types_from_boltz_feats(session.bundle.batch)
    energy_fn, meta = build_boltzmann_energy_fn(
        capability,
        energy_backend="amaro",
        amaro_bead_assignment=amaro_beads,
        all_atom_topology=getattr(session.bundle, "all_atom_topology", None),
        device=session.device,
        repo=root,
    )
    if energy_fn is None:
        raise RuntimeError("AMARO energy_fn not built")

    init = kernel.generate_path(batch_size=1)
    u0 = float(energy_fn(init.terminal).reshape(()).item())
    logging.info("Initial AMARO U=%.3f kJ/mol meta=%s", u0, meta)

    path, _, stats = run_tps(
        kernel,
        init_path=init,
        n_rounds=int(args.n_mc_steps),
        energy_fn=energy_fn,
        kbt=float(args.kbt),
        log_path=out / "tps_mc.jsonl",
    )
    u1 = float(energy_fn(path.terminal).reshape(()).item())
    accepted = sum(1 for s in stats if s.get("accepted"))
    summary = {
        "backend": "boltz2",
        "energy": "amaro",
        "n_mc_steps": args.n_mc_steps,
        "n_accepted_moves": accepted,
        "U_initial_kJ_mol": u0,
        "U_final_kJ_mol": u1,
        "finite": bool(np.isfinite(u0) and np.isfinite(u1)),
    }
    (out / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logging.info("Smoke done: %s", summary)


if __name__ == "__main__":
    main()
