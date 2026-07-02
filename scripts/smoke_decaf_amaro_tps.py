#!/usr/bin/env python3
"""Smoke test: DeCAF-Boltz1 TPS loop with AMARO energy (short MC run)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.backends.boltz.session import boltz_results_run_dir
from tps_cofolding.backends.decaf.session import build_decaf_session
from tps_cofolding.backends.factory import build_tps_kernel_from_session, capability_for_session
from tps_cofolding.evaluation.tps.backend_setup import build_boltzmann_energy_fn
from tps_cofolding.evaluation.tps.loop import run_tps
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.forcefield.bead_types import assign_amaro_bead_types
from tps_cofolding.utils.runtime_env import configure_runtime_defaults


def _beads_from_feats(feats: dict) -> object:
    ref_el = feats["ref_element"]
    if ref_el.ndim == 3:
        el_idx = ref_el.argmax(dim=-1).reshape(-1).cpu().numpy()
    else:
        el_idx = ref_el.reshape(-1).cpu().numpy()
    # Boltz element index -> symbol (first 128 slots; protein heavy atoms).
    _SYMS = ["", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl"]
    elements = np.array([_SYMS[int(i)] if int(i) < len(_SYMS) else "C" for i in el_idx], dtype=str)
    return assign_amaro_bead_types(elements=elements)


def main() -> None:
    configure_runtime_defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="chignolin")
    parser.add_argument(
        "--boltz-yaml",
        type=Path,
        default=None,
        help="Boltz input YAML (default: data/boltz_yamls/torchmd/<target>.yaml)",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/smoke_decaf_amaro"))
    parser.add_argument("--n-mc-steps", type=int, default=5)
    parser.add_argument("--n-sde-steps", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kbt", type=float, default=2.5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    root = repo_root()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    yaml_path = args.boltz_yaml or (
        root / "data" / "boltz_yamls" / "torchmd" / f"{args.target}.yaml"
    )
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Boltz YAML not found: {yaml_path}")
    run_dir = boltz_results_run_dir(out, yaml_path.stem)
    device = torch.device(args.device)
    session = build_decaf_session(
        yaml_path=yaml_path,
        cache=root / ".cache/decaf",
        boltz_run_dir=run_dir,
        device=device,
        num_sampling_steps=int(args.n_sde_steps),
        multiplicity=1,
    )
    kernel = build_tps_kernel_from_session(session, "decaf_boltz1", n_sde_steps=int(args.n_sde_steps))
    capability = capability_for_session(session, "decaf_boltz1")
    beads = _beads_from_feats(session.feats)
    energy_fn, meta = build_boltzmann_energy_fn(
        capability,
        energy_backend="amaro",
        amaro_bead_assignment=beads,
        device=device,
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
        "backend": "decaf_boltz1",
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
