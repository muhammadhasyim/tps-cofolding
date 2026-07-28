#!/usr/bin/env python3
"""Preflight validator for the perturbation-as-model TPS matrix.

Checks, per (model, target):
  - model is ready
  - campaign YAML, prep marker, native marker, manifest exist
  - optional: MSA feats perturbation changes the batch (unit-level smoke)

Exit codes:
  0 = all checks passed
  1 = soft warnings only (missing optional assets)
  2 = hard failures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tps_cofolding.backends.conditioning import (
    IdentityConditioning,
    apply_feats_perturbation,
    perturbation_from_id,
)
from tps_cofolding.config.model_registry import (
    READY_MODEL_IDS,
    ensure_default_confornet_ckpt,
    require_ready_model,
)
from tps_cofolding.config.target_registry import MATRIX_TARGET_IDS, require_target
from tps_cofolding.paths import repo_root


def _fake_feats() -> dict:
    b, n_msa, n_res = 1, 32, 12
    msa = torch.randint(0, 20, (b, n_msa, n_res), dtype=torch.long)
    return {
        "msa": msa,
        "msa_mask": torch.ones(b, n_msa, n_res),
        "msa_paired": torch.zeros(b, n_msa, n_res),
        "has_deletion": torch.zeros(b, n_msa, n_res),
        "deletion_value": torch.zeros(b, n_msa, n_res),
        "profile": torch.zeros(b, n_res, 33),
        "deletion_mean": torch.zeros(b, n_res),
    }


def check_perturbation_changes_feats(model_id: str) -> None:
    model = require_ready_model(model_id)
    # Non-Boltz backends are full models, not Boltz pre-trunk perturbations.
    if model.backend != "boltz2":
        return
    if model_id == "confornet_phi":
        ensure_default_confornet_ckpt()
        pert = perturbation_from_id(
            model_id, confornet_ckpt=str(model.confornet_ckpt)
        )
        # ConforNet acts on z, not feats — skip feats equality check.
        assert hasattr(pert, "apply_to_z")
        z = torch.ones(1, 2, 2, 128)
        assert not torch.allclose(pert.apply_to_z(z), z)
        return
    pert = perturbation_from_id(
        model.conditioning_id
        if model_id != "boltz2"
        else "boltz2",
        confornet_ckpt=str(model.confornet_ckpt) if model.confornet_ckpt else None,
    )
    feats = _fake_feats()
    out = apply_feats_perturbation(feats, pert)
    if isinstance(pert, IdentityConditioning):
        # Deep copy may still equal
        assert out["msa"].shape == feats["msa"].shape
        return
    assert not torch.equal(out["msa"], feats["msa"]), (
        f"{model_id}: perturbation did not change msa (silent no-op risk)"
    )


def check_backend_assets(model_id: str, *, root: Path) -> list[str]:
    """Return hard-failure messages for missing weights / pixi envs."""
    model = require_ready_model(model_id)
    hard: list[str] = []
    env_py = root / ".pixi" / "envs" / model.pixi_env / "bin" / "python"
    if model.pixi_env != "default" and not env_py.is_file():
        hard.append(
            f"{model_id}: missing pixi env {model.pixi_env} "
            f"(pixi install -e {model.pixi_env} && pixi run bootstrap-{model.pixi_env})"
        )
    if model.backend == "of3p":
        of3 = root / ".cache" / "openfold"
        if not (of3 / "of3-p2-155k.pt").is_file():
            hard.append(f"{model_id}: missing OF3p weights at {of3 / 'of3-p2-155k.pt'}")
    elif model.backend == "decaf_boltz1":
        ckpt = root / ".cache" / "decaf" / "decaf_ckpt.ckpt"
        if not ckpt.is_file():
            hard.append(f"{model_id}: missing DeCAF weights at {ckpt}")
    elif model.backend == "protenix":
        root_dir = root / ".cache" / "protenix"
        ckpt = root_dir / "checkpoint" / "protenix_base_default_v1.0.0.pt"
        if not ckpt.is_file():
            hard.append(f"{model_id}: missing Protenix weights at {ckpt}")
        common = root_dir / "common" / "components.cif"
        if not common.is_file():
            hard.append(f"{model_id}: missing Protenix common cache at {common}")
    return hard


def check_matrix_json_for_target(model_id: str, target_id: str, *, root: Path) -> list[str]:
    """Hard-fail when of3p/protenix matrix JSON is missing for a target."""
    model = require_ready_model(model_id)
    target = require_target(target_id, root=root)
    hard: list[str] = []
    if model.backend == "of3p":
        path = root / "data" / "of3p_queries" / target.group / f"{target.target_id}.json"
        if not path.is_file():
            hard.append(f"{model_id}/{target_id}: missing OF3p query JSON {path}")
    elif model.backend == "protenix":
        path = (
            root / "data" / "protenix_inputs" / target.group / f"{target.target_id}.json"
        )
        if not path.is_file():
            hard.append(f"{model_id}/{target_id}: missing Protenix JSON {path}")
    return hard


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="*", default=list(READY_MODEL_IDS))
    p.add_argument("--targets", nargs="*", default=list(MATRIX_TARGET_IDS))
    p.add_argument(
        "--require-prep",
        action="store_true",
        help="Fail hard if prep/native markers are missing",
    )
    args = p.parse_args(argv)

    root = repo_root()
    hard: list[str] = []
    soft: list[str] = []

    for mid in args.models:
        try:
            require_ready_model(mid)
            check_perturbation_changes_feats(mid)
            hard.extend(check_backend_assets(mid, root=root))
        except Exception as exc:  # noqa: BLE001
            hard.append(f"model {mid}: {exc}")

    for tid in args.targets:
        try:
            t = require_target(tid, root=root)
        except Exception as exc:  # noqa: BLE001
            hard.append(f"target {tid}: {exc}")
            continue
        if not t.campaign_yaml.is_file():
            hard.append(f"{tid}: missing campaign {t.campaign_yaml}")
        if not t.manifest.is_file():
            hard.append(f"{tid}: missing manifest {t.manifest}")
        if not t.prep_marker.exists():
            msg = f"{tid}: missing prep {t.prep_marker}"
            (hard if args.require_prep else soft).append(msg)
        if not t.native_marker.is_file():
            msg = f"{tid}: missing native {t.native_marker}"
            (hard if args.require_prep else soft).append(msg)
        for mid in args.models:
            try:
                hard.extend(check_matrix_json_for_target(mid, tid, root=root))
            except Exception as exc:  # noqa: BLE001
                hard.append(f"{mid}/{tid}: {exc}")

    print(f"preflight models={args.models}")
    print(f"preflight targets={len(args.targets)}")
    if soft:
        print(f"WARNINGS ({len(soft)}):")
        for s in soft:
            print(f"  - {s}")
    if hard:
        print(f"FAILURES ({len(hard)}):")
        for h in hard:
            print(f"  - {h}")
        return 2
    print("OK" + (" (with warnings)" if soft else ""))
    return 1 if soft else 0


if __name__ == "__main__":
    raise SystemExit(main())
