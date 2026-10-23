#!/usr/bin/env python
"""Figure 1, shooting panel: real pCN shooting moves of one EF-Tu walker with the live Boltz-2 model.

One OPES MetaD walker of ``outputs/ablation_5x11_af3/cryptic/opes_metad`` (Boltz-2, AF3 Algorithm 18) is taken
from its last checkpoint and moved exactly as the production sampler moves it (``loop.py`` single-walker pCN
branch, the same calls the batched move makes per walker):

    eps'_j = rho eps_j + sqrt((1 - rho^2) nu_j) xi_j      for every step j >= k   (pcn_refresh_suffix)
    x'_{k..L} = Algorithm 18 suffix from x_k with eps' and the stored SE(3) augmentations (af3_replay_for_path)
    candidate = old path[:k] + suffix                                               (_splice_path)
    acceptance = min(1, exp(-(V(s_new) - V(s_old))))   V from the cell's live OPES bank, in kT

First a sanity check: ``rho = 1`` from step ``--k-sanity`` must reproduce the stored terminal. Then three shoot
indices (early sigma ~150 A, middle ~20 A, late noisy ~2 A) at the cell's rho, and ``rho = 0`` at the middle one.
The cell's checkpoints are read only.

    PYTHONPATH=src:. CUDA_VISIBLE_DEVICES=1 nice -n 10 .pixi/envs/default/bin/python scripts/paper/fig1_shoot.py

Writes ``outputs/analysis/fig1_realdata/data/shoot.npz`` and ``shoot.log``.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts", REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CELL = REPO / "outputs/ablation_5x11_af3/cryptic/opes_metad"
CAMPAIGN = REPO / "data/campaigns/studies/ablation_5x11/oneopes_cryptic_opes_metad.yaml"
DATA = REPO / "outputs/analysis/fig1_realdata/data"
#: Target sigma (A) of the three shoot indices; the late one is restricted to noisy steps (nu_k > 0).
SIGMA_TARGETS = {"early": 150.0, "middle": 20.0, "late": 2.0}

LOG = logging.getLogger("fig1_shoot")


def log(msg: str) -> None:
    LOG.info(msg)


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """RMSD of ``a`` onto ``b`` after optimal superposition (both (n, 3))."""
    pa, pb = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(pa.T @ pb)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt((((pa @ r) - pb) ** 2).sum(1).mean()))


def sanity_batched(args, state: dict, campaign: dict, pcn_cfg) -> None:
    """``rho = 1`` replay of every walker from ``k`` in one batch, as ``_pcn_replicas_cross_batched`` launches it."""
    import torch
    from dataclasses import fields, replace

    from scripts.paper.fig1_realdata import atom_table
    from tps_cofolding.evaluation.tps.af3_replay import af3_replay_for_replicas
    from tps_cofolding.evaluation.tps.oneopes_checkpoint import _path_from_payload
    from tps_cofolding.evaluation.tps.pcn import pcn_refresh_step
    from tps_cofolding.evaluation.tps.studies._kernel_build import build_live_kernel_for_backend
    from tps_cofolding.evaluation.tps.studies.oneopes import _resolve_yaml_path
    from tps_cofolding.utils.random_seeds import seed_rank
    from tps_cofolding.utils.rng_state import configure_exact_runtime

    device = torch.device(args.device)
    reps = state["replicas"]
    n_w = len(reps)
    paths = []
    for rep in reps:
        p = _path_from_payload({k: v for k, v in rep.items() if k not in ("config", "cv_committed")})
        p = replace(p, **{f.name: getattr(p, f.name).clone() for f in fields(p)
                          if isinstance(getattr(p, f.name), torch.Tensor)})
        paths.append(p.to(device))
        assert float(rep["config"]["score_scale"]) == 1.0 and float(rep["config"]["noise_scale"]) == 1.0
    del state, reps
    k = int(args.k_sanity)
    L = int(paths[0].n_steps)
    configure_exact_runtime(strict=True)
    master_seed = int((campaign.get("study") or {}).get("seed"))
    os.environ["TPS_MASTER_SEED"] = str(master_seed)
    rank_seed = seed_rank(master_seed, 0)
    t = time.time()
    torch.cuda.reset_peak_memory_stats()
    kernel, _ = build_live_kernel_for_backend(
        campaign, yaml_path=_resolve_yaml_path(campaign, None), device=args.device, backend="boltz2",
        n_sde_steps=None, multiplicity=n_w, seed=rank_seed, score_tempering=False, model_id="boltz2",
    )
    log(f"kernel (multiplicity {n_w}) built in {time.time() - t:.0f}s")
    score = torch.ones(n_w, device=device, dtype=torch.float64)
    noise = torch.ones(n_w, device=device, dtype=torch.float64)
    with torch.no_grad():
        # rho = 1: pcn_refresh_step returns each stored draw unchanged (zeros where nu = 0), as in production.
        eps = [torch.cat([pcn_refresh_step(p.step_eps[m], 1.0, float(p.step_noise_var[m])) for p in paths], 0)
               for m in range(k, L)]
        x_k = torch.cat([p.trajectory[k] for p in paths], dim=0)
        replay = af3_replay_for_replicas(kernel, paths, k, score_scale=score, noise_scale=noise,
                                         keep_augmentation=(pcn_cfg is None or pcn_cfg.augmentation == "keep"))
        t = time.time()
        suffix = kernel.generate_suffix(x_k, start_step=k, score_scale=score, noise_scale=noise,
                                        step_eps_override=eps, **replay)
        torch.cuda.synchronize()
    dt = time.time() - t
    atoms = atom_table()
    n_live = int(atoms["n"])
    ca = np.flatnonzero(atoms["name"] == "CA")
    new = suffix.trajectory[:, :, :n_live].double().cpu().numpy()          # (L-k+1, W, n, 3)
    old = torch.stack([p.trajectory[k:, 0, :n_live] for p in paths], 1).double().cpu().numpy()
    dev = np.abs(new - old).max(axis=-1)                                     # (L-k+1, W, n)
    term_max = dev[-1].max(axis=1)
    frame_max = dev.max(axis=2)                                              # (L-k+1, W)
    rmsd = np.array([kabsch_rmsd(new[-1, w][ca], old[-1, w][ca]) for w in range(n_w)])
    w = int(args.walker)
    log(f"BATCHED SANITY rho=1, k={k}, {n_w} walkers in one batch ({dt:.1f}s): walker {w} max |x_L - stored| "
        f"{term_max[w]:.3e} A, CA RMSD {rmsd[w]:.3e} A, frame k+1 max {frame_max[1, w]:.3e} A; all walkers: "
        f"terminal max {term_max.max():.3e} A (median {np.median(term_max):.3e}), CA RMSD max {rmsd.max():.3e} A, "
        f"{int((term_max == 0).sum())} walkers bit-exact; peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    np.savez_compressed(args.out, k=np.array(k), terminal_max_abs_dx_A=term_max, terminal_ca_rmsd_A=rmsd,
                        frame_max_abs_dx_A=frame_max, sigma=paths[0].sigmas.double().cpu().numpy())
    log(f"wrote {args.out}")


def sanity_fresh(args, path_cpu, campaign: dict, pcn_cfg) -> None:
    """Diagnostic: is the rho = 1 replay exact on a path drawn in this process, and is the stored-path deviation rigid?"""
    import torch

    from scripts.paper.fig1_realdata import atom_table
    from tps_cofolding.evaluation.tps.af3_replay import af3_replay_for_path
    from tps_cofolding.evaluation.tps.loop import _splice_path
    from tps_cofolding.evaluation.tps.pcn import pcn_refresh_suffix
    from tps_cofolding.evaluation.tps.studies._kernel_build import build_live_kernel_for_backend
    from tps_cofolding.evaluation.tps.studies.oneopes import _resolve_yaml_path
    from tps_cofolding.utils.random_seeds import seed_rank
    from tps_cofolding.utils.rng_state import configure_exact_runtime

    configure_exact_runtime(strict=True)
    master_seed = int((campaign.get("study") or {}).get("seed"))
    os.environ["TPS_MASTER_SEED"] = str(master_seed)
    rank_seed = seed_rank(master_seed, 0)
    kernel, _ = build_live_kernel_for_backend(
        campaign, yaml_path=_resolve_yaml_path(campaign, None), device=args.device, backend="boltz2",
        n_sde_steps=None, multiplicity=1, seed=rank_seed, score_tempering=False, model_id="boltz2",
    )
    atoms = atom_table()
    n_live = int(atoms["n"])
    k = int(args.k_sanity)

    def replay(path):
        with torch.no_grad():
            eps = pcn_refresh_suffix(path.step_eps, path.step_noise_var, 1.0, shoot_index=k, rng=random.Random(0))
            kw = {"noise_scale": 1.0, "score_scale": 1.0, "step_eps_override": eps}
            kw.update(af3_replay_for_path(kernel, path, k, score_scale=1.0, noise_scale=1.0,
                                          keep_augmentation=(pcn_cfg is None or pcn_cfg.augmentation == "keep")))
            cand = _splice_path(path, kernel.generate_suffix(path.trajectory[k], start_step=k, **kw), k)
        return cand.trajectory[:, 0, :n_live].double().cpu().numpy()

    def report(tag, old, new):
        raw = np.abs(new - old).max(axis=(1, 2))
        sup = np.array([kabsch_rmsd(new[f], old[f]) for f in range(len(old))])
        rms = np.sqrt(((new - old) ** 2).sum(-1).mean(-1))
        f1 = k + 1
        pa, pb = new[f1] - new[f1].mean(0), old[f1] - old[f1].mean(0)
        u, _, vt = np.linalg.svd(pa.T @ pb)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(u @ vt) - 1) / 2))))
        log(f"{tag}: rho=1 from k={k}: max|dx| frame k+1 {raw[f1]:.3e} A, terminal {raw[-1]:.3e} A; plain RMSD frame k+1 "
            f"{rms[f1]:.3e} A, after superposition {sup[f1]:.3e} A (rotation {ang:.3f} deg); terminal all-atom RMSD "
            f"plain {rms[-1]:.3e} / superposed {sup[-1]:.3e} A; bit-exact frames {int((raw == 0).sum())}/{len(raw)}")
        return raw, rms, sup

    t = time.time()
    torch.manual_seed(args.seed)
    fresh = kernel.generate_path(batch_size=1, score_scale=1.0, noise_scale=1.0)
    fresh_traj = fresh.trajectory[:, 0, :n_live].double().cpu().numpy()
    log(f"fresh path drawn in {time.time() - t:.0f}s")
    f_raw, f_rms, f_sup = report("FRESH (drawn in this process)", fresh_traj, replay(fresh))
    f2_raw, _, _ = report("FRESH second replay", fresh_traj, replay(fresh))
    path = path_cpu.to(torch.device(args.device))
    old = path_cpu.trajectory[:, 0, :n_live].double().numpy()
    s_raw, s_rms, s_sup = report(f"STORED walker {args.walker}", old, replay(path))
    np.savez_compressed(args.out, k=np.array(k), sigma=path_cpu.sigmas.double().numpy(),
                        fresh_max_abs_dx_A=f_raw, fresh_rmsd_A=f_rms, fresh_rmsd_superposed_A=f_sup,
                        fresh_second_max_abs_dx_A=f2_raw,
                        stored_max_abs_dx_A=s_raw, stored_rmsd_A=s_rms, stored_rmsd_superposed_A=s_sup)
    log(f"wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--walker", type=int, default=83)
    ap.add_argument("--k-sanity", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261021, help="base seed; proposal i uses seed + i")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-compile", action="store_true", help="eager Boltz (production compiles)")
    ap.add_argument("--out", type=Path, default=DATA / "shoot.npz")
    ap.add_argument(
        "--sanity-batch", action="store_true",
        help="diagnostic only: rho = 1 replay of ALL walkers from --k-sanity in one batch, as the production "
             "round batches them (writes shoot_sanity_batch.npz/.log, no proposals)",
    )
    ap.add_argument(
        "--sanity-fresh", action="store_true",
        help="diagnostic only: rho = 1 replay of a path drawn in this process and of the stored path, with "
             "superposed per-frame RMSD (writes shoot_sanity_fresh.npz/.log, no proposals)",
    )
    args = ap.parse_args()
    if args.sanity_batch and args.out == DATA / "shoot.npz":
        args.out = DATA / "shoot_sanity_batch.npz"
    if args.sanity_fresh and args.out == DATA / "shoot.npz":
        args.out = DATA / "shoot_sanity_fresh.npz"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.out.with_suffix(".log"), mode="w")],
    )
    for noisy in ("tps_cofolding", "boltz"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    t_start = time.time()

    import torch

    from scripts.paper.fig1_realdata import atom_table
    from tps_cofolding.evaluation.tps.af3_replay import af3_replay_for_path
    from tps_cofolding.evaluation.tps.epoch_mbar import evaluate_bank_kbt, live_bank_from_state_pt
    from tps_cofolding.evaluation.tps.loop import _splice_path
    from tps_cofolding.evaluation.tps.oneopes_checkpoint import _path_from_payload
    from tps_cofolding.evaluation.tps.oneopes_cv_dump import parse_dump_cvs
    from tps_cofolding.evaluation.tps.pcn import pcn_config_from_dict, pcn_refresh_suffix, rung_base_draws
    from tps_cofolding.evaluation.tps.studies._kernel_build import (
        build_live_kernel_for_backend,
        build_oneopes_study_cv_fn,
        campaign_has_tempered_rungs,
    )
    from tps_cofolding.evaluation.tps.studies.oneopes import _resolve_yaml_path, load_campaign_yaml
    from tps_cofolding.physics.bias.factory import resolve_bias_config_from_campaign
    from tps_cofolding.physics.tilt import drift_shift_scale
    from tps_cofolding.utils.random_seeds import seed_rank
    from tps_cofolding.utils.rng_state import configure_exact_runtime

    # ---------------------------------------------------------------- the cell's checkpoint (read only)
    ckdir = CELL / "checkpoints"
    gen = (ckdir / "LATEST").read_text().strip()
    state_pt = ckdir / gen / "rank_000" / "state.pt"
    log(f"cell {CELL.relative_to(REPO)} generation {gen}")
    t = time.time()
    state = torch.load(state_pt, map_location="cpu", mmap=True, weights_only=False)
    log(f"state.pt loaded (mmap) in {time.time() - t:.0f}s; completed_round {state['completed_round']}, "
        f"{len(state['replicas'])} walkers")
    rep = state["replicas"][args.walker]
    assert int(rep["walker_idx"]) == args.walker, rep["walker_idx"]
    cfg_rep = rep["config"]
    score_scale, noise_scale = float(cfg_rep["score_scale"]), float(cfg_rep["noise_scale"])
    path_cpu = _path_from_payload({k: v for k, v in rep.items() if k not in ("config", "cv_committed")})
    path_cpu = path_cpu.to("cpu")
    # Clone off the mmap so nothing later touches the checkpoint file.
    from dataclasses import fields, replace

    path_cpu = replace(path_cpu, **{
        f.name: getattr(path_cpu, f.name).clone()
        for f in fields(path_cpu) if isinstance(getattr(path_cpu, f.name), torch.Tensor)
    })
    cv_committed = np.asarray(rep["cv_committed"], dtype=np.float64)
    ctrl = dict(state.get("pcn_rho_controller") or {})
    campaign = load_campaign_yaml(CAMPAIGN)
    pcn_cfg = pcn_config_from_dict((campaign.get("study") or {}).get("pcn"))
    rho_cell = float(ctrl["rho"]) if "rho" in ctrl else float(pcn_cfg.rho)
    log(f"walker {args.walker}: score_scale {score_scale} noise_scale {noise_scale} tempering_mode "
        f"{cfg_rep.get('tempering_mode')}; committed CV {np.round(cv_committed, 4).tolist()} "
        f"(rmsd_to_apo nm, rg nm, rmsd_to_holo nm)")
    log(f"pCN rho controller {json.dumps(ctrl)}; configured pcn {pcn_cfg}; rho used {rho_cell}")
    if args.sanity_batch:
        sanity_batched(args, state, campaign, pcn_cfg)
        return
    if args.sanity_fresh:
        del state, rep
        sanity_fresh(args, path_cpu, campaign, pcn_cfg)
        return
    del state, rep

    sig = path_cpu.sigmas.double().numpy()
    nu = path_cpu.step_noise_var.double().numpy()
    L = int(path_cpu.n_steps)
    noisy = np.flatnonzero(nu > 0)
    log(f"path: L = {L}, sigma_0 = {sig[0]:.2f} A, sigma_L = {sig[-1]:.2e} A; noisy steps "
        f"{noisy.min()}..{noisy.max()} ({noisy.size}), deterministic tail {noisy.max() + 1}..{L - 1}; "
        f"step_rot {tuple(path_cpu.step_rot.shape)} aug_identity {path_cpu.step_aug_identity}; "
        f"tilt fields {path_cpu.step_tilt_dir is not None}")

    def pick(target: float, allowed: np.ndarray) -> int:
        return int(allowed[np.argmin(np.abs(np.log(sig[allowed]) - math.log(target)))])

    ks = {
        "early": pick(SIGMA_TARGETS["early"], noisy),
        "middle": pick(SIGMA_TARGETS["middle"], noisy),
        "late": pick(SIGMA_TARGETS["late"], noisy),
    }
    log("shoot indices: " + ", ".join(f"{n} k={k} sigma_k={sig[k]:.2f} A nu_k={nu[k]:.3g}" for n, k in ks.items()))

    # ---------------------------------------------------------------- model, CVs, bias (as the runner builds them)
    configure_exact_runtime(strict=True)  # the cell runs with checkpoint.exact: true
    master_seed = int((campaign.get("study") or {}).get("seed"))
    os.environ["TPS_MASTER_SEED"] = str(master_seed)
    rank_seed = seed_rank(master_seed, 0)
    if args.no_compile:
        campaign.setdefault("system", {})["boltz_compile"] = False
    assert not campaign_has_tempered_rungs(campaign)
    t = time.time()
    torch.cuda.reset_peak_memory_stats()
    kernel, kctx = build_live_kernel_for_backend(
        campaign,
        yaml_path=_resolve_yaml_path(campaign, None),
        device=args.device,
        backend="boltz2",
        n_sde_steps=None,
        multiplicity=1,
        seed=rank_seed,
        score_tempering=False,
        model_id="boltz2",
    )
    log(f"kernel built in {time.time() - t:.0f}s: integrator {kctx.get('integrator')}, n_sde_steps "
        f"{kctx.get('n_sde_steps')}, tempering_direction {kctx.get('tempering_direction')}, sampler "
        f"{json.dumps(kctx.get('sampler_params'))}; compile {campaign['system'].get('boltz_compile')}")
    bias_cfg = resolve_bias_config_from_campaign(campaign)
    fes_cfg = (campaign.get("study") or {}).get("fes") or {}
    cv_fn, leading_ndim, _ = build_oneopes_study_cv_fn(
        campaign, bias_cfg, aux_cvs=(), dump_cvs=parse_dump_cvs(fes_cfg), kernel_context=kctx,
    )
    t = time.time()
    bank = live_bank_from_state_pt(state_pt)
    log(f"live OPES bank in {time.time() - t:.0f}s: {int(bank.n_kernels)} kernels, kbt {float(bank.kbt):.5f}, "
        f"update_until {bank.update_until}, leading_ndim {leading_ndim}")

    device = torch.device(args.device)
    path = path_cpu.to(device)

    def cvs(term: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return cv_fn(term).detach().double().cpu().numpy().reshape(-1)

    def v_kt(cv: np.ndarray) -> float:
        return float(evaluate_bank_kbt(bank, cv[None, :leading_ndim])[0])

    cv_old_recomputed = cvs(path.terminal)
    v_old = v_kt(cv_committed)
    log(f"old terminal CV recomputed {np.round(cv_old_recomputed, 5).tolist()} vs committed "
        f"{np.round(cv_committed, 5).tolist()} (max diff {np.abs(cv_old_recomputed - cv_committed).max():.2e}); "
        f"V_old {v_old:.4f} kT")

    atoms = atom_table()
    n_live = int(atoms["n"])
    ca = np.flatnonzero(atoms["name"] == "CA")
    log(f"{n_live} live atoms (padded to {path.trajectory.shape[2]}), {ca.size} CA atoms")
    old_traj = path_cpu.trajectory[:, 0, :n_live].double().numpy()

    def propose(k: int, rho: float, seed: int) -> tuple[np.ndarray, float, "torch.Tensor"]:
        """One production pCN move from step ``k``; returns the new trajectory (live atoms) and its wall time."""
        rng = random.Random(seed)
        t0 = time.time()
        with torch.no_grad():
            eps = pcn_refresh_suffix(
                rung_base_draws(
                    path,
                    shift=drift_shift_scale(score_scale=score_scale, noise_scale=noise_scale),
                    noise_scale=noise_scale,
                ),
                path.step_noise_var,
                float(rho),
                shoot_index=k,
                rng=rng,
            )
            kw = {"noise_scale": noise_scale, "score_scale": score_scale, "step_eps_override": eps}
            kw.update(af3_replay_for_path(
                kernel, path, k, score_scale=score_scale, noise_scale=noise_scale,
                keep_augmentation=(pcn_cfg is None or pcn_cfg.augmentation == "keep"),
            ))
            if not kw.get("step_aug_override"):
                raise RuntimeError("no stored augmentation replayed; rho = 1 would not reproduce the path")
            suffix = kernel.generate_suffix(path.trajectory[k], start_step=k, **kw)
            cand = _splice_path(path, suffix, k)
            torch.cuda.synchronize()
        dt = time.time() - t0
        new = cand.trajectory[:, 0, :n_live].double().cpu().numpy()
        assert new.shape == old_traj.shape, new.shape
        new_sig = cand.sigmas.double().cpu().numpy()
        if np.abs(new_sig - sig).max() > 1e-6 * sig.max():
            raise RuntimeError("candidate sigma ladder differs from the stored one")
        return new, dt, cand.terminal

    # ---------------------------------------------------------------- 1. sanity: rho = 1 reproduces the stored path
    ks_ = int(args.k_sanity)
    new, dt, term = propose(ks_, 1.0, args.seed)
    d_term = np.abs(new[-1] - old_traj[-1])
    d_path = np.abs(new - old_traj).max(axis=(1, 2))
    san_rmsd = kabsch_rmsd(new[-1][ca], old_traj[-1][ca])
    cv_san = cvs(term)
    log(f"SANITY rho=1 from k={ks_} (sigma {sig[ks_]:.2f} A) in {dt:.1f}s: max |x_L - stored x_L| = "
        f"{d_term.max():.3e} A (mean {d_term.mean():.2e}); CA RMSD {san_rmsd:.3e} A; max over frames "
        f"{d_path.max():.3e} A; first frame > 1e-3 A: "
        f"{int(np.argmax(d_path > 1e-3)) if (d_path > 1e-3).any() else 'none'}; CV {np.round(cv_san, 5).tolist()}")

    # ---------------------------------------------------------------- 2. the proposals
    specs = [
        ("early", ks["early"], rho_cell),
        ("middle", ks["middle"], rho_cell),
        ("late", ks["late"], rho_cell),
        ("middle_rho0", ks["middle"], 0.0),
    ]
    out: dict[str, np.ndarray] = {
        "walker": np.array(args.walker),
        "round": np.array(int(gen.split("_")[1].split("-")[0])),
        "generation": np.array(gen),
        "sigma": sig,
        "noise_var": nu,
        "ca_index": ca,
        "ca_resseq": atoms["resseq"][ca],
        "ca_domain": atoms["domain"][ca],
        "old_ca_traj": old_traj[:, ca].astype(np.float32),
        "old_cv_committed": cv_committed,
        "old_cv_recomputed": cv_old_recomputed,
        "cv_names": np.array(["rmsd_to_apo_nm", "rg_nm", "rmsd_to_holo_nm"]),
        "V_old_kT": np.array(v_old),
        "rho_cell": np.array(rho_cell),
        "rho_controller": np.array(json.dumps(ctrl)),
        "kbt": np.array(float(bank.kbt)),
        "sanity_k": np.array(ks_),
        "sanity_max_abs_dx_terminal_A": np.array(d_term.max()),
        "sanity_ca_rmsd_A": np.array(san_rmsd),
        "sanity_max_abs_dx_per_frame_A": d_path,
        "sanity_cv": cv_san,
        "base_seed": np.array(args.seed),
        "atoms": np.array("CA (coordinates in the model frame, Angstrom; frames carry the per-step SE(3) augmentation)"),
    }
    names, rows = [], []
    for i, (name, k, rho) in enumerate(specs):
        seed = args.seed + 1 + i
        new, dt, term = propose(k, rho, seed)
        cv_new = cvs(term)
        v_new = v_kt(cv_new)
        acc = min(1.0, math.exp(-(v_new - v_old)))
        f_bank = float(bank.compute_acceptance_factor(
            torch.as_tensor(cv_committed[:leading_ndim]), torch.as_tensor(cv_new[:leading_ndim]),
        ))
        rmsd_t = kabsch_rmsd(new[-1][ca], old_traj[-1][ca])
        frames = np.unique(np.concatenate([[0], np.round(np.linspace(k, L, 5)).astype(int)]))
        assert np.abs(new[: k + 1] - old_traj[: k + 1]).max() == 0.0, "prefix changed"
        rmsd_frames = np.array([kabsch_rmsd(new[f][ca], old_traj[f][ca]) for f in range(L + 1)])
        log(f"{name}: k={k} sigma_k={sig[k]:.2f} A rho={rho:.4f} seed={seed} ({dt:.1f}s) | terminal CA RMSD "
            f"old->new {rmsd_t:.2f} A | CV old {np.round(cv_committed[:2], 4).tolist()} new "
            f"{np.round(cv_new, 4).tolist()} | V old {v_old:.3f} new {v_new:.3f} kT | acc {acc:.4f} "
            f"(bank factor {f_bank:.4f})")
        p = f"{name}_"
        out.update({
            p + "k": np.array(k), p + "sigma_k": np.array(sig[k]), p + "rho": np.array(rho), p + "seed": np.array(seed),
            p + "frames": frames,
            p + "old_ca_frames": old_traj[frames][:, ca].astype(np.float32),
            p + "new_ca_frames": new[frames][:, ca].astype(np.float32),
            p + "new_ca_traj": new[:, ca].astype(np.float32),
            p + "ca_rmsd_per_frame_A": rmsd_frames,
            p + "terminal_ca_rmsd_A": np.array(rmsd_t),
            p + "cv_old": cv_committed, p + "cv_new": cv_new,
            p + "V_old_kT": np.array(v_old), p + "V_new_kT": np.array(v_new),
            p + "acceptance": np.array(acc), p + "bank_acceptance_factor": np.array(f_bank),
            p + "wall_s": np.array(dt),
            p + "new_full_terminal": new[-1].astype(np.float32),
        })
        names.append(name)
        rows.append((name, k, sig[k], rho, rmsd_t, cv_committed[0], cv_new[0], cv_committed[1], cv_new[1],
                     v_old, v_new, acc))
    out["proposals"] = np.array(names)
    out["old_full_terminal"] = old_traj[-1].astype(np.float32)  # all live atoms, for ribbon renders
    out["atom_name"], out["atom_resseq"] = atoms["name"], atoms["resseq"]
    peak = torch.cuda.max_memory_allocated() / 2**30
    out["peak_gpu_mem_GiB"] = np.array(peak)
    out["wall_total_s"] = np.array(time.time() - t_start)
    np.savez_compressed(args.out, **out)

    log("table: name | k | sigma_k A | rho | CA RMSD A | rmsd_apo old->new nm | rg old->new nm | V old->new kT | acc")
    for r in rows:
        log(f"  {r[0]:12s} | {r[1]:3d} | {r[2]:8.2f} | {r[3]:.3f} | {r[4]:6.2f} | {r[5]:.3f} -> {r[6]:.3f} | "
            f"{r[7]:.4f} -> {r[8]:.4f} | {r[9]:.3f} -> {r[10]:.3f} | {r[11]:.4f}")
    log(f"wrote {args.out} ({len(out)} keys); peak GPU memory allocated {peak:.2f} GiB; "
        f"wall {time.time() - t_start:.0f}s")
    kernel = kctx = path = None  # free the model before the CPU-side writes
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
