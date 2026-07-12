#!/usr/bin/env python3
"""Render an MP4 of a single Boltz-2 denoising trajectory (noise → holo).

Rolls out one forward diffusion path for MEK1/FZC (MAP2K1 + FZC, 7XLP) via
:class:`~tps_cofolding.backends.boltz.gpu_core.BoltzSamplerCore`, exports each
denoising frame to PDB, aligns frames to the terminal structure (Kabsch), and
stitches PyMOL snapshots into an H.264 movie.

Example::

    pixi run python scripts/render_hero_mek1_boltz_diffusion_movie.py \\
        --output outputs/hero/mek1_fzc_7xlp/viz/boltz_diffusion_32step.mp4 \\
        --device cuda:0
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import numpy as np
import torch

from tps_cofolding.backends.boltz.tps_checkpoint import (
    initial_traj_tensor,
    write_tps_checkpoint_npz,
)
from tps_cofolding.config.yaml_config import load_yaml
from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session
from tps_cofolding.io.boltz_npz_export import coords_centered_for_pdb_export, load_topo
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.openmm.boltz_pdb import boltz_coords_to_pdb_string
from tps_cofolding.utils.random_seeds import seed_all

# Reuse PyMOL/ffmpeg helpers from the chignolin TPS movie script.
from render_chignolin_tps_movie import (
    frames_to_mp4,
    kabsch_superpose_onto_reference,
)

logger = logging.getLogger(__name__)

REPO = repo_root()
DEFAULT_BOLTZ_YAML = REPO / "data/boltz_yamls/hero/mek1_fzc_7xlp.yaml"
DEFAULT_CAMPAIGN = REPO / "data/campaigns/studies/hero_mek1_fzc_7xlp.yaml"
DEFAULT_TOPO = (
    REPO
    / "cache/boltz_prep/hero/boltz_prep_mek1_fzc_7xlp/processed/structures/mek1_fzc_7xlp.npz"
)
ALT_TOPO = REPO / "cache/boltz_prep/hero/mek1_fzc_7xlp/processed/structures/mek1_fzc_7xlp.npz"
DEFAULT_LIGAND_CHAINS = ("B",)
PDB_COORD_LIMIT_ANG = 900.0


def rg_angstrom(coords: np.ndarray) -> float:
    """Mass-unweighted radius of gyration (Å) for ``(N, 3)`` coordinates."""
    fc = np.asarray(coords, dtype=np.float64)
    if fc.ndim != 2 or fc.shape[1] != 3 or fc.shape[0] == 0:
        raise ValueError(f"Expected (N, 3) coordinates, got {fc.shape}")
    com = fc.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((fc - com) ** 2, axis=1)) + 1e-12))


def rescale_coords_to_target_rg(
    coords: np.ndarray,
    *,
    target_rg: float,
    mode: str = "match_final",
) -> tuple[np.ndarray, float, float]:
    """Rescale centered coords so displayed Rg follows *target_rg* (terminal holo).

    Modes
    -----
    match_final:
        Scale each frame to ``target_rg`` (``s = target_rg / Rg_frame``). The noisy
        spaghetti cloud occupies the same visual envelope as the final holo while
        internal geometry sharpens over denoising.
    proportional:
        Scale by ``Rg_frame / target_rg`` so apparent size grows as the physical
        Rg approaches the holo value.
    none:
        No Rg rescaling (only COM removal and PDB-range guard).
    """
    fc = np.asarray(coords, dtype=np.float64)
    fc = fc - fc.mean(axis=0, keepdims=True)
    rg_before = rg_angstrom(fc)
    mode_key = str(mode).strip().lower()
    if mode_key == "none":
        scale = 1.0
    elif mode_key == "proportional":
        scale = rg_before / max(float(target_rg), 1e-12)
    elif mode_key == "match_final":
        scale = float(target_rg) / max(rg_before, 1e-12)
    else:
        raise ValueError(f"Unknown rg rescale mode {mode!r}")
    fc = fc * scale
    rg_after = rg_angstrom(fc)
    return fc.astype(np.float32), rg_before, rg_after


def prepare_coords_for_pdb_export(
    coords: np.ndarray,
    *,
    target_rg: float | None = None,
    rg_mode: str = "match_final",
    pdb_limit: float = PDB_COORD_LIMIT_ANG,
) -> np.ndarray:
    """COM-center, optional Rg rescale, then clamp to PDB ``8.3f`` range if needed."""
    if target_rg is not None and str(rg_mode).strip().lower() != "none":
        fc, _rg_before, _rg_after = rescale_coords_to_target_rg(
            coords,
            target_rg=float(target_rg),
            mode=rg_mode,
        )
        fc64 = np.asarray(fc, dtype=np.float64)
    else:
        fc64 = np.asarray(coords, dtype=np.float64)
        fc64 = fc64 - fc64.mean(axis=0, keepdims=True)

    peak = float(np.max(np.abs(fc64)))
    if peak > pdb_limit:
        fc64 = fc64 * (pdb_limit / peak)
    fc32, _com = coords_centered_for_pdb_export(fc64.astype(np.float32))
    return fc32


def _resolve_topo_npz(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    if DEFAULT_TOPO.is_file():
        return DEFAULT_TOPO
    if ALT_TOPO.is_file():
        return ALT_TOPO
    raise FileNotFoundError(
        f"No MEK1/FZC topology NPZ found at {DEFAULT_TOPO} or {ALT_TOPO}. "
        "Run scripts/prep_hero_mek1_fzc_7xlp.py first."
    )


def rollout_diffusion_trajectory(
    session: object,
    *,
    n_steps: int,
    seed: int | None,
) -> tuple[torch.Tensor, list[float]]:
    """Return ``(traj, sigmas)`` with shape ``(L+1, B, M, 3)`` on the session device."""
    if seed is not None:
        seed_all(int(seed))
    core = session.bundle.core  # type: ignore[attr-defined]
    if core._schedule is None:
        core.build_schedule(int(n_steps))
    logger.info("Rolling out Boltz denoising trajectory (%d steps)...", int(n_steps))
    traj, sigmas = initial_traj_tensor(core, n_steps=int(n_steps))
    logger.info(
        "Trajectory ready: %d frames, sigma range [%.4g, %.4g]",
        int(traj.shape[0]),
        float(sigmas[0]) if sigmas else float("nan"),
        float(sigmas[-1]) if sigmas else float("nan"),
    )
    return traj, sigmas


def export_diffusion_pdbs(
    traj: torch.Tensor,
    topo_npz: Path,
    out_dir: Path,
    *,
    stride: int = 1,
    align_to_final: bool = True,
    rg_mode: str = "match_final",
    ligand_chains: tuple[str, ...] = DEFAULT_LIGAND_CHAINS,
) -> list[Path]:
    """Write one PDB per denoising frame (heavy-atom Boltz topology)."""
    structure, n_struct = load_topo(topo_npz)
    coords = traj[:, 0].detach().cpu().numpy().astype(np.float32)
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(f"Expected traj coords (L, M, 3); got {coords.shape}")

    indices = list(range(0, coords.shape[0], max(1, int(stride))))
    ref_coords: np.ndarray | None = None
    target_rg: float | None = None
    if align_to_final and indices:
        ref_coords = np.asarray(coords[indices[-1], :n_struct], dtype=np.float32)
        ref_aligned = kabsch_superpose_onto_reference(ref_coords, ref_coords)
        target_rg = rg_angstrom(ref_aligned)

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for out_idx, src_idx in enumerate(indices, start=1):
        fc = np.asarray(coords[src_idx, :n_struct], dtype=np.float32)
        if ref_coords is not None:
            fc = kabsch_superpose_onto_reference(fc, ref_coords)
        fc = prepare_coords_for_pdb_export(
            fc,
            target_rg=target_rg,
            rg_mode=rg_mode,
        )
        pdb_body = boltz_coords_to_pdb_string(structure, n_struct, fc)
        out_pdb = out_dir / f"denoise_{out_idx:04d}.pdb"
        out_pdb.write_text(pdb_body)
        written.append(out_pdb)
        if out_idx in {1, len(indices)} or (out_idx % max(1, len(indices) // 4) == 0):
            lig_mask = _ligand_atom_mask(structure, n_struct, ligand_chains)
            rg_all = rg_angstrom(fc)
            rg_lig = rg_angstrom(fc[lig_mask]) if lig_mask.any() else float("nan")
            logger.info(
                "frame %d/%d: Rg_all=%.2f Å Rg_ligand=%.2f Å (target=%.2f Å, mode=%s)",
                out_idx,
                len(indices),
                rg_all,
                rg_lig,
                float(target_rg or 0.0),
                rg_mode,
            )
    return written


def _ligand_atom_mask(
    structure: object,
    n_struct: int,
    ligand_chains: tuple[str, ...],
) -> np.ndarray:
    """Boolean mask over topology atoms belonging to *ligand_chains*."""
    chain_ids = {str(c).strip().upper() for c in ligand_chains}
    mask = np.zeros(int(n_struct), dtype=bool)
    for chain in structure.chains:
        name = chain["name"]
        if isinstance(name, bytes):
            name = name.decode()
        if str(name).strip().upper() not in chain_ids:
            continue
        start = int(chain["atom_idx"])
        end = start + int(chain["atom_num"])
        mask[start:end] = True
    return mask


def _setup_ligand_front_view(
    cmd: object,
    *,
    obj: str,
    lig_sel: str,
    prot_sel: str,
    turn_y_deg: float = -60.0,
    turn_x_deg: float = -15.0,
    ligand_zoom_buffer: float = 6.0,
    pocket_zoom_buffer: float = 2.0,
    pocket_shell_ang: float = 10.0,
) -> tuple[float, ...]:
    """Orient toward the binding pocket so the ligand faces the camera."""
    lig_obj = f"({lig_sel}) and {obj}"
    prot_obj = f"({prot_sel}) and {obj}"
    pocket_sel = f"lig_view or (prot_view within {pocket_shell_ang:.1f} of lig_view)"
    cmd.select("lig_view", lig_obj)
    cmd.select("prot_view", prot_obj)
    cmd.select("pocket_view", pocket_sel)
    cmd.orient("lig_view")
    cmd.zoom("lig_view", float(ligand_zoom_buffer))
    if turn_y_deg:
        cmd.turn("y", float(turn_y_deg))
    if turn_x_deg:
        cmd.turn("x", float(turn_x_deg))
    cmd.zoom("pocket_view", float(pocket_zoom_buffer))
    return cmd.get_view()


def render_protein_ligand_frames(
    pdb_paths: list[Path],
    frames_dir: Path,
    *,
    width: int = 1280,
    height: int = 720,
    ligand_chains: tuple[str, ...] = DEFAULT_LIGAND_CHAINS,
    protein_color: str = "marine",
    rotate_y_deg: float = 0.0,
    camera_mode: str = "ligand_front",
    view_reference: Path | None = None,
) -> list[Path]:
    """Cartoon protein + all-atom ball-and-stick ligand PyMOL snapshots."""
    try:
        from pymol import cmd
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "PyMOL is required. Install with: pixi add pymol-open-source"
        ) from exc

    if not pdb_paths:
        return []

    frames_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    lig_sel = " or ".join(f"chain {c}" for c in ligand_chains)
    prot_sel = f"not ({lig_sel})" if lig_sel else "all"
    ref_pdb = view_reference or pdb_paths[-1]

    saved_view: tuple[float, ...] | None = None
    cmd.reinitialize()
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("depth_cue", 0)
    cmd.bg_color("white")
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("stick_quality", 20)
    cmd.set("sphere_quality", 2)

    if str(camera_mode).strip().lower() in {"ligand_front", "pocket", "front"}:
        cmd.load(str(ref_pdb.resolve()), "view_ref")
        cmd.hide("everything", "view_ref")
        saved_view = _setup_ligand_front_view(
            cmd,
            obj="view_ref",
            lig_sel=lig_sel,
            prot_sel=prot_sel,
        )
        cmd.delete("view_ref")

    for idx, pdb_path in enumerate(pdb_paths, start=1):
        obj = f"frame_{idx:04d}"
        cmd.load(str(pdb_path.resolve()), obj)
        cmd.hide("everything", obj)
        cmd.select("prot_obj", f"({prot_sel}) and {obj}")
        cmd.select("lig_obj", f"({lig_sel}) and {obj}")
        cmd.show("cartoon", "prot_obj")
        cmd.color(protein_color, "prot_obj")
        if lig_sel:
            cmd.show("sticks", "lig_obj")
            cmd.show("spheres", "lig_obj")
            cmd.set("sphere_scale", 0.30, "lig_obj")
            cmd.set("stick_radius", 0.20, "lig_obj")
            cmd.set("stick_ball", "on", "lig_obj")
            cmd.util.cnc("lig_obj")

        if saved_view is None:
            cmd.orient(obj)
            saved_view = cmd.get_view()
        cmd.set_view(saved_view)
        if rotate_y_deg:
            cmd.turn("y", rotate_y_deg * idx)
        out_png = frames_dir / f"frame_{idx:04d}.png"
        cmd.png(str(out_png.resolve()), width=width, height=height, ray=0)
        cmd.delete(obj)
        rendered.append(out_png)
        print(f"[PyMOL] rendered {out_png.name} ({camera_mode})", flush=True)
    return rendered


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output MP4 path",
    )
    parser.add_argument("--device", default="cuda:0", help="Torch device for Boltz rollout")
    parser.add_argument(
        "--campaign-yaml",
        type=Path,
        default=DEFAULT_CAMPAIGN,
        help="Campaign YAML passed to build_boltz_eval_session",
    )
    parser.add_argument(
        "--boltz-yaml",
        type=Path,
        default=DEFAULT_BOLTZ_YAML,
        help="Boltz input YAML for MEK1/FZC",
    )
    parser.add_argument(
        "--topo-npz",
        type=Path,
        default=None,
        help="Boltz processed structure NPZ (default: hero prep cache)",
    )
    parser.add_argument(
        "--n-sde-steps",
        type=int,
        default=32,
        help="Number of Boltz denoising steps (32=hero default, 200=official predict)",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed before rollout")
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Export every Nth denoising frame",
    )
    parser.add_argument("--fps", type=float, default=6.0, help="Output video frame rate")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--rotate-y-deg",
        type=float,
        default=0.0,
        help="Optional camera yaw per frame (degrees); 0 = fixed view",
    )
    parser.add_argument(
        "--ligand-chains",
        default="B",
        help="Comma-separated ligand chain IDs for stick highlight (default: B)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch dir for trajectory NPZ / PDB / PNG (default: <output parent>/diffusion_movie_work)",
    )
    parser.add_argument(
        "--trajectory-npz",
        type=Path,
        default=None,
        help="Reuse an existing diffusion trajectory NPZ instead of rolling out on GPU",
    )
    parser.add_argument(
        "--keep-intermediates",
        action="store_true",
        help="Retain trajectory NPZ, PDBs, and PNG frames after MP4 is written",
    )
    parser.add_argument(
        "--skip-rollout",
        action="store_true",
        help="Only export/render from --trajectory-npz (no GPU session build)",
    )
    parser.add_argument(
        "--skip-render",
        action="store_true",
        help="Stop after PDB export (debug)",
    )
    parser.add_argument(
        "--no-align-to-final",
        action="store_true",
        help="Skip Kabsch alignment of each frame onto the terminal structure",
    )
    parser.add_argument(
        "--rg-rescale-mode",
        choices=("match_final", "proportional", "none"),
        default="match_final",
        help=(
            "Rescale each frame so Rg matches the holo envelope (match_final, default), "
            "grows with physical Rg (proportional), or disable (none)"
        ),
    )
    parser.add_argument(
        "--camera-mode",
        choices=("ligand_front", "whole"),
        default="ligand_front",
        help="PyMOL camera: ligand_front (pocket-facing, default) or whole-structure orient",
    )
    parser.add_argument(
        "--reuse-pdbs",
        action="store_true",
        help="Skip PDB export when work-dir/pdbs already contains denoise_*.pdb",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s  %(message)s",
    )

    out_mp4 = args.output.resolve()
    topo_npz = _resolve_topo_npz(args.topo_npz)
    work_dir = (
        args.work_dir.resolve()
        if args.work_dir is not None
        else out_mp4.parent / "diffusion_movie_work"
    )
    traj_npz = (
        args.trajectory_npz.resolve()
        if args.trajectory_npz is not None
        else work_dir / "boltz_diffusion_traj.npz"
    )
    pdb_dir = work_dir / "pdbs"
    frames_dir = work_dir / "frames"
    ligand_chains = tuple(c.strip() for c in str(args.ligand_chains).split(",") if c.strip())

    existing_pdbs = sorted(pdb_dir.glob("denoise_*.pdb")) if pdb_dir.is_dir() else []
    traj: torch.Tensor | None = None
    if not (args.reuse_pdbs and existing_pdbs):
        if args.trajectory_npz is not None or args.skip_rollout:
            if not traj_npz.is_file():
                raise SystemExit(f"Trajectory NPZ not found: {traj_npz}")
            with np.load(traj_npz) as data:
                arr = np.asarray(data["coords"], dtype=np.float32)
            traj = torch.from_numpy(arr).unsqueeze(1)
            logger.info("Loaded trajectory NPZ %s shape=%s", traj_npz, tuple(traj.shape))
        else:
            campaign = args.campaign_yaml.resolve()
            boltz_yaml = args.boltz_yaml.resolve()
            if not campaign.is_file():
                raise SystemExit(f"Campaign YAML not found: {campaign}")
            if not boltz_yaml.is_file():
                raise SystemExit(f"Boltz YAML not found: {boltz_yaml}")

            prep_out = work_dir / "boltz_session"
            prep_out.mkdir(parents=True, exist_ok=True)
            cfg = load_yaml(campaign)
            cfg = dict(cfg)
            sys_block = dict(cfg.get("system") or {})
            sys_block["diffusion_steps"] = int(args.n_sde_steps)
            cfg["system"] = sys_block
            rollout_block = dict(cfg.get("rollout") or {})
            rollout_block["n_sde_steps"] = int(args.n_sde_steps)
            cfg["rollout"] = rollout_block

            session = build_boltz_eval_session(
                campaign,
                out_dir=prep_out,
                device=str(args.device),
                boltz_yaml_override=boltz_yaml,
                cfg=cfg,
                seed=int(args.seed) if args.seed is not None else None,
            )
            traj, _sigmas = rollout_diffusion_trajectory(
                session,
                n_steps=int(args.n_sde_steps),
                seed=int(args.seed) if args.seed is not None else None,
            )
            traj_npz.parent.mkdir(parents=True, exist_ok=True)
            if write_tps_checkpoint_npz(traj, traj_npz, mc_step=0):
                logger.info("Wrote trajectory NPZ -> %s", traj_npz)

    if args.reuse_pdbs and existing_pdbs:
        pdb_paths = existing_pdbs
        logger.info("Reusing %d PDB(s) from %s", len(pdb_paths), pdb_dir)
    else:
        if traj is None:
            raise SystemExit("Trajectory required for PDB export (omit --reuse-pdbs or provide --trajectory-npz)")
        pdb_paths = export_diffusion_pdbs(
            traj,
            topo_npz,
            pdb_dir,
            stride=int(args.stride),
            align_to_final=not args.no_align_to_final,
            rg_mode=str(args.rg_rescale_mode),
            ligand_chains=ligand_chains,
        )
        logger.info(
            "Exported %d PDB(s) -> %s (align_to_final=%s)",
            len(pdb_paths),
            pdb_dir,
            not args.no_align_to_final,
        )
    if args.skip_render:
        return 0

    render_protein_ligand_frames(
        pdb_paths,
        frames_dir,
        width=int(args.width),
        height=int(args.height),
        ligand_chains=ligand_chains,
        rotate_y_deg=float(args.rotate_y_deg),
        camera_mode=str(args.camera_mode),
        view_reference=pdb_paths[-1] if pdb_paths else None,
    )
    frames_to_mp4(frames_dir, out_mp4, fps=float(args.fps))
    logger.info("Wrote %s", out_mp4)

    if not args.keep_intermediates:
        for sub in (frames_dir, pdb_dir):
            if sub.is_dir():
                for child in sub.iterdir():
                    child.unlink(missing_ok=True)
                sub.rmdir()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
