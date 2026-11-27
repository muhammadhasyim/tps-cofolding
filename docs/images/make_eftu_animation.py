#!/usr/bin/env python
"""The animation at the top of the README: EF-Tu sampled by Composite Explore, round by round.

The cell is the ladder cell of the paper's first figure (``figure1.tsv``: target ``eftu_cryptic``, method
``composite_explore``): score-tempered replica exchange over 119 replicas, each with its own OPES Explore bias on the
plane of pocket RMSD and radius of gyration. The animation follows a few replicas, from the untempered one
(score scale gamma = 1, the model) to the hottest.

Left: the landscape of the model along the pocket RMSD, ``F_theta`` (grey, fixed), and for every shown replica
``F_theta + V_t``, its bias at round ``t`` added to the landscape, with the walkers it holds at that round as dots.
``F_theta`` is the marginal of the weighted samples of the cell's untempered replica (the landscape cell file of
the paper). The bias of a replica lives on the plane; it is carried to the profile as
``V_t(x) = -ln sum_y p(y | x) exp(-V_t(x, y))`` (in kT) with ``p(y | x)`` from the same landscape, so that
``F_theta + V_t`` is the profile of the biased distribution. ``V_t`` is shifted by the barrier of the bias, so it is
zero where nothing has been deposited. The profiles are drawn with a Gaussian of 0.25 angstrom along the pocket
RMSD (display only).

The bias of each replica at each round is rebuilt by replaying the deposit journal of the run through the bank's own
update, from an empty copy of the replica's bank in the restart state, as
:func:`tps_cofolding.reweighting.epoch_mbar.replay_journal` does, with one addition for a ladder: after an accepted
exchange the live bank skipped the next update of the adaptive kernel width of the swapped walker, and the replay
takes these exchanges from the restart state. The replay checks every journal row against the bias the walker
recorded, and the final replayed bank is compared with the stored one on the grid of the figure; the script stops if
either differs beyond round-off.

Right: one structure per shown replica, the walker the replica holds at each structure dump (every 250 rounds from
round 1,250; walker 0 of the untempered replica, whose 30 walkers are all drawn as dots), ringed on the left at its
pocket RMSD, superposed on domains II and III (residues 211-403). Domains II and III in green, domain I (the part that
moves) in the replica's colour, the pocket residues of the pocket RMSD in gold, and a grey ghost of domain I of the
apo crystal (1EXM, the reference of the pocket RMSD). The structures are drawn with PyMOL in the paper's structure
style; camera, lights and framing are the same in every frame.

    python docs/images/make_eftu_animation.py --runs RUNS --analysis ANALYSIS [--data DATA]

needs, below ``RUNS``, the run folder of the cell with ``checkpoints/<LATEST>/rank_000/{deposit_journal.jsonl,
state.pt}`` and ``checkpoints/step_*/structures/all_walkers.npz``; below ``ANALYSIS``, the landscape cell file
``landscape_cells/cryptic__composite_explore.npz``; below ``DATA`` (default ``reproduce/data``), the apo reference
``bm_targets/pilot/cryptic_apo_native_x1.npz`` and the topology ``boltz_prep/pilot/boltz_prep_eftu_cryptic``. Writes
``eftu_composite_explore.gif`` and ``.png`` (its last frame) next to this script. The rebuilt numbers are cached in
``figure1/eftu_animation.npz`` below ``ANALYSIS`` and the structure renders in ``figure1/eftu_animation_tiles/``.
Needs open-source PyMOL, matplotlib with a LaTeX installation (labels go through ``text.usetex``) and Pillow.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECKOUT = HERE.parents[1]
for _p in (CHECKOUT / "src", CHECKOUT / "reproduce" / "paper_analysis"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from tps_cofolding_paper.figure1.driver import figure1, marginal  # noqa: E402
from tps_cofolding_paper.settings import MissingPaperData, PaperPaths, add_root_options  # noqa: E402

#: replicas shown, from the untempered one to the hottest of the 119
REPLICAS = (0, 39, 79, 118)
#: domain I of EF-Tu (the G domain, the part that moves) and the rigid core the structures are superposed on
DOMAIN_I = (1, 210)
CORE = (211, 403)
#: rounds of the frames: every 50 rounds
FRAME_STRIDE = 50
#: width (in bins of the grid) of the Gaussian the profiles are drawn with
DISPLAY_SMOOTH = 2.0
#: the colours of the replicas, along gamma from the untempered replica to the hottest
REPLICA_MAP = ("#2b4c7e", "#6a4c93", "#a8457f", "#d4566a")
GREY = "#9aa0a6"
INK = "#26332a"
MUTED = "#6b7280"

#: The paper's structure style ("perfect_viz"): soft shading, a thin ink outline, smooth loops, and its palette.
PERFECT_LOOK = {"ambient": 0.55, "direct": 0.45, "specular": 0.12, "reflect": 0.45, "light_count": 2,
                "ray_trace_gain": 0.08, "cartoon_fancy_helices": 1, "cartoon_smooth_loops": 1,
                "cartoon_discrete_colors": 1, "cartoon_loop_radius": 0.23, "cartoon_oval_length": 1.1,
                "cartoon_rect_length": 1.5}
#: the base of that style: orthoscopic camera, outlines, no fog, no depth cue, no shadows, transparent background
RAY_BASE = {"ray_opaque_background": 0, "orthoscopic": 1, "field_of_view": 20.0, "antialias": 2, "ray_shadows": 0,
            "depth_cue": 0, "ray_trace_fog": 0, "cartoon_highlight_color": -1, "ray_trace_mode": 1}
PALETTE = {"sage": "#779e7c", "gold": "#ddb53b", "slate": "#426595", "ghost": "#d5dcd7", "ghost_ink": "#a9b3ad",
           "ink": INK}


# ------------------------------------------------------------------------------------------------ the inputs
def _cell(paths: PaperPaths):
    spec = figure1(paths.reproduce)
    cell = spec.target.cell(spec.ladder_cell)
    return spec, cell, paths.run_dir(cell.archived_run), paths.indexed(cell.campaign)


def _data_file(paths: PaperPaths, rel: str) -> Path:
    """A path of a campaign (relative to the checkout) with ``reproduce/data/`` moved to the data root."""
    rel = str(rel)
    prefix = "reproduce/data/"
    return Path(paths.data) / rel[len(prefix):] if rel.startswith(prefix) else paths.indexed(rel)


def _generation(run_dir: Path) -> Path:
    ck = run_dir / "checkpoints"
    latest = ck / "LATEST"
    if not latest.is_file():
        raise MissingPaperData(f"{latest} is missing")
    return ck / latest.read_text().strip()


_REPLICA_RE = re.compile(r'"replica_idx":\s*(\d+)')


def _journal_records(path: Path, replicas: tuple[int, ...]):
    """The raw deposit rows of the given replicas, in journal order (rows of other replicas skipped unparsed)."""
    from tps_cofolding.io.journal import records_from_payload

    keep = {int(r) for r in replicas}
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            m = _REPLICA_RE.search(line)
            if m is not None and int(m.group(1)) in keep:
                rows.append(json.loads(line))
    return records_from_payload(rows)


def _restart_state(state_pt: Path, replicas: tuple[int, ...]):
    """From the restart state: the OPES bank of every given replica (one bank per replica: per-group biases), and
    per replica the accepted exchanges, ``round -> walkers of the replica whose path was swapped in that round``."""
    import torch

    from tps_cofolding.enhanced.opes.bias import TorchOPESBias
    from tps_cofolding.io.checkpoint.bias_graph import group_of_replica_from_bias_graph, restore_bias_graph_checkpoint
    from tps_cofolding.io.checkpoint.payload import load_bias_graph_from_checkpoint_payload

    payload = torch.load(state_pt, map_location="cpu", weights_only=True, mmap=True)
    graph, _, group_of_slot = load_bias_graph_from_checkpoint_payload(payload)
    events = [e for e in payload.get("event_stats", []) if e.get("move") == "exchange" and e.get("accepted")]
    del payload
    built = restore_bias_graph_checkpoint(graph, device="cpu")
    sharing = group_of_replica_from_bias_graph(graph)
    banks = {}
    for g in replicas:
        slot = next(s for s, gid in sharing.items() if gid == int(g))
        current, seen = graph.replica_slots[slot].get("explore"), set()
        while current is not None and str(current) not in seen:
            current = str(current)
            seen.add(current)
            if isinstance(built[current], TorchOPESBias):
                banks[int(g)] = built[current]
                break
            record = graph.nodes.get(current)
            current = None if record is None else record.inner_id
        if int(g) not in banks:
            raise RuntimeError(f"no OPES bank for replica {g} in {state_pt}")
    # slots are laid out group-major, so a slot's walker within its replica is its offset from the group's first slot
    first = {}
    for slot, g in enumerate(group_of_slot):
        first.setdefault(int(g), slot)
    swaps: dict[int, dict[int, list[int]]] = {int(g): {} for g in replicas}
    for e in events:
        for slot in e["replica_pair"]:
            g = int(group_of_slot[int(slot)])
            if g in swaps:
                swaps[g].setdefault(int(e["step"]), []).append(int(slot) - first[g])
    return banks, swaps


def _replay(records, template, swaps: dict[int, list[int]], snapshot_steps, *, lag: int):
    """:func:`tps_cofolding.reweighting.epoch_mbar.replay_journal` with the exchanges of a ladder.

    An accepted exchange gives a walker a new path, and the live run then told the replica's bank to skip that
    walker's next Welford increment of the adaptive kernel width (``notify_walker_discontinuity``). The journal does
    not record this, so the replay takes it from the exchanges of the restart state: an exchange of round ``s``
    reaches the deposit of round ``s + lag`` (``lag = 1`` when deposits are made inline, before the exchange sweep of
    their round). Every journal row is checked against the bias its walker recorded, as in ``replay_journal``.
    Returns ``(snapshots, final bank, rows checked, largest |V_replay - V_recorded| in kT)``.
    """
    import torch

    from tps_cofolding.reweighting.epoch_mbar import fresh_bank_like

    bank = fresh_bank_like(template)
    kbt = float(bank.kbt)
    by_step: dict[int, list[int]] = {}
    for i, rec in enumerate(records):
        by_step.setdefault(int(rec.mc_step), []).append(i)
    wanted = {int(t) for t in snapshot_steps}
    snaps, max_err, n_checked = {}, 0.0, 0
    for step in sorted(by_step):
        for w in swaps.get(step - lag, ()):
            bank.notify_walker_discontinuity(w)
        idx = by_step[step]
        cv = torch.as_tensor([records[i].cv for i in idx], dtype=bank.dtype, device=bank.device)
        if step in wanted:
            snaps[step] = bank.snapshot()
        replayed = (bank.batch_evaluate(cv) / kbt).detach().cpu().numpy()
        recorded = np.asarray([records[i].explore_bias_kbt for i in idx], dtype=np.float64)
        max_err = max(max_err, float(np.max(np.abs(replayed - recorded))))
        n_checked += len(idx)
        heights = [records[i].height_scale_live for i in idx]
        scales = None if all(h is None or float(h) == 1.0 for h in heights) else torch.as_tensor(
            [1.0 if h is None else float(h) for h in heights], dtype=bank.dtype, device=bank.device)
        bank.update_batch(cv, step, height_scales=scales, walker_ids=[int(records[i].walker_idx) for i in idx])
    return snaps, bank, n_checked, max_err


class Topology:
    """Atom names, residue names and numbers of the live atoms, from the Boltz topology of the target."""

    def __init__(self, npz: Path):
        z = np.load(npz, allow_pickle=True)
        atoms, residues = z["atoms"], z["residues"]
        n = len(atoms)
        self.name = np.asarray(atoms["name"]).astype(str)
        self.resnum = np.zeros(n, dtype=int)
        self.resname = np.empty(n, dtype=object)
        for r in residues:
            sl = slice(int(r["atom_idx"]), int(r["atom_idx"]) + int(r["atom_num"]))
            self.resnum[sl] = int(r["res_idx"]) + 1
            self.resname[sl] = str(r["name"])
        self.n = n
        self.ca = np.flatnonzero(self.name == "CA")

    def ca_in(self, ranges) -> np.ndarray:
        r = self.resnum[self.ca]
        keep = np.zeros(len(self.ca), dtype=bool)
        for lo, hi in ranges:
            keep |= (r >= lo) & (r <= hi)
        return self.ca[keep]


def _kabsch(mob: np.ndarray, ref: np.ndarray):
    pc, qc = mob.mean(0), ref.mean(0)
    u, _, vt = np.linalg.svd((mob - pc).T @ (ref - qc))
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, d]) @ vt, pc, qc


def _onto(x: np.ndarray, ref: np.ndarray, idx: np.ndarray) -> np.ndarray:
    rot, pc, qc = _kabsch(x[idx], ref[idx])
    return (x - pc) @ rot + qc


def compute(paths: PaperPaths, replicas: tuple[int, ...] = REPLICAS) -> dict[str, np.ndarray]:
    """The numbers the animation draws (see the module notes)."""
    from tps_cofolding.analysis.cell import read_campaign
    from tps_cofolding.reweighting.epoch_mbar import evaluate_bank_kbt

    spec, cell, run_dir, campaign_path = _cell(paths)
    campaign = read_campaign(campaign_path)
    gen = _generation(run_dir)
    journal, state = gen / "rank_000" / "deposit_journal.jsonl", gen / "rank_000" / "state.pt"
    for f in (journal, state):
        if not f.is_file():
            raise MissingPaperData(f"{f} is missing")

    # -- the landscape of the model on the grid of the figure, from the untempered replica's weighted samples
    with np.load(paths.cell_file(cell.stored_target, cell.stored_method), allow_pickle=False) as z:
        cv, lw = z["cv"].astype(float), z["lw"].astype(float)
    w = np.exp(lw - lw.max())
    gx, gy = spec.grid_x, spec.grid_y
    p2 = np.histogram2d(cv[:, 1], cv[:, 0], bins=[gy, gx], weights=w)[0]
    p2 /= p2.sum()
    with np.errstate(divide="ignore"):
        f2 = -np.log(p2)
    f2 -= f2[np.isfinite(f2)].min()
    f1 = marginal(f2)
    cond = p2 / np.where(p2.sum(0) > 0, p2.sum(0), 1.0)  # p(y | x), column by column

    # -- the bias of every replica, replayed from the journal
    records = _journal_records(journal, replicas)
    last = max(int(r.mc_step) for r in records)
    rounds = np.arange(FRAME_STRIDE, last + 1, FRAME_STRIDE)
    rounds = np.unique(np.r_[1, rounds, last])
    banks, swaps = _restart_state(state, replicas)
    lag = 1 if str(campaign["study"].get("deposit_timing", "inline")) == "inline" else 0
    xx, yy = np.meshgrid(0.5 * (gx[1:] + gx[:-1]), 0.5 * (gy[1:] + gy[:-1]))
    centres = np.column_stack([xx.ravel(), yy.ravel()])
    nx, ny = len(gx) - 1, len(gy) - 1
    out: dict[str, np.ndarray] = {"gx": gx, "gy": gy, "f": f1, "rounds": rounds, "replicas": np.array(replicas)}
    ladder = campaign["replicas"]["configs"]
    out["gamma"] = np.array([float(ladder[g].get("score_scale", 1.0)) for g in replicas])
    checks = {}
    for g in replicas:
        rr = [r for r in records if int(r.replica_idx) == int(g)]
        live = banks[int(g)]
        snaps, final, n_checked, row_err = _replay(rr, live, swaps[int(g)], rounds.tolist(), lag=lag)
        barrier = float(live.barrier) / float(live.kbt)
        v1 = np.full((len(rounds), nx), np.nan)
        for k, t in enumerate(rounds):
            bank = snaps.get(int(t), final)
            v2 = evaluate_bank_kbt(bank, centres).reshape(ny, nx)
            with np.errstate(divide="ignore", invalid="ignore"):
                v1[k] = -np.log(np.sum(cond * np.exp(-v2), axis=0)) + barrier
        v1[:, p2.sum(0) <= 0] = np.nan
        final_err = float(np.max(np.abs(evaluate_bank_kbt(final, centres) - evaluate_bank_kbt(live, centres))))
        checks[int(g)] = {"rows": n_checked, "row_max_err_kbt": row_err,
                          "final_vs_stored_max_kbt": final_err, "kernels": int(live.n_kernels)}
        if row_err > 1e-6 or final_err > 1e-6:
            raise RuntimeError(f"the replayed bias of replica {g} differs from the run: {checks[int(g)]}")
        out[f"v_{g}"] = v1
        # walkers of the replica at every frame round: the CVs of the rows of that round
        by_round: dict[int, list] = {}
        for r in rr:
            by_round.setdefault(int(r.mc_step), []).append((int(r.walker_idx), float(r.cv[0])))
        n_w = max(len(v) for v in by_round.values())
        wx = np.full((len(rounds), n_w), np.nan)
        for k, t in enumerate(rounds):
            for wi, xv in by_round.get(int(t), []):
                wx[k, wi] = xv
        out[f"walkers_{g}"] = wx
        print(f"replica {g}: gamma {out['gamma'][list(replicas).index(g)]:.3f}, {checks[int(g)]}", flush=True)

    structures = dump_structures(paths, campaign, run_dir, replicas, records, swaps)
    structure_checks = json.loads(str(structures.pop("checks")))
    out.update(structures)
    out["checks"] = np.array(json.dumps({**{str(k): v for k, v in checks.items()}, **structure_checks}))
    return out


def dump_structures(paths: PaperPaths, campaign: dict, run_dir: Path, replicas, records, swaps) -> dict:
    """The structure walker 0 of each replica held at every dump, superposed on the core of the apo crystal, with
    its pocket RMSD recomputed as the run defines it. Check: a dump of round ``s`` holds the paths after the exchange
    sweep of that round, and the journal row of round ``s`` the CV after its local move, so the two agree whenever the
    walker took part in no accepted exchange in round ``s``."""
    ref = campaign["study"]["reference_states"]["apo"]
    apo = np.load(_data_file(paths, ref["native_x1_npz"]))["x1"][0].astype(float)
    name = Path(campaign["system"]["boltz_yaml"]).stem
    topo = Topology(_data_file(paths, campaign["system"]["boltz_prep_dir"]) / f"boltz_prep_{name}" / "processed"
                    / "structures" / f"{name}.npz")
    align = topo.ca_in(ref["align_residues"])
    measure = topo.ca_in(ref["measure_residues"])
    core = topo.ca_in([CORE])
    dumps = sorted(run_dir.glob("checkpoints/step_*/structures/all_walkers.npz"))
    if not dumps:
        raise MissingPaperData(f"{run_dir} holds no structure dumps")
    steps, xyz, rmsd = [], [], []
    rec_cv = {(int(r.mc_step), int(r.replica_idx), int(r.walker_idx)): float(r.cv[0]) for r in records}
    cv_err = []
    for f in dumps:
        with np.load(f) as z:
            c, rep, wk, st = z["coords"][:, :topo.n], z["replica_idx"], z["walker_idx"], int(z["mc_step"][0])
        steps.append(st)
        frame, frame_r = [], []
        for g in replicas:
            i = int(np.flatnonzero((rep == g) & (wk == 0))[0])
            x = c[i].astype(float)
            a = _onto(x, apo, align)
            r_ = float(np.sqrt(((a[measure] - apo[measure]) ** 2).sum(1).mean())) / 10.0
            frame.append(_onto(x, apo, core).astype(np.float32))
            frame_r.append(r_)
            key = (st, int(g), 0)
            if key in rec_cv and 0 not in swaps[int(g)].get(st, ()):
                cv_err.append(abs(rec_cv[key] - r_))
        xyz.append(frame)
        rmsd.append(frame_r)
    worst = max(cv_err) if cv_err else None
    print(f"structures: {len(steps)} dumps, rounds {steps[0]}-{steps[-1]}; pocket RMSD recomputed from the "
          f"structures against the journal, max |d| {worst} nm over {len(cv_err)} unswapped rows", flush=True)
    # the run measured on its own float32 tensors; the dumped coordinates agree to a few thousandths of an angstrom
    if worst is None or worst > 2e-3:
        raise RuntimeError(f"the pocket RMSD of the dumped structures does not match the journal: {worst}")
    return {"dump_steps": np.array(steps), "xyz": np.array(xyz), "dump_rmsd": np.array(rmsd), "apo": apo,
            "resnum": topo.resnum, "atom_name": topo.name, "resname": topo.resname.astype(str),
            "measure_resi": np.unique(topo.resnum[measure]),
            "checks": np.array(json.dumps({"structure_cv_max_err_nm": worst, "structure_cv_rows": len(cv_err)}))}


# ------------------------------------------------------------------------------------------ the structures
def _write_pdb(path: Path, xyz: np.ndarray, d: dict) -> None:
    lines = []
    for i, (p, n, rn, rs) in enumerate(zip(xyz, d["atom_name"], d["resname"], d["resnum"]), start=1):
        nm = n if len(n) == 4 else f" {n:<3s}"
        lines.append(f"ATOM  {i:5d} {nm} {rn:>3s} A{int(rs):4d}    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00"
                     f"          {n[0]:>2s}")
    path.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")


class Renderer:
    """PyMOL tiles of the structures, one camera for all of them."""

    def __init__(self, d: dict, folder: Path, size: tuple[int, int]):
        import pymol

        pymol.finish_launching(["pymol", "-qc"])
        from pymol import cmd

        self.cmd, self.d, self.folder, self.size = cmd, d, folder, size
        folder.mkdir(parents=True, exist_ok=True)
        self.pocket = "resi " + "+".join(str(int(r)) for r in d["measure_resi"])
        self.dom1 = f"resi {DOMAIN_I[0]}-{DOMAIN_I[1]}"
        self.apo_pdb = folder / "apo.pdb"
        _write_pdb(self.apo_pdb, d["apo"], d)
        self.view = self._camera()

    def _reset(self) -> None:
        cmd = self.cmd
        cmd.reinitialize()
        cmd.bg_color("white")
        for k, v in {**RAY_BASE, **PERFECT_LOOK}.items():
            cmd.set(k, v)
        for n, col in {**PALETTE, **{f"rep{j}": c for j, c in enumerate(REPLICA_MAP)}}.items():
            cmd.set_color(n, [int(col[i:i + 2], 16) / 255 for i in (1, 3, 5)])

    def _camera(self):
        """Principal axes of the apo crystal, turned so the swing of domain I runs left to right in the screen
        plane, zoomed to hold every structure of the animation."""
        cmd, d = self.cmd, self.d
        self._reset()
        cmd.load(str(self.apo_pdb), "m0")
        cmd.orient("m0")
        xyz = d["xyz"].reshape(-1, *d["xyz"].shape[2:])
        dom = (d["resnum"] >= DOMAIN_I[0]) & (d["resnum"] <= DOMAIN_I[1]) & (d["atom_name"] == "CA")
        swing = np.linalg.norm(xyz[:, dom].mean(1) - d["apo"][dom].mean(0), axis=1)
        far = int(np.argmax(swing))
        a, b = d["apo"][dom].mean(0), xyz[far][dom].mean(0)
        for axis, sign in (("y", 1.0), ("z", -1.0)):
            m = np.asarray(cmd.get_view())[:9].reshape(3, 3)
            v = (b - a) @ m
            cmd.turn(axis, sign * np.degrees(np.arctan2(v[2], v[0]) if axis == "y" else np.arctan2(v[1], v[0])))
        # zoom on the apo crystal and every shown structure at once: their CA traces as the states of one object
        ca = d["atom_name"] == "CA"
        sub = {k: d[k][ca] for k in ("atom_name", "resname", "resnum")}
        trace = self.folder / "traces.pdb"
        with trace.open("w", encoding="utf-8") as fh:
            for m, x in enumerate(xyz, start=1):
                part = self.folder / "trace_part.pdb"
                _write_pdb(part, x[ca], sub)
                fh.write(f"MODEL {m:8d}\n" + part.read_text(encoding="utf-8").replace("END\n", "") + "ENDMDL\n")
            part.unlink()
        cmd.load(str(trace), "traces")
        cmd.zoom("m0 or traces", 2.0, state=0, complete=1)
        view = cmd.get_view()
        cmd.delete("traces")
        trace.unlink()
        return view

    def _layers(self, stem: str, items: list[tuple[str, str, str]]) -> Path:
        """Ray-trace each layer (selection, colour, outline ink, alpha) and stack them on white."""
        from PIL import Image

        cmd = self.cmd
        w, h = self.size
        base = Image.new("RGBA", (w, h), (255, 255, 255, 255))
        for k, (sel, colours, ink, alpha) in enumerate(items):
            cmd.hide("everything")
            cmd.show("cartoon", sel)
            for s, c in colours:
                cmd.color(c, s)
            cmd.set("ray_trace_color", ink)
            cmd.set_view(self.view)
            png = self.folder / f"{stem}_layer{k}.png"
            cmd.png(str(png), width=w, height=h, ray=1)
            layer = np.asarray(Image.open(png).convert("RGBA")).astype(float)
            layer[..., 3] *= alpha
            base = Image.alpha_composite(base, Image.fromarray(layer.astype(np.uint8)))
            png.unlink()
        out = self.folder / f"{stem}.png"
        base.convert("RGB").save(out)
        return out

    def tile(self, step_index: int, j: int) -> Path:
        out = self.folder / f"s{int(self.d['dump_steps'][step_index]):05d}_r{int(self.d['replicas'][j]):03d}.png"
        if out.is_file():
            return out
        cmd = self.cmd
        self._reset()
        cmd.load(str(self.apo_pdb), "m0")
        pdb = self.folder / "cur.pdb"
        _write_pdb(pdb, self.d["xyz"][step_index, j], self.d)
        cmd.load(str(pdb), "cur")
        cmd.dss("m0")
        cmd.dss("cur")
        return self._layers(out.stem, [
            (f"m0 and {self.dom1}", [("all", "ghost")], "ghost_ink", 0.85),
            ("cur", [("cur", "sage"), (f"cur and {self.dom1}", f"rep{j}"), (f"cur and {self.pocket}", "gold")],
             "ink", 1.0),
        ])

    def render_all(self) -> None:
        """Every tile, then the common crop: the box of all drawn pixels over all tiles, padded (the camera is the
        same for all of them, so one crop keeps them aligned)."""
        from PIL import Image

        paths = [self.apo_tile()] + [self.tile(s, j) for s in range(len(self.d["dump_steps"]))
                                     for j in range(len(self.d["replicas"]))]
        lo, hi = np.array([10 ** 9, 10 ** 9]), np.array([0, 0])
        for p in paths:
            a = np.asarray(Image.open(p).convert("L")) < 250
            ys, xs = np.nonzero(a)
            lo = np.minimum(lo, [xs.min(), ys.min()])
            hi = np.maximum(hi, [xs.max(), ys.max()])
        pad = 8
        w, h = self.size
        self.box = (max(0, int(lo[0]) - pad), max(0, int(lo[1]) - pad), min(w, int(hi[0]) + pad + 1),
                    min(h, int(hi[1]) + pad + 1))

    def image(self, path: Path) -> np.ndarray:
        from PIL import Image

        return np.asarray(Image.open(path).convert("RGB").crop(self.box))

    def apo_tile(self) -> Path:
        out = self.folder / "apo_only.png"
        if out.is_file():
            return out
        self._reset()
        self.cmd.load(str(self.apo_pdb), "m0")
        self.cmd.dss("m0")
        return self._layers(out.stem, [("m0", [("all", "ghost")], "ghost_ink", 0.85)])


# ------------------------------------------------------------------------------------------------ the frames
def _fmt(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


class Frames:
    W, H, DPI = 900, 540, 100

    def __init__(self, d: dict, tiles: Renderer):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 13,
                             "text.latex.preamble": r"\usepackage{amsmath}"})
        self.plt, self.d, self.tiles = plt, d, tiles
        self.x = 10.0 * 0.5 * (d["gx"][1:] + d["gx"][:-1])
        self.reps = [int(r) for r in d["replicas"]]
        self.cols = list(REPLICA_MAP)
        # display only: the curves are drawn with a Gaussian of DISPLAY_SMOOTH bins (0.125 A each) along the pocket RMSD
        fin = np.isfinite(d["f"])
        self.f = _smooth(np.where(fin, d["f"], np.nan))
        self.y = {g: np.stack([_smooth(np.where(fin, d["f"] + np.nan_to_num(v, nan=0.0), np.nan)) for v in d[f"v_{g}"]])
                  for g in self.reps}
        self.xmax = float(np.ceil(self.x[fin].max() + 0.5))
        top = max(np.nanmax(self.y[g]) for g in self.reps)
        self.ymax = float(np.ceil((top + 2.0) / 5.0) * 5.0)

    def draw(self, k: int, path: Path) -> None:
        plt, d = self.plt, self.d
        t = int(d["rounds"][k])
        fig = plt.figure(figsize=(self.W / self.DPI, self.H / self.DPI), dpi=self.DPI)
        fig.patch.set_facecolor("white")
        fig.text(0.035, 0.945, r"\textbf{EF-Tu, Composite Explore}", fontsize=15, color=INK, va="center")
        fig.text(0.035, 0.885, r"one OPES Explore bias per replica of the score-tempering ladder", fontsize=11.5,
                 color=MUTED, va="center")
        fig.text(0.965, 0.945, rf"round {_fmt(t)}", fontsize=15, color=INK, ha="right", va="center")
        # the round bar
        bar = fig.add_axes([0.755, 0.895, 0.21, 0.012])
        bar.barh(0, t / float(d["rounds"][-1]), color=INK, height=1.0)
        bar.barh(0, 1.0, color="#e5e7eb", height=1.0, zorder=0)
        bar.set_xlim(0, 1)
        bar.axis("off")

        steps = d["dump_steps"]
        si = int(np.searchsorted(steps, t, side="right") - 1)
        ax = fig.add_axes([0.075, 0.13, 0.385, 0.62])
        f = self.f
        for j, g in reversed(list(enumerate(self.reps))):
            y = self.y[g][k]
            ok = np.isfinite(y)
            ax.plot(self.x, y, color=self.cols[j], lw=2.0, zorder=3 + j)
            wx = d[f"walkers_{g}"][k]
            wx = wx[np.isfinite(wx)] * 10.0
            if wx.size:
                ax.scatter(wx, np.interp(wx, self.x[ok], y[ok]), s=22, color=self.cols[j], edgecolor="white", lw=0.6,
                           zorder=10 + j)
            if si >= 0:  # the structure shown on the right, at its pocket RMSD
                xs = 10.0 * float(d["dump_rmsd"][si, j])
                ax.scatter([xs], [np.interp(xs, self.x[ok], y[ok])], s=110, facecolor="none", edgecolor=self.cols[j],
                           lw=1.8, zorder=20)
        ax.plot(self.x, f, color=GREY, lw=2.6, zorder=2)
        # the bias only adds (V_t >= 0), so the space under the grey curve stays free for its label
        xl = 0.62 * self.xmax
        ax.text(xl, float(np.interp(xl, self.x[np.isfinite(f)], f[np.isfinite(f)])) - 1.2, r"$F_\theta$", color=GREY,
                fontsize=15, ha="center", va="top")
        ax.set_xlim(0, self.xmax)
        ax.set_ylim(0, self.ymax)
        ax.set_xlabel(r"pocket RMSD (\AA)", fontsize=13)
        ax.set_ylabel(r"$F_\theta + V_t$", fontsize=13)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=11.5)
        # the replicas, one row above the axes
        lx = 0.075
        for j, g in enumerate(self.reps):
            lab = r"$\gamma = 1$" if j == 0 else rf"${float(d['gamma'][j]):.2f}$"
            fig.lines.append(plt.Line2D([lx, lx + 0.022], [0.805, 0.805], color=self.cols[j], lw=2.6,
                                        transform=fig.transFigure))
            fig.text(lx + 0.028, 0.805, lab, color=self.cols[j], fontsize=12, va="center")
            lx += 0.028 + (0.065 if j == 0 else 0.052)

        # the structures: a 2 x 2 grid of tiles, each with its replica and pocket RMSD above it
        bw, bh = self.tiles.box[2] - self.tiles.box[0], self.tiles.box[3] - self.tiles.box[1]
        x0, tw, gap = 0.49, 0.245, 0.01
        th = tw * self.W * bh / bw / self.H
        for j, g in enumerate(self.reps):
            cx, cy = x0 + (j % 2) * (tw + gap), (0.115 if j // 2 else 0.47)
            ta = fig.add_axes([cx, cy, tw, th])
            ta.axis("off")
            png = self.tiles.tile(si, j) if si >= 0 else self.tiles.apo_tile()
            ta.imshow(self.tiles.image(png), interpolation="lanczos", aspect="auto")
            gam = float(d["gamma"][j])
            lab = r"$\gamma = 1$ (the model)" if j == 0 else rf"$\gamma = {gam:.2f}$"
            fig.text(cx + 0.01, cy + th + 0.012, lab, color=self.cols[j], fontsize=13, va="bottom")
            if si >= 0:
                fig.text(cx + tw - 0.01, cy + th + 0.012, rf"{10 * float(d['dump_rmsd'][si, j]):.1f} \AA",
                         color=MUTED, fontsize=11.5, va="bottom", ha="right")
        if si >= 0:
            notes = (rf"structures of round {_fmt(int(steps[si]))} and their pocket RMSD",
                     r"grey: domain I of the apo crystal\quad gold: pocket")
        else:
            notes = (r"grey: the apo crystal", rf"structures are stored from round {_fmt(int(steps[0]))}")
        for y, note in zip((0.068, 0.03), notes):
            fig.text(x0 + tw + gap / 2, y, note, fontsize=10.5, color=MUTED, ha="center", va="center")
        fig.savefig(path, dpi=self.DPI, facecolor="white")
        plt.close(fig)


def _smooth(y: np.ndarray, width: float | None = None) -> np.ndarray:
    """A Gaussian along the array, over its finite entries only (normalised convolution); NaN stays NaN."""
    width = DISPLAY_SMOOTH if width is None else width
    n = int(np.ceil(3 * width))
    kern = np.exp(-0.5 * (np.arange(-n, n + 1) / width) ** 2)
    ok = np.isfinite(y)
    num = np.convolve(np.where(ok, y, 0.0), kern, mode="same")
    den = np.convolve(ok.astype(float), kern, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, num / den, np.nan)


def _gif(frames: list[Path], delays: list[int], out: Path, colours: int = 256) -> None:
    """One palette for all frames (median cut over a dozen of them, the entry of the background set to pure white, one
    entry kept for transparency); each frame after the first stores only the pixels that changed, the others transparent
    over the previous frame (disposal 1), which is what keeps the file small."""
    from PIL import Image

    ims = [Image.open(p).convert("RGB") for p in frames]
    picks = np.linspace(0, len(ims) - 1, min(12, len(ims))).astype(int)
    sample = Image.new("RGB", (ims[0].width, ims[0].height * len(picks)))
    for i, k in enumerate(picks):
        sample.paste(ims[k], (0, i * ims[0].height))
    pal = sample.quantize(colors=colours - 1, method=Image.Quantize.MEDIANCUT)
    index = [np.asarray(im.quantize(palette=pal, dither=Image.Dither.NONE)) for im in ims]
    rgb = np.array(pal.getpalette()[: 3 * (colours - 1)]).reshape(-1, 3)
    rgb[int(index[0][0, 0])] = 255  # the entry the white background went to is pure white
    clear = colours - 1
    palette = rgb.ravel().tolist() + [255, 255, 255]
    q = []
    for k, a in enumerate(index):
        b = a.copy()
        if k:
            b[a == index[k - 1]] = clear
        im = Image.fromarray(b.astype(np.uint8), "P")
        im.putpalette(palette)
        q.append(im)
    q[0].save(out, save_all=True, append_images=q[1:], duration=delays, loop=0, optimize=False, disposal=1,
              transparency=clear)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_options(ap)
    ap.add_argument("--data", type=Path, help="root of the fetched binaries (default: TPS_PAPER_DATA, else "
                                              "reproduce/data of this checkout)")
    ap.add_argument("--out", type=Path, default=HERE, help="folder of the GIF and the still (default: beside this "
                                                           "script)")
    ap.add_argument("--recompute", action="store_true", help="rebuild the cached numbers")
    ap.add_argument("--keyframes", help="comma-separated rounds: write only these frames as PNG, for a check")
    a = ap.parse_args(argv)
    paths = PaperPaths.from_options(a)
    if a.data is not None:
        paths = paths.with_(data=a.data)
    cache = paths.figure1_dir / "eftu_animation.npz"
    if a.recompute or not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **compute(paths))
    with np.load(cache, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    print("checks:", str(d["checks"]), flush=True)
    tiles = Renderer(d, paths.figure1_dir / "eftu_animation_tiles", size=(640, 560))
    tiles.render_all()
    frames = Frames(d, tiles)
    work = paths.figure1_dir / "eftu_animation_frames"
    work.mkdir(parents=True, exist_ok=True)
    rounds = [int(r) for r in d["rounds"]]
    if a.keyframes:
        for r in (int(v) for v in a.keyframes.split(",")):
            k = int(np.argmin(np.abs(np.array(rounds) - r)))
            frames.draw(k, a.out / f"keyframe_{rounds[k]:05d}.png")
            print("wrote", a.out / f"keyframe_{rounds[k]:05d}.png", flush=True)
        return
    paths_ = []
    for k in range(len(rounds)):
        p = work / f"frame_{k:04d}.png"
        frames.draw(k, p)
        paths_.append(p)
    delays = [70] * len(paths_)
    delays[0], delays[-1] = 600, 2200
    a.out.mkdir(parents=True, exist_ok=True)
    _gif(paths_, delays, a.out / "eftu_composite_explore.gif")
    from PIL import Image

    Image.open(paths_[-1]).convert("RGB").save(a.out / "eftu_composite_explore.png", optimize=True)
    print("wrote", a.out / "eftu_composite_explore.gif", "and", a.out / "eftu_composite_explore.png", flush=True)


if __name__ == "__main__":
    main()
