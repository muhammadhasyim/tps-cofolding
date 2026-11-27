#!/usr/bin/env python
"""The animations of the README: three systems sampled by the replica ladders of the paper, round by round.

``eftu``     EF-Tu without nucleotide (the cell of the paper's first figure), Composite Explore: score-tempered replica
             exchange over 119 replicas, each with its own OPES Explore bias on pocket RMSD and radius of gyration.
``ternary``  the EF-Tu ternary complex (EF-Tu, GppNHp, Mg2+ and Phe-tRNA, 4,797 atoms), Composite Explore over 147
             replicas, biased on the RMSD of domain I to its GDP and GTP forms.
``rnp``      the Runs N' Poses complex 8CJG with its ligand UV3, Composite MetaD over 137 replicas (the only method run
             on the Runs N' Poses complexes), biased on the Runs N' Poses score of the pose (SuCOS times pocket
             coverage against the nearest complex of the training set, computed exactly) and the ligand RMSD to the
             crystal. Along the score the landscape of the model has two wells: a pose like the training complexes
             and one less like them.

Each animation has a frame every ``STRIDE`` rounds from round 1.

Left: the landscape of the model along one collective variable of the bias, ``F_theta`` (grey, fixed), and for a few
replicas, from the untempered one (score scale gamma = 1, the model) to the hottest, ``F_theta + V_t``: the bias at
round ``t`` added to the landscape, with the walkers the replica holds at that round as dots. The bias of a replica
lives on the plane of its two collective variables; it is carried to the profile as
``V_t(x) = -ln sum_y p(y | x) exp(-V_t(x, y))`` (in kT), with ``p(y | x)`` from the same landscape, so that
``F_theta + V_t`` is the profile of the biased distribution. ``V_t`` is shifted by the barrier of the bias, so it is
zero where nothing has been deposited. For 8CJG, whose barrier (250 kJ/mol) lies far above the landscape, the curves
are ``-V_t`` from its minimum instead: the bias taking the shape of the landscape as it learns it. The profiles are
drawn with a Gaussian of ``DISPLAY_SMOOTH`` bins along the axis (display only). ``F_theta`` comes from the weighted
samples of the untempered replica: the landscape cell file of the paper where there is one, otherwise the reweighted
ensemble the run exported (``tps_terminal_ensemble.npz``), both after the burn-in of the campaign.

The bias of each replica at each round is rebuilt by replaying the deposit journal of the run through the bank's own
update, from an empty copy of the replica's bank in the restart state, as
:func:`tps_cofolding.reweighting.epoch_mbar.replay_journal` does, with one addition for a ladder: after an accepted
exchange the live bank skipped the next update of the adaptive kernel width of the swapped walker, and the replay takes
these exchanges from the restart state (an exchange of round ``s`` reaches the deposits of round ``s + 1``). Every
journal row is checked against the bias its walker recorded, and the final replayed bank is compared with the stored
one on the grid; the script stops if either differs beyond round-off.

Right: structures of the untempered replica, the model itself. The run exported every structure that replica held at
every round (``replica0_terminals`` of the restart state, written out as ``tps_terminal_ensemble.npz``, checked here
against the dumped mmCIF files); the tiles show, of its walkers at that round, the one at the low end and the one at
the high end of the profile's collective variable (for 8CJG, the walker nearest each of the two wells), both ringed on
the left. Hotter replicas were dumped only every 250 rounds, so they appear on the left alone. For EF-Tu without
nucleotide (1,151 frames) the tiles change every fifth frame, every 25 rounds, which keeps the file near 6 MB.
The structures are drawn with PyMOL in the paper's structure style, with a grey ghost of a crystal reference; camera,
lights and framing are fixed for each system. For 8CJG the close-ups are true zooms of the whole view beside them.

    python docs/images/make_animations.py eftu ternary rnp --runs RUNS --analysis ANALYSIS [--data DATA]

needs below ``RUNS`` the run folder of each cell with ``checkpoints/<generation>/rank_000/{deposit_journal.jsonl,
state.pt}`` and ``tps_terminal_ensemble.npz``; below ``ANALYSIS`` the landscape cell files
(``landscape_cells/<target>__<method>.npz``); below ``DATA`` (default ``reproduce/data``) the topologies
(``boltz_prep``) and references (``bm_targets``, ``xtal_refs``) the campaigns name. The restart states and journals
are in the dataset under ``outputs/<run>/checkpoints/``. Writes ``<name>.webp`` and ``<name>.png`` (its last frame)
next to this script; the rebuilt numbers are cached in ``figure1/animation_<system>.npz`` below ``ANALYSIS`` and the
renders in ``figure1/animation_<system>/``. Needs open-source PyMOL, matplotlib with LaTeX (``text.usetex``), gemmi
and Pillow with WebP. ``--tiles-part k/n`` renders a share of the structure tiles only, so that several processes can
render one system, and ``--frames-part k/n`` likewise for the frames (kept as PNG in
``figure1/animation_<system>/frames``; delete them after changing the drawing).
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECKOUT = HERE.parents[1]
for _p in (CHECKOUT / "src", CHECKOUT / "reproduce" / "paper_analysis"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from tps_cofolding_paper.settings import MissingPaperData, PaperPaths, add_root_options  # noqa: E402

#: a frame every STRIDE rounds, from round 1
STRIDE = 5
#: height (A) of the close-ups of the pocket, centred on the crystal pose
POSE_BOX = 24.0
#: frames per second of the animations
FPS = 26
#: width (in bins of the grid) of the Gaussian the profiles are drawn with
DISPLAY_SMOOTH = 2.0
#: the colours of the shown replicas, along gamma from the untempered replica to the hottest
REPLICA_MAP = ("#2b4c7e", "#6a4c93", "#a8457f", "#d4566a")
GREY = "#9aa0a6"
INK = "#26332a"
MUTED = "#6b7280"
W_PX, H_PX, DPI = 900, 540, 100

#: The paper's structure style ("perfect_viz"): soft shading, a thin ink outline, smooth loops, and its palette.
PERFECT_LOOK = {"ambient": 0.55, "direct": 0.45, "specular": 0.12, "reflect": 0.45, "light_count": 2,
                "ray_trace_gain": 0.08, "cartoon_fancy_helices": 1, "cartoon_smooth_loops": 1,
                "cartoon_discrete_colors": 1, "cartoon_loop_radius": 0.23, "cartoon_oval_length": 1.1,
                "cartoon_rect_length": 1.5}
#: the base of that style: orthoscopic camera, outlines, no fog, no depth cue, no shadows, transparent background
RAY_BASE = {"ray_opaque_background": 0, "orthoscopic": 1, "field_of_view": 20.0, "antialias": 2, "ray_shadows": 0,
            "depth_cue": 0, "ray_trace_fog": 0, "cartoon_highlight_color": -1, "ray_trace_mode": 1}
PALETTE = {"sage": "#779e7c", "gold": "#ddb53b", "slate": "#426595", "ghost": "#d5dcd7", "ghost_ink": "#a9b3ad",
           "ghost_stick": "#a9b3ad",
           "ink": INK, "trna": "#7b8fc4", "lig_dark": "#27356b", "mg": "#1f7a57", "el_N": "#33478f", "el_O": "#c0604d",
           "el_S": "#c9a227", "el_Br": "#8a4b2a", "el_P": "#d08a3c"}


@dataclass(frozen=True)
class System:
    """One animation: the cell, the replicas shown, the profile and the scene of the structures."""

    name: str  # file name of the animation
    target: str  # as in reproduce/index.yaml
    method: str
    run: str  # run folder below the runs root
    replicas: tuple[int, ...]
    profile_cv: str  # the collective variable of the profile (one of the two of the bias)
    x_label: str
    x_scale: float  # stored unit to the unit drawn
    x_unit: str
    title: str
    subtitle: str
    scene: str  # "eftu", "ternary" or "pose"
    landscape: tuple[str, str] | None = None  # (stored target, stored method) of the paper's cell file; None: ensemble
    grid: tuple[tuple[float, float, int], tuple[float, float, int]] | None = None  # edges of the plane (bias CV order)
    generation: str | None = None  # checkpoint generation to read; None: checkpoints/LATEST
    x_lim: tuple[float, float] | None = None  # in the stored unit
    y_max: float | None = None
    #: "fill": F + V_t with V_t zero where nothing was deposited; "learned": -V_t from its minimum, for a bias whose
    #: barrier lies far above the landscape (the curve takes the shape of F as the bias learns it)
    profile: str = "fill"
    #: which walkers of the model replica the tiles show: "ends" (lowest and highest value of the profile's CV) or
    #: "wells" (the walkers nearest the two deepest minima of the landscape along the profile)
    tiles: str = "ends"
    #: the tiles change every this many frames (the size of the file grows with every change of the structures)
    tile_every: int = 1


SYSTEMS = {
    "eftu": System(
        name="eftu_composite_explore", target="eftu_cryptic", method="composite_explore",
        run="ablation_5x11_af3/cryptic/composite_explore", replicas=(0, 39, 79, 118), profile_cv="rmsd_to_apo",
        x_label=r"pocket RMSD (\AA)", x_scale=10.0, x_unit=r"\AA", title="EF-Tu, Composite Explore",
        subtitle="one OPES Explore bias per replica of the score-tempering ladder", scene="eftu",
        landscape=("cryptic", "composite_explore"), grid=((0.0, 1.65, 132), (2.05, 2.42, 111)), tile_every=5),
    # The cell ran to round 1,173, but the last restart state in the dataset is that of round 595: it holds the banks
    # and the exchanges the replay needs, so the animation stops there.
    "ternary": System(
        name="eftu_ternary_composite_explore", target="eftu_ternary", method="composite_explore",
        run="eftu_switch_af3/eftu_ternary/composite_explore", replicas=(0, 49, 98, 146), y_max=35.0, x_lim=(0.04, 0.5),
        profile_cv="rmsd_to_gtp_form", x_label=r"domain I RMSD to the GTP form (\AA)", x_scale=10.0, x_unit=r"\AA",
        title=r"EF-Tu$\cdot$GppNHp$\cdot$Phe-tRNA, Composite Explore",
        subtitle="the ternary complex, 4,797 atoms, one bias per replica", scene="ternary",
        generation="step_000000000595-3f706e19877d"),
    "rnp": System(
        name="rnp_8cjg_composite_metad", target="rnp_8cjg", method="composite_metad",
        run="rnp_duality_af3_exact/rnp_8cjg_uv3/composite_metad", replicas=(0, 15, 30, 45),
        profile_cv="sucos_shape_pocket_qcov", x_label="SuCOS to the training set", x_scale=1.0, x_unit="",
        title="8CJG with UV3, Composite MetaD",
        subtitle="memorisation as a landscape: two poses, two wells in similarity to the training set",
        scene="pose", landscape=("rnp_8cjg_uv3", "composite_metad"),
        grid=((0.015, 0.195, 73), (0.0, 45.0, 91)), x_lim=(0.03, 0.17), y_max=8.0, profile="learned", tiles="wells"),
}


# ------------------------------------------------------------------------------------------------ the inputs
def _campaign(paths: PaperPaths, sysm: System) -> dict:
    import yaml

    from tps_cofolding.analysis.cell import read_campaign

    index = yaml.safe_load((Path(paths.reproduce) / "index.yaml").read_text(encoding="utf-8"))["cells"]
    rel = next(c["campaign"] for c in index if c["target"] == sysm.target and c["method"] == sysm.method)
    return read_campaign(paths.indexed(rel))


def _data_file(paths: PaperPaths, rel: str) -> Path:
    """A path of a campaign (relative to the checkout) with ``reproduce/data/`` moved to the data root."""
    rel = str(rel)
    prefix = "reproduce/data/"
    return Path(paths.data) / rel[len(prefix):] if rel.startswith(prefix) else paths.indexed(rel)


def _generation(run_dir: Path, sysm: System) -> Path:
    ck = run_dir / "checkpoints"
    if sysm.generation is not None:
        return ck / sysm.generation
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
    first: dict[int, int] = {}
    for slot, g in enumerate(group_of_slot):
        first.setdefault(int(g), slot)
    swaps: dict[int, dict[int, list[int]]] = {int(g): {} for g in replicas}
    for e in events:
        for slot in e["replica_pair"]:
            g = int(group_of_slot[int(slot)])
            if g in swaps:
                swaps[g].setdefault(int(e["step"]), []).append(int(slot) - first[g])
    return banks, swaps


def _replay(records, template, swaps: dict[int, list[int]], snapshot_steps, on_snapshot, *, lag: int):
    """:func:`tps_cofolding.reweighting.epoch_mbar.replay_journal` with the exchanges of a ladder.

    An accepted exchange gives a walker a new path, and the live run then told the replica's bank to skip that
    walker's next Welford increment of the adaptive kernel width (``notify_walker_discontinuity``). The journal does
    not record this, so the replay takes it from the exchanges of the restart state: an exchange of round ``s`` reaches
    the deposit of round ``s + lag`` (``lag = 1`` when deposits are made inline, before the exchange sweep of their
    round). ``on_snapshot(step, bank)`` is called at the snapshot steps with the bank the walkers of that round saw.
    Every journal row is checked against the bias its walker recorded. Returns ``(final bank, rows checked, largest
    |V_replay - V_recorded| in kT)``.
    """
    import torch

    from tps_cofolding.reweighting.epoch_mbar import fresh_bank_like

    bank = fresh_bank_like(template)
    kbt = float(bank.kbt)
    by_step: dict[int, list[int]] = {}
    for i, rec in enumerate(records):
        by_step.setdefault(int(rec.mc_step), []).append(i)
    wanted = {int(t) for t in snapshot_steps}
    max_err, n_checked = 0.0, 0
    for step in sorted(by_step):
        for w in swaps.get(step - lag, ()):
            bank.notify_walker_discontinuity(w)
        idx = by_step[step]
        cv = torch.as_tensor([records[i].cv for i in idx], dtype=bank.dtype, device=bank.device)
        if step in wanted:
            on_snapshot(step, bank)
        replayed = (bank.batch_evaluate(cv) / kbt).detach().cpu().numpy()
        recorded = np.asarray([records[i].explore_bias_kbt for i in idx], dtype=np.float64)
        max_err = max(max_err, float(np.max(np.abs(replayed - recorded))))
        n_checked += len(idx)
        heights = [records[i].height_scale_live for i in idx]
        scales = None if all(h is None or float(h) == 1.0 for h in heights) else torch.as_tensor(
            [1.0 if h is None else float(h) for h in heights], dtype=bank.dtype, device=bank.device)
        bank.update_batch(cv, step, height_scales=scales, walker_ids=[int(records[i].walker_idx) for i in idx])
    return bank, n_checked, max_err


def _npz_member(path: Path, name: str) -> np.ndarray:
    """One array of an npz: memory-mapped when stored uncompressed (the terminal ensembles are several GB)."""
    from numpy.lib import format as npf

    zf = zipfile.ZipFile(path)
    info = zf.getinfo(name)
    if info.compress_type != 0:
        with zf.open(name) as fh:
            return npf.read_array(fh)
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        head = fh.read(30)
        n, e = struct.unpack("<HH", head[26:30])
        fh.seek(info.header_offset + 30 + n + e)
        version = npf.read_magic(fh)
        shape, fortran, dtype = npf._read_array_header(fh, version)
        offset = fh.tell()
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, offset=offset, order="F" if fortran else "C")


class Topology:
    """Atom names, residue names and numbers, chains and kinds of the live atoms, from the Boltz topology."""

    def __init__(self, npz: Path):
        z = np.load(npz, allow_pickle=True)
        atoms, residues, chains = z["atoms"], z["residues"], z["chains"]
        n = len(atoms)
        self.name = np.asarray(atoms["name"]).astype(str)
        self.resnum = np.zeros(n, dtype=int)
        self.resname = np.empty(n, dtype=object)
        self.chain = np.empty(n, dtype=object)
        self.hetero = np.zeros(n, dtype=bool)
        for c in chains:
            r0, nr = int(c["res_idx"]), int(c["res_num"])
            for r in residues[r0:r0 + nr]:
                sl = slice(int(r["atom_idx"]), int(r["atom_idx"]) + int(r["atom_num"]))
                self.resnum[sl] = int(r["res_idx"]) + 1
                self.resname[sl] = str(r["name"])
                self.chain[sl] = str(c["name"])
                self.hetero[sl] = int(c["mol_type"]) == 3
        self.n = n
        self.ca = np.flatnonzero((self.name == "CA") & ~self.hetero)

    def ca_in(self, ranges, chain: str = "A") -> np.ndarray:
        idx = self.ca[self.chain[self.ca] == chain]
        r = self.resnum[idx]
        keep = np.zeros(len(idx), dtype=bool)
        for lo, hi in ranges:
            keep |= (r >= lo) & (r <= hi)
        return idx[keep]

    def element(self) -> np.ndarray:
        out = []
        for n, het in zip(self.name, self.hetero):
            letters = re.sub(r"[^A-Za-z]", "", n)
            two = letters[:2].capitalize()
            out.append(two if het and two in ("Br", "Cl", "Mg", "Zn", "Fe", "Na") else letters[:1])
        return np.array(out)


def _kabsch(mob: np.ndarray, ref: np.ndarray):
    pc, qc = mob.mean(0), ref.mean(0)
    u, _, vt = np.linalg.svd((mob - pc).T @ (ref - qc))
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, d]) @ vt, pc, qc


def _onto(x: np.ndarray, ref: np.ndarray, idx: np.ndarray, ref_idx: np.ndarray | None = None) -> np.ndarray:
    rot, pc, qc = _kabsch(x[idx], ref[idx if ref_idx is None else ref_idx])
    return (x - pc) @ rot + qc


# ------------------------------------------------------------------------------------- the scenes' geometry
def _scene_frame(paths: PaperPaths, sysm: System, campaign: dict, topo: Topology) -> dict:
    """What a scene superposes on and draws in grey: ``ref`` coordinates, ``fit`` (model atoms) and ``fit_ref``
    (reference rows) of the superposition, and the ghost."""
    st = campaign["study"]
    if sysm.scene == "eftu":
        apo = np.load(_data_file(paths, st["reference_states"]["apo"]["native_x1_npz"]))["x1"][0].astype(float)
        core = topo.ca_in([(211, 403)])
        return {"ref": apo, "fit": core, "fit_ref": core, "ghost_xyz": apo, "ghost_sel": "resi 1-210"}
    if sysm.scene == "ternary":
        gtp = np.load(_data_file(paths, st["xtal"]["references"]["gnp"]))
        ref = np.zeros((topo.n, 3))
        ref[gtp["prot_idx"]] = gtp["prot_ref"]
        core = topo.ca_in([(211, 403)])
        return {"ref": ref, "fit": core, "fit_ref": core, "ghost_xyz": ref, "ghost_sel": "chain A and resi 1-210"}
    xt = np.load(_data_file(paths, st["xtal"]["reference"]))
    ref = np.zeros((topo.n, 3))
    ref[xt["prot_idx"]] = xt["prot_ref"]
    ref[xt["lig_idx"]] = xt["lig_ref"]
    site = np.asarray(xt["site_idx"])
    return {"ref": ref, "fit": site, "fit_ref": site, "ghost_xyz": ref, "ghost_sel": "chain B",
            "prot_idx": np.asarray(xt["prot_idx"]), "lig_idx": np.asarray(xt["lig_idx"])}


def _cv_from_structure(sysm: System, campaign: dict, topo: Topology, paths: PaperPaths, x: np.ndarray) -> float | None:
    """The profile's collective variable recomputed from a structure, where the campaign defines it by reference
    states (a check of the atom order of the stored structures); None otherwise."""
    refs = campaign["study"].get("reference_states") or {}
    key = sysm.profile_cv.replace("rmsd_to_", "")
    if key not in refs:
        return None
    ref = refs[key]
    nat = np.load(_data_file(paths, ref["native_x1_npz"]))["x1"][0].astype(float)
    align, measure = topo.ca_in(ref["align_residues"]), topo.ca_in(ref["measure_residues"])
    a = _onto(x[:len(nat)], nat, align)  # a reference may cover chain A only, the first atoms of the topology
    return float(np.sqrt(((a[measure] - nat[measure]) ** 2).sum(1).mean())) / 10.0


# ------------------------------------------------------------------------------------------------ compute
def compute(paths: PaperPaths, sysm: System) -> dict[str, np.ndarray]:
    """The numbers one animation draws (see the module notes)."""
    from tps_cofolding.reweighting.epoch_mbar import evaluate_bank_kbt

    campaign = _campaign(paths, sysm)
    run_dir = paths.run_dir(sysm.run)
    gen = _generation(run_dir, sysm)
    journal, state = gen / "rank_000" / "deposit_journal.jsonl", gen / "rank_000" / "state.pt"
    ens_path = run_dir / "tps_terminal_ensemble.npz"
    for f in (journal, state, ens_path):
        if not f.is_file():
            raise MissingPaperData(f"{f} is missing")
    bias_cvs = list(campaign["bias"]["cvs"])
    ax = bias_cvs.index(sysm.profile_cv)  # 0: the profile runs along the first CV of the bias, 1: the second
    burnin = float(campaign["study"]["fes"].get("burnin_fraction", 0.0))

    # -- the replica-0 ensemble the run exported, and the landscape of the model
    ens = {k: _npz_member(ens_path, f"{k}.npy") for k in ("sample_times", "sample_cvs", "weights", "cv_names")}
    names = [str(v) for v in np.asarray(ens["cv_names"]).ravel()]
    times = np.asarray(ens["sample_times"]).astype(int)
    scv = np.asarray(ens["sample_cvs"], dtype=float)[:, [names.index(c) for c in bias_cvs]]
    if sysm.landscape is not None:
        with np.load(paths.cell_file(*sysm.landscape), allow_pickle=False) as z:
            cnames = [str(v) for v in z["names"]]
            cv = z["cv"].astype(float)[:, [cnames.index(c) for c in bias_cvs]]
            w = np.exp(z["lw"] - z["lw"].max())
        source = f"landscape_cells/{sysm.landscape[0]}__{sysm.landscape[1]}.npz"
    else:
        keep = times > burnin * times.max()
        cv, w = scv[keep], np.asarray(ens["weights"], dtype=float)[keep]
        source = "tps_terminal_ensemble.npz (weights of the run, after the burn-in)"
    if sysm.grid is not None:
        edges = [np.linspace(*g) for g in sysm.grid]
    else:  # the weighted range of the samples, padded
        edges = []
        for k in range(2):
            lo, hi = np.percentile(cv[:, k], [0.05, 99.95])
            pad = 0.08 * (hi - lo)
            edges.append(np.linspace(lo - pad, hi + pad, 101))
    ex, eo = edges[ax], edges[1 - ax]  # the profile's edges and the other CV's
    h = np.histogram2d(cv[:, 1 - ax], cv[:, ax], bins=[eo, ex], weights=w)[0]
    h /= h.sum()
    with np.errstate(divide="ignore"):
        prof = -np.log(h.sum(0))
    prof -= prof[np.isfinite(prof)].min()
    cond = h / np.where(h.sum(0) > 0, h.sum(0), 1.0)  # p(other | profile), column by column
    xc, oc = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (eo[1:] + eo[:-1])
    jj, ii = np.nonzero(cond > 0)  # only the bins with samples weigh in the profile of the bias
    pts = np.zeros((len(ii), 2))
    pts[:, ax], pts[:, 1 - ax] = xc[ii], oc[jj]

    # -- the bias of every shown replica, replayed from the journal, at every frame round
    replicas = sysm.replicas
    records = _journal_records(journal, replicas)
    last = max(int(r.mc_step) for r in records)
    rounds = np.unique(np.r_[np.arange(1, last + 1, STRIDE), last])
    banks, swaps = _restart_state(state, replicas)
    lag = 1 if str(campaign["study"].get("deposit_timing", "inline")) == "inline" else 0
    ladder = campaign["replicas"]["configs"]
    out: dict[str, np.ndarray] = {"x": xc, "edges_x": ex, "f": prof, "rounds": rounds, "replicas": np.array(replicas),
                                  "gamma": np.array([float(ladder[g].get("score_scale", 1.0)) for g in replicas])}
    checks: dict = {"landscape": source, "frames": len(rounds), "last_round": last}
    pos = {int(t): k for k, t in enumerate(rounds)}
    for g in replicas:
        rr = [r for r in records if int(r.replica_idx) == int(g)]
        live = banks[int(g)]
        barrier = float(live.barrier) / float(live.kbt)
        v1 = np.full((len(rounds), len(xc)), np.nan)

        def snap(step, bank, v1=v1, barrier=barrier):
            v = evaluate_bank_kbt(bank, pts)
            acc = np.zeros(len(xc))
            np.add.at(acc, ii, cond[jj, ii] * np.exp(-(v - v.min())))
            with np.errstate(divide="ignore"):
                v1[pos[int(step)]] = -np.log(acc) + v.min() + barrier

        final, n_checked, row_err = _replay(rr, live, swaps[int(g)], rounds.tolist(), snap, lag=lag)
        grid_pts = np.column_stack([np.repeat(edges[0], len(edges[1])), np.tile(edges[1], len(edges[0]))])
        final_err = float(np.max(np.abs(evaluate_bank_kbt(final, grid_pts) - evaluate_bank_kbt(live, grid_pts))))
        checks[str(g)] = {"rows": n_checked, "row_max_err_kbt": row_err, "final_vs_stored_max_kbt": final_err,
                          "kernels": int(live.n_kernels)}
        print(f"{sysm.name}: replica {g}: {checks[str(g)]}", flush=True)
        tol = 1e-4 if bool(getattr(live, "nlist", False)) else 1e-6
        if row_err > tol or final_err > tol:
            raise RuntimeError(f"the replayed bias of replica {g} differs from the run: {checks[str(g)]}")
        v1[:, h.sum(0) <= 0] = np.nan
        out[f"v_{g}"] = v1
        by_round: dict[int, list] = {}
        for r in rr:
            by_round.setdefault(int(r.mc_step), []).append((int(r.walker_idx), float(r.cv[ax])))
        wx = np.full((len(rounds), max(len(v) for v in by_round.values())), np.nan)
        for k, t in enumerate(rounds):
            for wi, xv in by_round.get(int(t), []):
                wx[k, wi] = xv
        out[f"walkers_{g}"] = wx

    # -- the structures of the untempered replica: at every frame round, its walkers at the two ends of the profile
    topo = Topology(_data_file(paths, campaign["system"]["boltz_prep_dir"])
                    / f"boltz_prep_{Path(campaign['system']['boltz_yaml']).stem}" / "processed" / "structures"
                    / f"{Path(campaign['system']['boltz_yaml']).stem}.npz")
    frame = _scene_frame(paths, sysm, campaign, topo)
    coords = _npz_member(ens_path, "coords.npy")
    wells = _wells(xc, prof, sysm) if sysm.tiles == "wells" else None
    rows, which = pick_rows(times, scv[:, ax], rounds, wells)
    xyz = np.zeros((len(rounds), 2, topo.n, 3), dtype=np.float32)
    recomputed = []
    for k in range(len(rounds)):
        for s in range(2):
            x = np.asarray(coords[rows[k, s], :topo.n], dtype=float)
            if not np.any(x):
                raise MissingPaperData(f"row {rows[k, s]} of {ens_path} holds no coordinates")
            xyz[k, s] = _onto(x, frame["ref"], frame["fit"], frame["fit_ref"])
            if k % 50 == 0:
                c = _cv_from_structure(sysm, campaign, topo, paths, x)
                if c is not None:
                    recomputed.append(abs(c - scv[rows[k, s], ax]))
    checks["structure_cv_max_err"] = max(recomputed) if recomputed else None
    checks["dump_vs_ensemble_max_A"] = _dump_check(run_dir, coords, times, topo.n)
    print(f"{sysm.name}: structures {checks['structure_cv_max_err']}, dump {checks['dump_vs_ensemble_max_A']}",
          flush=True)
    out.update({"xyz": xyz, "pick_cv": scv[rows, ax], "pick_walker": which, "ref": frame["ref"].astype(np.float32),
                "resnum": topo.resnum, "atom_name": topo.name, "resname": topo.resname.astype(str),
                "chain": topo.chain.astype(str), "hetero": topo.hetero, "element": topo.element(),
                "n_walkers0": np.array(int(np.sum(times == rounds[0]))),
                "checks": np.array(json.dumps(checks))})
    if sysm.scene == "eftu":
        ref = campaign["study"]["reference_states"]["apo"]
        out["pocket_resi"] = np.unique(topo.resnum[topo.ca_in(ref["measure_residues"])])
    if sysm.scene == "pose":
        out["lig_idx"], out["prot_idx"] = frame["lig_idx"], frame["prot_idx"]
    if wells is not None:
        out["wells"] = np.asarray(wells)
    return out


def _wells(x: np.ndarray, f: np.ndarray, sysm: System) -> list[float]:
    """The two deepest local minima of the landscape along the profile (drawn smoothing), left to right."""
    fs = _smooth(np.where(np.isfinite(f), f, np.nan))
    inside = np.isfinite(fs) if sysm.x_lim is None else np.isfinite(fs) & (x >= sysm.x_lim[0]) & (x <= sysm.x_lim[1])
    idx = [i for i in range(1, len(x) - 1) if inside[i] and fs[i] <= fs[i - 1] and fs[i] <= fs[i + 1]]
    if len(idx) < 2:
        raise RuntimeError(f"{sysm.name}: the landscape along {sysm.profile_cv} has fewer than two wells")
    return sorted(float(x[i]) for i in sorted(idx, key=lambda i: fs[i])[:2])


def pick_rows(times: np.ndarray, x: np.ndarray, rounds: np.ndarray, wells=None) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the replica-0 ensemble shown at each frame round: the walker with the lowest and the one with the
    highest value of the profile's CV at that round, or with ``wells`` the walker nearest each of the two; also
    their walker indices (order within the round)."""
    rows = np.zeros((len(rounds), 2), dtype=np.int64)
    which = np.zeros((len(rounds), 2), dtype=np.int64)
    for k, t in enumerate(rounds):
        r = np.flatnonzero(times == int(t))
        if not len(r):
            raise MissingPaperData(f"the replica-0 ensemble holds no structure of round {t}")
        if wells is None:
            lo, hi = int(np.argmin(x[r])), int(np.argmax(x[r]))
        else:
            lo, hi = (int(np.argmin(np.abs(x[r] - w))) for w in wells)
        rows[k], which[k] = (r[lo], r[hi]), (lo, hi)
    return rows, which


def _dump_check(run_dir: Path, coords, times: np.ndarray, n: int) -> float | None:
    """Largest coordinate difference (A) between the first dumped mmCIF of walker 0 of replica 0 and the same
    structure in the exported ensemble (the dumps are written every 250 rounds)."""
    import gemmi

    for cif in sorted(run_dir.glob("checkpoints/step_*/structures/r000_w000.cif")):
        step = int(re.search(r"step_(\d+)", str(cif)).group(1))
        r = np.flatnonzero(times == step)
        if not len(r):
            continue
        st = gemmi.read_structure(str(cif))
        xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for res in st[0][0] for a in res] if len(st[0]) == 1 else
                       [[a.pos.x, a.pos.y, a.pos.z] for ch in st[0] for res in ch for a in res])
        ens = np.asarray(coords[r[0], :n], dtype=float)
        if len(xyz) != n or not np.any(ens):
            continue
        return float(np.max(np.abs(xyz - ens)))
    return None


# ------------------------------------------------------------------------------------------- the structures
def _write_pdb(path: Path, xyz: np.ndarray, d: dict, atoms: np.ndarray | None = None) -> None:
    idx = np.arange(len(xyz)) if atoms is None else atoms
    lines = []
    for k, i in enumerate(idx, start=1):
        n, p = str(d["atom_name"][i]), xyz[i]
        nm = n if len(n) == 4 else f" {n:<3s}"
        rec = "HETATM" if bool(d["hetero"][i]) else "ATOM  "
        lines.append(f"{rec}{k:5d} {nm} {str(d['resname'][i]):>3s} {str(d['chain'][i])}{int(d['resnum'][i]):4d}    "
                     f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00          {str(d['element'][i]):>2s}")
    path.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")


def _rgb(hexcol: str) -> list[float]:
    return [int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def _look(dir_: np.ndarray, up: np.ndarray, centre: np.ndarray, height: float, view) -> list:
    """A PyMOL view looking along ``dir_`` (into the screen) with ``up`` up, centred on ``centre``, ``height`` A high
    (orthoscopic, field of view 20 degrees)."""
    ez = -dir_ / np.linalg.norm(dir_)
    ey = up - (up @ ez) * ez
    ey /= np.linalg.norm(ey)
    ex = np.cross(ey, ez)
    v = list(view)
    v[0:9] = np.column_stack([ex, ey, ez]).flatten().tolist()
    dist = height / (2.0 * np.tan(np.radians(10.0)))
    v[9:12] = [0.0, 0.0, -dist]
    v[12:15] = list(map(float, centre))
    v[15], v[16] = max(dist - 300.0, 1.0), dist + 300.0
    return v


class Renderer:
    """PyMOL renders of one system: a static grey layer of the reference and, per tile, the structure on top; one
    camera for all."""

    def __init__(self, sysm: System, d: dict, folder: Path):
        import pymol

        pymol.finish_launching(["pymol", "-qc"])
        from pymol import cmd

        self.cmd, self.d, self.sysm, self.folder = cmd, d, sysm, folder
        folder.mkdir(parents=True, exist_ok=True)
        self.ref_pdb = folder / "reference.pdb"
        present = np.flatnonzero(np.any(d["ref"] != 0, axis=1))
        _write_pdb(self.ref_pdb, d["ref"], d, present)
        self.size = (900, 330) if sysm.scene != "pose" else (560, 560)
        cam = folder / "camera.json"
        if cam.is_file():
            self.view = json.loads(cam.read_text())["view"]
        else:
            self.view = self._camera()
            cam.write_text(json.dumps({"view": list(map(float, self.view))}))

    def _reset(self) -> None:
        cmd = self.cmd
        cmd.reinitialize()
        cmd.bg_color("white")
        for k, v in {**RAY_BASE, **PERFECT_LOOK}.items():
            cmd.set(k, v)
        for n, col in {**PALETTE, "rep0": REPLICA_MAP[0]}.items():
            cmd.set_color(n, _rgb(col))

    def _camera(self):
        """Principal axes of the reference, the long axis across; for EF-Tu the swing of domain I left to right; for
        the pose, the pocket seen from outside the protein; framed to hold every structure shown."""
        cmd, d = self.cmd, self.d
        self._reset()
        cmd.load(str(self.ref_pdb), "m0")
        xyz = d["xyz"].reshape(-1, *d["xyz"].shape[2:])
        if self.sysm.scene == "pose":  # from outside the protein into the pocket, the crystal pose across, POSE_BOX A
            lig = d["lig_idx"]
            site = d["ref"][lig].mean(0)
            body = d["ref"][d["prot_idx"]].mean(0)
            look = site - body
            axes = np.linalg.svd(d["ref"][lig] - site, full_matrices=False)[2]
            across = axes[0] - (axes[0] @ look) * look / (look @ look)
            return _look(look, np.cross(look / np.linalg.norm(look), across), site, POSE_BOX, cmd.get_view())
        cmd.orient("m0 and polymer")
        m = np.asarray(cmd.get_view())[:9].reshape(3, 3)
        dom = (d["resnum"] >= 1) & (d["resnum"] <= 210) & (d["atom_name"] == "CA") & (d["chain"] == "A")
        swing = np.linalg.norm(xyz[:, dom].mean(1) - d["ref"][dom].mean(0), axis=1)
        a, b = d["ref"][dom].mean(0), xyz[int(np.argmax(swing))][dom].mean(0)
        if self.sysm.scene == "eftu":  # the swing of domain I in the screen plane, left to right
            for axis, sign in (("y", 1.0), ("z", -1.0)):
                m = np.asarray(cmd.get_view())[:9].reshape(3, 3)
                v = (b - a) @ m
                cmd.turn(axis, sign * np.degrees(np.arctan2(v[2], v[0]) if axis == "y" else np.arctan2(v[1], v[0])))
            m = np.asarray(cmd.get_view())[:9].reshape(3, 3)
        ca = d["atom_name"] == "CA"
        pts = np.vstack([xyz[:, ca | (d["atom_name"] == "P")].reshape(-1, 3), d["ref"][ca & np.any(d["ref"] != 0, 1)]])
        q = (pts - pts.mean(0)) @ m
        lo, hi = q.min(0), q.max(0)
        centre = pts.mean(0) + m @ (0.5 * (lo + hi) * np.array([1, 1, 0]))
        w, h = hi[0] - lo[0] + 8.0, hi[1] - lo[1] + 8.0
        h = max(h, w * self.size[1] / self.size[0])
        return _look(-m[:, 2], m[:, 1], centre, h, cmd.get_view())

    def _ray(self, png: Path, items: list[tuple[str, str, str]], ink: str, size=None) -> np.ndarray:
        from PIL import Image

        cmd = self.cmd
        cmd.hide("everything")
        for sel, rep, col in items:
            cmd.show(rep, sel)
            if col.startswith("el:"):
                cmd.color(col[3:], sel)
                for el in ("N", "O", "S", "Br", "P"):
                    cmd.color(f"el_{el}", f"({sel}) and elem {el}")
            else:
                cmd.color(col, sel)
        cmd.set("ray_trace_color", ink)
        cmd.set_view(self.view)
        w, h = size or self.size
        cmd.png(str(png), width=w, height=h, ray=1)
        out = np.asarray(Image.open(png).convert("RGBA")).astype(float)
        png.unlink()
        return out

    def _load_ref(self) -> None:
        self._reset()
        self.cmd.load(str(self.ref_pdb), "m0")
        self.cmd.dss("m0")
        self.cmd.set("stick_radius", 0.28)

    def ghost(self) -> Path:
        """The static grey layer: domain I of the reference (EF-Tu), the crystal pose of the ligand (8CJG)."""
        out = self.folder / "ghost.png"
        if out.is_file():
            return out
        from PIL import Image

        self._load_ref()
        rep = "sticks" if self.sysm.scene == "pose" else "cartoon"
        self.cmd.set("stick_radius", 0.42)  # thicker than the model's ligand, so it shows around a pose on top of it
        a = self._ray(self.folder / "tmp.png", [(f"m0 and {self._ghost_sel()}", rep, "ghost_stick" if rep == "sticks"
                                                 else "ghost")], "ghost_ink")
        a[..., 3] *= 0.85 if rep == "cartoon" else 1.0
        Image.fromarray(a.astype(np.uint8)).save(out)
        return out

    def _pocket(self) -> str:
        """Residues with an atom within 10 A of the crystal pose of the ligand."""
        d = self.d
        lig = d["ref"][d["lig_idx"]]
        prot = d["prot_idx"]
        near = np.min(np.linalg.norm(d["ref"][prot][:, None, :] - lig[None, :, :], axis=2), axis=1) < 10.0
        return "+".join(str(int(r)) for r in np.unique(d["resnum"][prot[near]]))

    def _ghost_sel(self) -> str:
        return {"eftu": "resi 1-210", "ternary": "chain A and resi 1-210", "pose": "chain B"}[self.sysm.scene]

    def tile(self, k: int, s: int) -> Path:
        out = self.folder / f"t{k:05d}_{s}.png"
        if out.is_file():
            return out
        from PIL import Image

        cmd, d = self.cmd, self.d
        self._reset()
        pdb = self.folder / f"cur_{k}_{s}.pdb"
        _write_pdb(pdb, d["xyz"][k, s], d)
        cmd.load(str(pdb), "cur")
        pdb.unlink()
        cmd.dss("cur")
        scene = self.sysm.scene
        layers = []
        if scene == "eftu":
            pocket = "resi " + "+".join(str(int(r)) for r in d["pocket_resi"])
            layers.append(([("cur", "cartoon", "sage"), ("cur and resi 1-210", "cartoon", "gold"),
                            (f"cur and {pocket}", "cartoon", "slate")], "ink", 1.0))
        elif scene == "ternary":
            cmd.set("stick_radius", 0.55)
            cmd.set("sphere_scale", 0.55, "cur and resn MG")
            layers.append(([("cur and chain A", "cartoon", "sage"),
                            ("cur and chain A and resi 1-210", "cartoon", "gold"),
                            ("cur and chain B", "cartoon", "trna"),
                            ("cur and (resn GNP or chain E)", "sticks", "el:lig_dark"),
                            ("cur and resn MG", "spheres", "mg")], "ink", 1.0))
        else:
            cmd.set("stick_radius", 0.25)
            pocket = f"cur and polymer and resi {self._pocket()}"
            layers.append(([(pocket, "cartoon", "sage")], "ink", 0.45))
            layers.append(([("cur and chain B", "sticks", "el:gold")], "ink", 1.0))
        base = np.full((self.size[1], self.size[0], 4), 255.0)
        stack = []
        for items, ink, alpha in layers:
            a = self._ray(self.folder / f"tmp_{k}_{s}.png", items, ink)
            a[..., 3] *= alpha
            stack.append(a)
        if scene == "pose":  # the faded pocket, then the crystal pose in grey, then the model's ligand
            stack.insert(1, np.asarray(Image.open(self.ghost()).convert("RGBA")).astype(float))
        else:
            stack.insert(0, np.asarray(Image.open(self.ghost()).convert("RGBA")).astype(float))
        img = Image.fromarray(base.astype(np.uint8), "RGBA")
        for a in stack:
            img = Image.alpha_composite(img, Image.fromarray(a.astype(np.uint8), "RGBA"))
        img.convert("RGB").save(out)
        return out

    def overview(self) -> tuple[Path, list[float]]:
        """For the pose: the whole protein in the camera of the close-ups, zoomed out, and where the close-up's frame
        lies in it (a true zoom)."""
        out = self.folder / "overview.png"
        meta = self.folder / "overview.json"
        if out.is_file() and meta.is_file():
            return out, json.loads(meta.read_text())["box"]
        from PIL import Image

        d = self.d
        self._load_ref()
        prot = d["ref"][d["prot_idx"]]
        m = np.asarray(self.view[:9]).reshape(3, 3)
        q = (prot - prot.mean(0)) @ m
        lo, hi = q.min(0), q.max(0)
        centre = prot.mean(0) + m @ (0.5 * (lo + hi) * np.array([1, 1, 0]))
        hA = max(hi[1] - lo[1], hi[0] - lo[0]) + 6.0
        size = (420, 420)
        zoomed = self.view
        self.view = _look(-m[:, 2], m[:, 1], centre, hA, self.view)
        a = self._ray(self.folder / "tmp.png", [("m0 and polymer", "cartoon", "ghost")], "ghost_ink", size)
        # the close-up's frame in this view: both are orthoscopic with the same axes
        hz = 2.0 * abs(zoomed[11]) * np.tan(np.radians(10.0))
        off = (np.asarray(zoomed[12:15]) - centre) @ m
        scale = size[1] / hA
        cx, cy = size[0] / 2 + off[0] * scale, size[1] / 2 - off[1] * scale
        half = 0.5 * hz * scale
        box = [cx - half, cy - half, cx + half, cy + half]
        self.view = zoomed
        white = Image.new("RGBA", size, (255, 255, 255, 255))
        Image.alpha_composite(white, Image.fromarray(a.astype(np.uint8), "RGBA")).convert("RGB").save(out)
        meta.write_text(json.dumps({"box": box}))
        return out, box


# ------------------------------------------------------------------------------------------------ the frames
def _fmt(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def _smooth(y: np.ndarray, width: float = DISPLAY_SMOOTH) -> np.ndarray:
    """A Gaussian along the array, over its finite entries only (normalised convolution); NaN stays NaN."""
    n = int(np.ceil(3 * width))
    kern = np.exp(-0.5 * (np.arange(-n, n + 1) / width) ** 2)
    ok = np.isfinite(y)
    num = np.convolve(np.where(ok, y, 0.0), kern, mode="same")
    den = np.convolve(ok.astype(float), kern, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, num / den, np.nan)


class Frames:
    """One matplotlib figure per system, its artists updated frame by frame."""

    def __init__(self, sysm: System, d: dict, tiles: Renderer):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 13,
                             "text.latex.preamble": r"\usepackage{amsmath}"})
        self.plt, self.d, self.sysm, self.tiles = plt, d, sysm, tiles
        self.reps = [int(r) for r in d["replicas"]]
        sc = sysm.x_scale
        self.x = d["x"] * sc
        fin = np.isfinite(d["f"])
        self.f = _smooth(np.where(fin, d["f"], np.nan))
        self.y = {g: np.stack([_smooth(np.where(fin, d["f"] + np.nan_to_num(v, nan=0.0), np.nan)) for v in d[f"v_{g}"]])
                  for g in self.reps}
        if sysm.profile == "learned":
            inside = np.ones(len(self.x), dtype=bool) if sysm.x_lim is None else \
                (self.x >= sysm.x_lim[0] * sc) & (self.x <= sysm.x_lim[1] * sc)
            for g in self.reps:
                v = np.stack([_smooth(np.where(fin, v, np.nan)) for v in d[f"v_{g}"]])
                self.y[g] = np.nanmax(np.where(inside, v, np.nan), axis=1, keepdims=True) - v
        top = max(np.nanmax(self.y[g]) for g in self.reps)
        self.ymax = sysm.y_max or float(np.ceil((top + 2.0) / 5.0) * 5.0)
        xs = self.x[fin]
        self.xlim = sysm.x_lim and (sysm.x_lim[0] * sc, sysm.x_lim[1] * sc) or (float(np.floor(xs.min())),
                                                                                 float(np.ceil(xs.max() + 0.3)))
        self._build()

    def _build(self) -> None:
        from PIL import Image

        plt, d, sysm = self.plt, self.d, self.sysm
        fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
        fig.patch.set_facecolor("white")
        self.fig = fig
        fig.text(0.035, 0.945, rf"\textbf{{{sysm.title}}}", fontsize=15, color=INK, va="center")
        fig.text(0.035, 0.885, sysm.subtitle, fontsize=11.5, color=MUTED, va="center")

        ax = fig.add_axes([0.075, 0.13, 0.385, 0.62])
        self.ax = ax
        # the round inside the plot (bottom right, where the landscapes leave room): everything that changes from frame
        # to frame stays on the left, which keeps the file small
        self.t_round = ax.text(0.985, 0.03, "", transform=ax.transAxes, fontsize=14, color=INK, ha="right",
                               va="bottom", zorder=30, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
        self.lines, self.dots = {}, {}
        for j, g in reversed(list(enumerate(self.reps))):
            (self.lines[g],) = ax.plot(self.x, self.y[g][0], color=REPLICA_MAP[j], lw=2.0, zorder=3 + j)
            self.dots[g] = ax.scatter([], [], s=22, color=REPLICA_MAP[j], edgecolor="white", lw=0.6, zorder=10 + j)
        self.rings = ax.scatter([], [], s=120, facecolor="none", edgecolor=REPLICA_MAP[0], lw=1.9, zorder=20)
        ax.plot(self.x, self.f, color=GREY, lw=2.6, zorder=2)
        ax.set_xlim(*self.xlim)
        ax.set_ylim(0, self.ymax)
        ax.set_xlabel(sysm.x_label, fontsize=13)
        ax.set_ylabel(r"$-V_t$, from its minimum" if sysm.profile == "learned" else r"$F_\theta + V_t$", fontsize=13)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=11.5)
        fig.lines.append(plt.Line2D([0.075, 0.097], [0.805, 0.805], color=GREY, lw=2.8, transform=fig.transFigure))
        fig.text(0.103, 0.805, r"$F_\theta$", color=GREY, fontsize=13, va="center")
        lx = 0.145
        for j, g in enumerate(self.reps):
            lab = r"$\gamma = 1$" if j == 0 else rf"${float(d['gamma'][j]):.2f}$"
            fig.lines.append(plt.Line2D([lx, lx + 0.022], [0.805, 0.805], color=REPLICA_MAP[j], lw=2.6,
                                        transform=fig.transFigure))
            fig.text(lx + 0.028, 0.805, lab, color=REPLICA_MAP[j], fontsize=12, va="center")
            lx += 0.028 + (0.062 if j == 0 else 0.05)

        # the structures of the model replica
        n0 = int(d["n_walkers0"])
        what = "the two ends" if sysm.tiles == "ends" else "those nearest the two wells"
        fig.text(0.49, 0.805, rf"the model ($\gamma = 1$): of its {n0} walkers, {what}", color=REPLICA_MAP[0],
                 fontsize=12, va="center")
        self.tile_axes, self.tile_labels = [], []
        if sysm.scene == "pose":
            boxes = [(0.49, 0.10, 0.245, 0.408), (0.745, 0.10, 0.245, 0.408)]
            ov, box = self.tiles.overview()
            oa = fig.add_axes([0.49, 0.545, 0.16, 0.24])
            oa.axis("off")
            im = np.asarray(Image.open(ov).convert("RGB"))
            oa.imshow(im, interpolation="lanczos")
            oa.add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, ls="--",
                                       lw=1.6, color=INK))
            fig.text(0.665, 0.665, "the whole protein: the dashed box\nis the pocket of the close-ups", color=MUTED,
                     fontsize=10.5, ha="left", va="center")
            fig.text(0.49, 0.06, r"grey: the crystal pose\quad sage: the pocket", color=MUTED, fontsize=10.5,
                     va="center")
        else:
            boxes = [(0.49, 0.415, 0.495, 0.31), (0.49, 0.06, 0.495, 0.31)]
            note = r"grey: domain I of the GppNHp crystal (1EXM)" if sysm.scene == "ternary" else \
                r"grey: domain I of the apo crystal\quad blue: pocket"
            fig.text(0.49 + 0.2475, 0.035, note, color=MUTED, fontsize=10.5, ha="center", va="center")
        for s, (x0, y0, w, h) in enumerate(boxes):
            ta = fig.add_axes([x0, y0, w, h])
            ta.axis("off")
            first = np.asarray(Image.open(self.tiles.tile(0, s)).convert("RGB"))
            self.tile_axes.append(ta.imshow(first, interpolation="lanczos", aspect="equal"))
            self.tile_labels.append(fig.text(x0 + 0.005, y0 + h + 0.005, "", color=MUTED, fontsize=11.5, va="bottom"))

    def draw(self, k: int) -> np.ndarray:
        d, sysm = self.d, self.sysm
        from PIL import Image

        t = int(d["rounds"][k])
        self.t_round.set_text(rf"round {_fmt(t)}")
        n = len(d["rounds"])
        kt = k if k == n - 1 else (k // sysm.tile_every) * sysm.tile_every  # the frame whose structures are shown
        for j, g in enumerate(self.reps):
            y = self.y[g][k]
            ok = np.isfinite(y)
            self.lines[g].set_ydata(y)
            wx = d[f"walkers_{g}"][k]
            wx = wx[np.isfinite(wx)] * sysm.x_scale
            self.dots[g].set_offsets(np.column_stack([wx, np.interp(wx, self.x[ok], self.y[g][k][ok])]) if len(wx)
                                     else np.zeros((0, 2)))
        y0 = self.y[self.reps[0]][k]
        ok = np.isfinite(y0)
        xs = d["pick_cv"][kt] * sysm.x_scale
        self.rings.set_offsets(np.column_stack([xs, np.interp(xs, self.x[ok], y0[ok])]))
        unit = f" {sysm.x_unit}" if sysm.x_unit else ""
        fmt = "{:.1f}" if sysm.x_scale != 1.0 else "{:.3f}"
        words = ("lowest", "highest") if sysm.tiles == "ends" else ("nearest the left well", "nearest the right well")
        for s, word in enumerate(words):
            self.tile_axes[s].set_data(np.asarray(Image.open(self.tiles.tile(kt, s)).convert("RGB")))
            self.tile_labels[s].set_text(rf"{word}: {fmt.format(xs[s])}{unit}")
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def _webp(frames: list[np.ndarray], out: Path, budget: int = 6_000_000) -> int:
    """Animated WebP at FPS, the first frame held half a second and the last two; lossy, the quality lowered until
    the file fits the budget."""
    from PIL import Image

    ims = [Image.fromarray(f) for f in frames]
    durations = [round(1000 / FPS)] * len(ims)
    durations[0], durations[-1] = 500, 2000
    for q in (70, 60, 50, 42, 35, 28):
        ims[0].save(out, save_all=True, append_images=ims[1:], duration=durations, loop=0, quality=q, method=4,
                    minimize_size=True, allow_mixed=False)
        if out.stat().st_size <= budget:
            return q
    return q


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="*", default=list(SYSTEMS), help=f"any of {', '.join(SYSTEMS)} (default: all)")
    add_root_options(ap)
    ap.add_argument("--data", type=Path, help="root of the fetched binaries (default: TPS_PAPER_DATA, else "
                                              "reproduce/data of this checkout)")
    ap.add_argument("--out", type=Path, default=HERE, help="folder of the animations (default: beside this script)")
    ap.add_argument("--recompute", action="store_true", help="rebuild the cached numbers")
    ap.add_argument("--compute-only", action="store_true", help="stop after the numbers")
    ap.add_argument("--tiles-part", help="k/n: render the k-th of n shares of the structure tiles, then stop")
    ap.add_argument("--frames-part", help="k/n: draw the k-th of n shares of the frames (kept as PNG), then stop")
    ap.add_argument("--keyframes", help="comma-separated rounds: write only these frames as PNG, for a check")
    a = ap.parse_args(argv)
    paths = PaperPaths.from_options(a)
    if a.data is not None:
        paths = paths.with_(data=a.data)
    for key in a.systems:
        sysm = SYSTEMS[key]
        cache = paths.figure1_dir / f"animation_{key}.npz"
        if a.recompute or not cache.is_file():
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, **compute(paths, sysm))
        if a.compute_only:
            continue
        with np.load(cache, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        print(f"{key} checks:", str(d["checks"]), flush=True)
        tiles = Renderer(sysm, d, paths.figure1_dir / f"animation_{key}")
        n = len(d["rounds"])
        if a.tiles_part:
            part, of = (int(v) for v in a.tiles_part.split("/"))
            tiles.ghost()
            shown = [k for k in range(n) if k % sysm.tile_every == 0 or k == n - 1]
            for k in shown[part::of]:
                for s in range(2):
                    tiles.tile(k, s)
            continue
        frames = Frames(sysm, d, tiles)
        if a.keyframes:
            from PIL import Image

            for r in (int(v) for v in a.keyframes.split(",")):
                k = int(np.argmin(np.abs(d["rounds"] - r)))
                Image.fromarray(frames.draw(k)).save(a.out / f"keyframe_{key}_{int(d['rounds'][k]):05d}.png")
            continue
        from PIL import Image

        # frames are kept as PNG beside the tiles, so that several processes can draw one system (--frames-part)
        fdir = paths.figure1_dir / f"animation_{key}" / "frames"
        fdir.mkdir(parents=True, exist_ok=True)
        todo = range(n)
        if a.frames_part:
            part, of = (int(v) for v in a.frames_part.split("/"))
            todo = range(part, n, of)
        for k in todo:
            if not (fdir / f"f{k:05d}.png").is_file():
                Image.fromarray(frames.draw(k)).save(fdir / f"f{k:05d}.png")
        if a.frames_part:
            continue
        imgs = [np.asarray(Image.open(fdir / f"f{k:05d}.png").convert("RGB")) for k in range(n)]
        a.out.mkdir(parents=True, exist_ok=True)
        q = _webp(imgs, a.out / f"{sysm.name}.webp")
        Image.fromarray(imgs[-1]).save(a.out / f"{sysm.name}.png", optimize=True)
        print(f"wrote {a.out / (sysm.name + '.webp')} ({n} frames, quality {q}) and the still", flush=True)


if __name__ == "__main__":
    main()
