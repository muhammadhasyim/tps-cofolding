"""The ensembles of the paper's cells against crystal structures: moments, flexibility, the clamp of Src, the
direction of its fluctuations, and the states of EF-Tu with GDP.

Everything that reads coordinates is written as a *pass*: an object that is told which rows of the terminal
ensemble it wants and is fed the coordinates in order (:func:`feed`), so that an ensemble too large for memory,
or one that is read as a stream, is gone through once for all passes.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis import (
    MomentAccumulator,
    ReferenceSettings,
    ReferenceState,
    ResidueMoments,
    TerminalEnsemble,
    block_of_round,
    displaced_chances,
    element_rmsds,
    flexibility,
    label_table,
    labels_of_samples,
    residue_profile,
    residues_of,
    share_along_change,
    superpose_each,
    superposition,
)
from tps_cofolding_paper.experiment.tables import CLAMP, DIRECTION, ENSEMBLES, METHODS, SEED, EnsembleTarget, basin_map
from tps_cofolding_paper.landscapes import paper_targets
from tps_cofolding_paper.settings import MissingPaperData, PaperPaths

__all__ = [
    "ClampPass",
    "MomentsPass",
    "basin_table",
    "cell_of",
    "cell_labels",
    "feed",
    "flexibility_of",
    "in_region",
    "load_moments",
    "load_states",
    "moments",
    "profile",
    "src_clamp",
    "src_direction",
    "template_ca",
]


def cell_of(target: str, method: str, paths: PaperPaths):
    """The cell of the table of cells: its stored names, its run folder and the last round analysed."""
    return paper_targets(paths.reproduce)[target].cell(method)


def template_ca(atom_index: dict[tuple[str, int, str], int], chain: str) -> dict[int, int]:
    """``residue number -> column`` of the C-alpha atoms of one chain."""
    return {r: i for (c, r, a), i in atom_index.items() if c == chain and a == "CA"}


def load_states(spec: EnsembleTarget, paths: PaperPaths, ca: dict[int, int], n_atoms: int) -> list[ReferenceState]:
    """The crystal references of a target in the atom order of the model.

    A reference kept as an array file holds all atoms; one read from the mmCIF of its entry holds the C-alpha
    atoms of the chain, matched by residue number (model = entry - offset), with alternative conformations
    removed and every other atom masked.
    """
    out = []
    for name, kind, file in spec.states:
        if kind == "bm_target":
            path = paths.bm_target(*file.split("/"))
            if not path.is_file():
                raise MissingPaperData(f"{path} is not there (the crystal {name} in the atom order of the model)")
            with np.load(path) as z:
                out.append(ReferenceState(name, np.asarray(z["x1"])[0], np.asarray(z["atom_mask"]).reshape(-1).astype(bool)))
            continue
        import gemmi

        path = paths.xtal_ref(*file.split("/"))
        if not path.is_file():
            raise MissingPaperData(f"{path} is not there (the mmCIF of PDB entry {name})")
        st = gemmi.read_structure(str(path))
        st.remove_alternative_conformations()
        x, m = np.zeros((n_atoms, 3)), np.zeros(n_atoms, bool)
        for r in st[0][spec.chain]:
            a = r.find_atom("CA", "*")
            k = r.seqid.num - spec.offset
            if a is not None and k in ca and r.het_flag == "A":
                x[ca[k]], m[ca[k]] = a.pos.tolist(), True
        out.append(ReferenceState(name, x, m))
    return out


def in_region(xy: np.ndarray, region: dict[str, list[float | None]]) -> np.ndarray:
    """Rows of ``xy`` (the two coordinates of the plane, stored units) inside a region ``{"x": [low, high],
    "y": [low, high]}``: ``low <= value < high``, an end that is ``None`` is open."""
    m = np.isfinite(xy).all(1)
    for j, ax in enumerate("xy"):
        lo, hi = region.get(ax) or [None, None]
        if lo is not None:
            m &= xy[:, j] >= lo
        if hi is not None:
            m &= xy[:, j] < hi
    return m


def cell_labels(stored_target: str, spec: EnsembleTarget, cv: np.ndarray, names: Sequence[str]) -> tuple[list[str], list[np.ndarray]]:
    """Labels of the samples of a cell: ``all``, the basins of the target's basin map, then its regions."""
    bm = basin_map(stored_target)
    labels, masks = ["all"], [np.ones(len(cv), bool)]
    if bm is None:
        if spec.regions:
            raise KeyError(f"{stored_target} has regions and no basin map that names their plane")
        return labels, masks
    xy = np.column_stack([cv[:, names.index(bm["cv_x"])], cv[:, names.index(bm["cv_y"])]])
    grid = np.asarray(bm["labels"])
    ex = np.linspace(bm["x"][0], bm["x"][1], bm["nb"] + 1)
    ey = np.linspace(bm["y"][0], bm["y"][1], bm["nb"] + 1)
    lab = labels_of_samples(xy, grid, ex, ey, outside="none")
    for k in range(1, int(grid.max()) + 1):
        labels.append(f"basin{k}")
        masks.append(lab == k)
    for name, region in spec.regions.items():
        labels.append(f"region_{name}")
        masks.append(in_region(xy, region))
    return labels, masks


class MomentsPass:
    """The moments of one cell (:class:`tps_cofolding.analysis.MomentAccumulator`), fed in order.

    ``round``, ``walker``, ``cv`` and ``names`` describe the rows of the terminal ensemble and ``atom_index`` its
    atoms. A cell of independent generation takes every row up to the analysed round with equal weight. Any other
    cell takes ``weighted``, the content of its cell file (``lw``, ``step``, ``walker``, ``cv``, ``names``): its
    samples are matched to the rows by round and walker and carry the weights of the landscapes.
    """

    def __init__(self, target: str, method: str, paths: PaperPaths, *, round: np.ndarray, walker: np.ndarray, cv: np.ndarray,
                 names: Sequence[str], atom_index: dict, weighted: dict[str, np.ndarray] | None = None,
                 settings: ReferenceSettings = ReferenceSettings()) -> None:
        self.target, self.method, self.settings = target, method, settings
        self.spec, self.cell = ENSEMBLES[target], cell_of(target, method, paths)
        names = list(names)
        if weighted is None:
            if not self.cell.independent:
                raise ValueError(f"{target}/{method} is no independent generation: pass the content of its cell file")
            self.rows = np.flatnonzero(np.asarray(round) <= self.cell.analysed_round)
            lw, step, cvs = np.zeros(len(self.rows)), np.asarray(round)[self.rows], np.asarray(cv, dtype=float)[self.rows]
            self.n_kept = len(self.rows)
        else:
            key = {(int(s), int(w)): i for i, (s, w) in enumerate(zip(weighted["step"], weighted["walker"]))}
            pairs = [(key[(int(r), int(w))], j) for j, (r, w) in enumerate(zip(round, walker)) if (int(r), int(w)) in key]
            di = np.array([p[0] for p in pairs], dtype=np.int64)
            self.rows = np.array([p[1] for p in pairs], dtype=np.int64)
            lw, step = np.asarray(weighted["lw"], dtype=float)[di], np.asarray(weighted["step"])[di]
            cvs, names = np.asarray(weighted["cv"], dtype=float)[di], [str(n) for n in weighted["names"]]
            self.n_kept = len(weighted["lw"])
        self.w = np.exp(lw - lw.max())
        self.labels, self.masks = cell_labels(self.cell.stored_target, self.spec, cvs, names)
        self.blocks = block_of_round(step, settings.n_blocks)
        ca = template_ca(atom_index, self.spec.chain)
        self.states = load_states(self.spec, paths, ca, max(atom_index.values()) + 1)
        self.acc = MomentAccumulator(self.labels, ca, residues_of(self.spec.core), residues_of(self.spec.measured), self.states, settings)
        self._held: list[np.ndarray] = []
        self._at = 0

    def add(self, lo: int, X: np.ndarray) -> None:
        """Rows ``lo`` to ``lo + len(X)`` of the ensemble."""
        a, b = np.searchsorted(self.rows, [lo, lo + len(X)])
        if b > a:
            self._held.append(np.asarray(X[self.rows[a:b] - lo], dtype=float))
        self._flush(final=False)

    def _flush(self, final: bool) -> None:
        size = self.settings.chunk
        held = np.concatenate(self._held) if self._held else np.zeros((0, 1, 3))
        while len(held) >= size or (final and len(held)):
            sl = slice(self._at, self._at + min(size, len(held)))
            self.acc.add(held[:size], self.w[sl], self.blocks[sl], [m[sl] for m in self.masks])
            self._at, held = sl.stop, held[size:]
        self._held = [held] if len(held) else []

    def finish(self) -> tuple[ResidueMoments, dict[str, Any]]:
        self._flush(final=True)
        if self._at != len(self.rows):
            raise RuntimeError(f"{self.target}/{self.method}: {self._at} of {len(self.rows)} rows were fed")
        m = self.acc.result()
        w = self.w
        summary = {"target": self.target, "method": self.method, "cell": self.cell.archived_run,
                   "estimator": "uniform" if self.cell.independent else "weights of the cell file",
                   "n_kept": int(self.n_kept), "n_joined": int(len(self.rows)), "kish_ess": float(w.sum() ** 2 / (w @ w)),
                   "labels": self.labels, "pop": {lab: float(m.S0[i].sum() / m.S0[0].sum()) for i, lab in enumerate(self.labels)},
                   "n_rows": {lab: int(mk.sum()) for lab, mk in zip(self.labels, self.masks)},
                   "frame": f"C-alpha of the core, superposed on {self.states[0].name}"}
        return m, summary


class ClampPass:
    """Src: the C-alpha RMSD of the SH3 domain, the SH2 domain and the SH2-kinase linker of every structure to
    their positions in 2SRC after superposing the kinase core, over the rows up to the analysed round."""

    def __init__(self, paths: PaperPaths, *, round: np.ndarray, atom_index: dict, reference: ResidueMoments | None = None) -> None:
        self.spec, self.cell = ENSEMBLES[CLAMP["target"]], cell_of(CLAMP["target"], "iid", paths)
        ca = template_ca(atom_index, self.spec.chain)
        if reference is None:
            (state,) = [s for s in load_states(self.spec, paths, ca, max(atom_index.values()) + 1) if s.name == CLAMP["reference"]]
            at = {r: state.xyz[i] for r, i in ca.items()}
        else:
            at = dict(zip([int(r) for r in reference.resn], reference.ref[CLAMP["reference"]]))
        core = [r for r in residues_of(self.spec.core) if r in ca]
        self.core_columns, self.core_reference = np.array([ca[r] for r in core]), np.array([at[r] for r in core])
        self.elements = {k: (np.array([ca[r] for r in residues_of(v) if r in ca]), np.array([at[r] for r in residues_of(v) if r in ca]))
                         for k, v in CLAMP["elements"].items()}
        self.n = int((np.asarray(round) <= self.cell.analysed_round).sum())
        self.rmsd = {k: np.empty(self.n) for k in self.elements}

    def add(self, lo: int, X: np.ndarray) -> None:
        hi = min(lo + len(X), self.n)
        if hi <= lo:
            return
        for k, v in element_rmsds(np.asarray(X[:hi - lo], dtype=float), self.core_columns, self.core_reference, self.elements).items():
            self.rmsd[k][lo:hi] = v

    def finish(self) -> dict[str, Any]:
        out: dict[str, Any] = {"cell": self.cell.archived_run, "n_structures": self.n,
                               "frame": f"kinase-core C-alpha superposed on {CLAMP['reference']}", "elements": {}, "displaced": {}}
        for k, v in self.rmsd.items():
            out["elements"][k] = {"rmsd_A_q01_50_99_max": [float(x) for x in np.percentile(v, [1, 50, 99, 100])]}
        for k in CLAMP["clamp"]:
            out["elements"][k]["displaced"] = {key: rec["n"] for key, rec in displaced_chances(self.rmsd[k], CLAMP["thresholds"]).items()}
        either = np.maximum(*[self.rmsd[k] for k in CLAMP["clamp"]])
        out["displaced"] = displaced_chances(either, CLAMP["thresholds"])
        return out


def feed(ensemble: TerminalEnsemble, passes: Sequence[Any], chunk: int = 2048, log: Callable[[str], None] | None = None) -> None:
    """Go through an ensemble once, giving every pass the rows ``lo`` to ``lo + chunk`` in order."""
    n, t0 = len(ensemble), time.time()
    for lo in range(0, n, chunk):
        X = ensemble.coords(np.arange(lo, min(lo + chunk, n)))
        for p in passes:
            p.add(lo, X)
        if log and (lo // chunk) % 50 == 0:
            log(f"  {min(lo + chunk, n)}/{n} rows ({time.time() - t0:.0f} s)")


def _stem(paths: PaperPaths, target: str, method: str) -> Path:
    cell = cell_of(target, method, paths)
    return paths.experiment_ensemble_dir / f"{cell.stored_target}__{cell.stored_method}"


def moments(target: str, method: str, paths: PaperPaths, log: Callable[[str], None] | None = None) -> Path:
    """Accumulate and store the moments of one cell: ``<stored target>__<stored method>.npz`` and ``.json``."""
    cell = cell_of(target, method, paths)
    ens = TerminalEnsemble(paths.run_dir(cell.archived_run))
    weighted = None
    if not cell.independent:
        with np.load(paths.cell_file(cell.stored_target, cell.stored_method), allow_pickle=False) as z:
            weighted = {k: z[k] for k in ("lw", "step", "walker", "cv", "names")}
    p = MomentsPass(target, method, paths, round=ens.round, walker=ens.walker, cv=ens.cv, names=ens.names,
                    atom_index=ens.atom_index(), weighted=weighted)
    feed(ens, [p], log=log)
    m, summary = p.finish()
    stem = _stem(paths, target, method)
    m.save(stem.with_suffix(".npz"))
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    return stem.with_suffix(".npz")


def load_moments(target: str, method: str, paths: PaperPaths) -> tuple[ResidueMoments, dict[str, Any]] | None:
    """The stored moments of a cell and their summary, or ``None`` when they were not computed."""
    stem = _stem(paths, target, method)
    if not stem.with_suffix(".npz").is_file():
        return None
    return ResidueMoments.load(stem.with_suffix(".npz")), json.loads(stem.with_suffix(".json").read_text())


def flexibility_of(target: str, paths: PaperPaths) -> dict[str, Any]:
    """RMSF against crystal displacement for every method of a target whose moments are stored
    (:func:`tps_cofolding.analysis.flexibility`), with one stream of random numbers over the methods in the
    order of :data:`~tps_cofolding_paper.experiment.tables.METHODS`."""
    spec = ENSEMBLES[target]
    rng = np.random.default_rng(SEED)
    res: dict[str, Any] = {"target": target, "methods": {}}
    for method in METHODS:
        try:
            got = load_moments(target, method, paths)
        except KeyError:
            continue
        if got is None:
            continue
        res["methods"][method] = flexibility(got[0], residues_of(spec.core), residues_of(spec.measured), rng,
                                             excluded=spec.excluded, pair=spec.pair)
    return res


def basin_table(targets: Sequence[str], paths: PaperPaths) -> dict[str, Any]:
    """Every label of every stored cell of the targets against the crystal states
    (:func:`tps_cofolding.analysis.label_table`)."""
    res: dict[str, Any] = {}
    for t in targets:
        res[t] = {}
        for method in METHODS:
            try:
                got = load_moments(t, method, paths)
            except KeyError:
                continue
            if got is None:
                continue
            m, meta = got
            res[t][method] = {"n_kept": meta["n_kept"], "kish_ess": meta["kish_ess"], "labels": label_table(m, meta["pop"], meta["n_rows"])}
    return res


def profile(target: str, paths: PaperPaths, *, rmsf_target: str | None = None, pair: tuple[str, str] | None = None) -> dict[str, Any]:
    """The curves of a per-residue panel from the cell of independent generation: residue numbers as the paper
    prints them, the displacement between the two crystals, the RMSF of the model (of ``rmsf_target`` if given)
    and, with a pair of labels, the displacement between their mean structures."""
    spec = ENSEMBLES[target]
    m = load_moments(target, "iid", paths)
    other = load_moments(rmsf_target, "iid", paths) if rmsf_target else None
    if m is None or (rmsf_target and other is None):
        raise MissingPaperData(f"the moments of {target} (or {rmsf_target}) are not stored; run the command 'moments' first")
    out = residue_profile(m[0], residues_of(spec.core), excluded=spec.excluded, pair=pair or spec.pair, rmsf_of=other[0] if other else None)
    out["resn"] = out["resn"] + spec.offset
    return out


def src_clamp(paths: PaperPaths, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """How often the model's Src releases its SH3-SH2 clamp (:class:`ClampPass` over the terminal ensemble)."""
    cell = cell_of(CLAMP["target"], "iid", paths)
    ens = TerminalEnsemble(paths.run_dir(cell.archived_run))
    p = ClampPass(paths, round=ens.round, atom_index=ens.atom_index())
    feed(ens, [p], chunk=4096, log=log)
    return p.finish()


def dumped_coordinates(run_dir: Path) -> np.ndarray:
    """Coordinates of the structures of replica 0 that a run dumped at its checkpoints, in the order of the
    checkpoints, from the array files beside the dumped structures."""
    import glob

    files = sorted(glob.glob(str(run_dir / "checkpoints" / "step_*" / "structures" / "all_walkers.npz")))
    if not files:
        raise MissingPaperData(f"{run_dir} holds no dumped structures")
    parts = []
    for f in files:
        with np.load(f) as z:
            parts.append(z["coords"][z["replica_idx"] == 0])
    return np.concatenate(parts).astype(float)


def src_direction(paths: PaperPaths) -> dict[str, Any]:
    """Whether the fluctuations of Src inside its basin point along the change from 2SRC to 1Y57: the dumped
    structures of independent generation, superposed on the kinase core
    (:func:`tps_cofolding.analysis.share_along_change`)."""
    from tps_cofolding.analysis import dumped_structures

    target = DIRECTION["target"]
    spec, cell = ENSEMBLES[target], cell_of(target, "iid", paths)
    got = load_moments(target, "iid", paths)
    if got is None:
        raise MissingPaperData(f"the moments of {target} are not stored; run the command 'moments' first")
    m = got[0]
    a, b = m.states[:2]
    ok = m.refmask[a] & m.refmask[b] & ~np.isin(m.resn, list(spec.excluded.get(a, ())))
    core = ok & np.isin(m.resn, residues_of(spec.core))
    xa, xb = m.ref[a].astype(float), m.ref[b].astype(float)
    R, t = superposition(xb[core], xa[core])
    xb = xb @ R.T + t
    run = paths.run_dir(cell.archived_run)
    X = dumped_coordinates(run)
    template = TerminalEnsemble.__new__(TerminalEnsemble)
    template.template = dumped_structures(run)[0]
    ca = template_ca(template.atom_index(), spec.chain)
    C = superpose_each(X[:, [ca[int(r)] for r in m.resn]], core, xa)
    out: dict[str, Any] = {"n_structures": int(len(C)), "frame": f"kinase core of {a}", "c_src_numbering": f"model + {spec.offset}", "parts": {}}
    rng = np.random.default_rng(DIRECTION["seed"])
    for name, spans in DIRECTION["parts"].items():
        out["parts"][name] = share_along_change(C, xa, xb, ok & np.isin(m.resn, residues_of(spans)), rng)
    return out
