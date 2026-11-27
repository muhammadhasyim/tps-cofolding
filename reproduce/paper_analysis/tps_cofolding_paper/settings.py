"""Where the paper's data live: one small object that every paper module takes.

Nothing in the paper package knows a location by itself. A :class:`PaperPaths` names a few roots and, under them,
the folders of each kind of product; point the roots at fetched data and the names at whatever the folders are
called there (a name may also be an absolute path).

Roots:

    analysis      analysis products, one named folder per kind (below)
    runs          output trees of the sampler: the run folders of the cells and the pools of generated structures
    reproduce     the reproduction inputs, the folder that holds ``index.yaml`` and ``campaigns/``; paths in the
                  index are resolved against its parent; default the ``reproduce`` folder of the checkout this
                  package sits in
    data          fetched binaries of the reproduction (``bm_targets/``, ``xtal_refs/``, ``sucos_refs/``,
                  ``deposited/``); default ``reproduce/data`` of the checkout
    forcefields   extra force-field parameters; default ``reproduce/inputs/forcefields`` of the checkout
    campaigns     the run definitions of the paper's cells; default ``reproduce/campaigns`` of the checkout
    boltz_mols    the ligand-template folder of Boltz (one pickled molecule per chemical component)

Folders under ``analysis`` (field, default name, content):

    landscapes            ``landscape_states``            the landscape documents ``<name>.json`` (states, edges with
                                                          their strings), their surfaces ``<name>_surface.npz``, the
                                                          representative structures ``structures/<name>_<mark>.cif``
                                                          and their documents ``<name>_structures.json``
    cells                 ``landscape_cells``             the weighted samples of every cell of the landscapes,
                                                          ``<target>__<method>.npz``
    methods_comparison    ``methods_comparison``          histories, scores and laws of the comparison of methods
    figure1               ``figure1``                     the numbers behind the sampling panels of the first figure
    insets                ``paper_insets/structures``     representative structures drawn in the paper's insets,
                                                          ``<target>_*.cif``
    eftu_planes           ``eftu_expanded``               the EF-Tu planes: ``<plane>.json``,
                                                          ``<plane>_structures.json``, ``<plane>_route.json``
    eftu_structures       ``eftu_complexes/structures``   structures of the EF-Tu planes, ``<plane>_*.cif``
    energetics            ``energetics_freeze``           AMARO force and Laplacian terms of the structures of a
                                                          cell, ``<target>/<cell>/amaro.npz``
    experiment_ensembles  ``experiment_check/ensembles``  ensembles with their crystal references,
                                                          ``<target>__<method>.npz``
    output                ``adiabatic_mapping``           what the adiabatic-mapping drivers write
    chignolin_misfold     ``chignolin_misfold``           the misfolded hairpin of chignolin: features of the dumped
                                                          structures, the mark, the samples with the ring distance
                                                          and the landscape on it in ``landscape/``
    runs_n_poses          ``runs_n_poses``                the Runs N' Poses complexes: per-sample scores with the
                                                          step of the pocket coverage, the landscapes with every
                                                          sample spread over one count
    handedness            ``handedness``                  handedness of the generated ligands against their crystal
                                                          copies
    experiment            ``experiment_check``            the model against crystals and deposited structures:
                                                          ``flexibility/<target>.json``, ``basin_table.json``,
                                                          ``profiles/<target>.npz``, ``src_clamp.json``,
                                                          ``src_direction/src_direction.json``,
                                                          ``eftu_gdp_states.json``, ``training/<target>.json``,
                                                          ``equilibria.json``
    mek1_precedents       ``mek1_precedents``             training ligands in the pocket of MAP2K1: ``scan.csv``,
                                                          ``ligands.npz``, ``frame.json``, ``scores.json``,
                                                          ``report.json``
    p38_pockets           ``p38_pockets``                 ligand poses and rotamers of the dumped structures of
                                                          p38alpha: ``<target>.npz``, ``report.json``

Folders under ``runs``: ``matrix_cells``, ``eftu_cells`` and ``rnp_cells``, the trees whose cells dumped the pools
of structures. The run folder of a cell of the landscapes is named in full by the table of cells
(:meth:`PaperPaths.run_dir`).

:meth:`PaperPaths.from_env` reads each field from the environment variable ``TPS_PAPER_<FIELD>`` (for instance
``TPS_PAPER_ANALYSIS``, ``TPS_PAPER_RUNS``, ``TPS_PAPER_BOLTZ_MOLS``, ``TPS_PAPER_EFTU_PLANES``). The command lines
of the package take the roots ``--runs``, ``--analysis`` and ``--reproduce`` on top of that
(:func:`add_root_options`, :meth:`PaperPaths.from_options`). A root that a calculation needs and that was not set
raises :class:`MissingPaperData`.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

#: ``reproduce`` of the checkout that holds this package (<checkout>/reproduce/paper_analysis/tps_cofolding_paper)
_REPRODUCE = Path(__file__).resolve().parents[2]


class MissingPaperData(FileNotFoundError):
    """A root of :class:`PaperPaths` that a calculation needs was not set, or a product is not there."""


@dataclass(frozen=True)
class PaperPaths:
    analysis: Path | None = None
    data: Path = _REPRODUCE / "data"
    runs: Path | None = None
    forcefields: Path = _REPRODUCE / "inputs" / "forcefields"
    campaigns: Path = _REPRODUCE / "campaigns"
    boltz_mols: Path | None = None
    reproduce: Path = _REPRODUCE
    # folders under ``analysis``
    landscapes: str = "landscape_states"
    cells: str = "landscape_cells"
    methods_comparison: str = "methods_comparison"
    figure1: str = "figure1"
    insets: str = "paper_insets/structures"
    eftu_planes: str = "eftu_expanded"
    eftu_structures: str = "eftu_complexes/structures"
    energetics: str = "energetics_freeze"
    experiment_ensembles: str = "experiment_check/ensembles"
    output: str = "adiabatic_mapping"
    chignolin_misfold: str = "chignolin_misfold"
    runs_n_poses: str = "runs_n_poses"
    handedness: str = "handedness"
    experiment: str = "experiment_check"
    mek1_precedents: str = "mek1_precedents"
    p38_pockets: str = "p38_pockets"
    # folders under ``runs``
    matrix_cells: str = "ablation_5x11_af3"
    eftu_cells: str = "eftu_switch_af3"
    rnp_cells: str = "rnp_duality_af3_exact"

    @classmethod
    def from_env(cls, **overrides) -> PaperPaths:
        """Fields from ``TPS_PAPER_<FIELD>`` where set, then ``overrides``."""
        values: dict = {}
        for f in fields(cls):
            raw = os.environ.get(f"TPS_PAPER_{f.name.upper()}")
            if raw:
                values[f.name] = raw if f.type == "str" else Path(raw).expanduser()
        values.update(overrides)
        return cls(**values)

    @classmethod
    def from_options(cls, options: argparse.Namespace) -> PaperPaths:
        """:meth:`from_env`, then the roots given on a command line (see :func:`add_root_options`)."""
        given = {name: getattr(options, name, None) for name in ("runs", "analysis", "reproduce")}
        return cls.from_env(**{name: value for name, value in given.items() if value is not None})

    def with_(self, **changes) -> PaperPaths:
        return replace(self, **changes)

    # -- roots ----------------------------------------------------------------------------------------------------
    def _root(self, name: str) -> Path:
        value = getattr(self, name)
        if value is None:
            raise MissingPaperData(
                f"PaperPaths.{name} is not set; give it or set the environment variable TPS_PAPER_{name.upper()}"
            )
        return Path(value)

    # -- analysis products ----------------------------------------------------------------------------------------
    @property
    def landscape_dir(self) -> Path:
        """Landscape documents ``<name>.json`` (states, edges with their strings), their surfaces
        ``<name>_surface.npz`` and ``structures/``."""
        return self._root("analysis") / self.landscapes

    def document(self, name: str) -> Path:
        """The landscape document called ``name``."""
        return self.landscape_dir / f"{name}.json"

    def surface(self, name: str) -> Path:
        """The surface file that belongs to the landscape document called ``name``."""
        return self.landscape_dir / f"{name}_surface.npz"

    @property
    def cell_dir(self) -> Path:
        """The cell files of the landscapes."""
        return self._root("analysis") / self.cells

    def cell_file(self, stored_target: str, stored_method: str) -> Path:
        """The file holding the weighted samples of one cell."""
        return self.cell_dir / f"{stored_target}__{stored_method}.npz"

    @property
    def methods_comparison_dir(self) -> Path:
        """Everything the comparison of methods writes: ``histories/``, ``scores/``, the documents of the laws."""
        return self._root("analysis") / self.methods_comparison

    @property
    def figure1_dir(self) -> Path:
        """The arrays of the stages of the first figure and ``figure1.json``."""
        return self._root("analysis") / self.figure1

    @property
    def inset_dir(self) -> Path:
        return self._root("analysis") / self.insets

    @property
    def eftu_plane_dir(self) -> Path:
        """The EF-Tu planes: ``<plane>.json``, ``<plane>_structures.json``, ``<plane>_route.json``."""
        return self._root("analysis") / self.eftu_planes

    @property
    def eftu_structure_dir(self) -> Path:
        return self._root("analysis") / self.eftu_structures

    @property
    def energetics_dir(self) -> Path:
        return self._root("analysis") / self.energetics

    @property
    def experiment_ensemble_dir(self) -> Path:
        return self._root("analysis") / self.experiment_ensembles

    @property
    def output_dir(self) -> Path:
        """Where the adiabatic-mapping drivers write: ``<system>/<amber|amaro>/rep<k>.npz`` and so on."""
        return self._root("analysis") / self.output

    @property
    def chignolin_misfold_dir(self) -> Path:
        """The misfolded hairpin of chignolin: ``features.csv``, ``misfold_mark.json``, ``samples_<method>.npz``,
        ``ring_section.json`` and the landscape with the ring distance in ``landscape/``."""
        return self._root("analysis") / self.chignolin_misfold

    @property
    def runs_n_poses_dir(self) -> Path:
        """The Runs N' Poses complexes: ``<target>_scores.npz``, ``<target>_spread.json`` and
        ``<target>_spread_surface.npz``."""
        return self._root("analysis") / self.runs_n_poses

    @property
    def handedness_dir(self) -> Path:
        """Handedness of generated ligands: ``<ligand>.json`` and ``census.json``."""
        return self._root("analysis") / self.handedness

    @property
    def experiment_dir(self) -> Path:
        """The model against crystals and deposited structures (everything but the moments of the ensembles, which
        are in :attr:`experiment_ensemble_dir`)."""
        return self._root("analysis") / self.experiment

    @property
    def mek1_precedent_dir(self) -> Path:
        """Training ligands carried into the pocket of MAP2K1 and how close they come to the two poses of FZC."""
        return self._root("analysis") / self.mek1_precedents

    @property
    def p38_pocket_dir(self) -> Path:
        """Ligand poses and side-chain rotamers of the dumped structures of p38alpha."""
        return self._root("analysis") / self.p38_pockets

    def structure(self, name: str, mark: str) -> Path:
        """The representative structure of one mark of the landscape called ``name``."""
        return self.landscape_dir / "structures" / f"{name}_{mark}.cif"

    def structures_document(self, name: str) -> Path:
        """The document that says which structure stands for every mark of the landscape called ``name``."""
        return self.landscape_dir / f"{name}_structures.json"

    def relative_to_analysis(self, path: Path) -> str:
        """``path`` as documents name it: relative to the root of the analysis products where it lies below."""
        root = self._root("analysis")
        return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)

    # -- fetched data ---------------------------------------------------------------------------------------------
    def bm_target(self, *parts: str) -> Path:
        return Path(self.data).joinpath("bm_targets", *parts)

    def xtal_ref(self, *parts: str) -> Path:
        return Path(self.data).joinpath("xtal_refs", *parts)

    def sucos_ref(self, *parts: str) -> Path:
        return Path(self.data).joinpath("sucos_refs", *parts)

    def deposited(self, *parts: str) -> Path:
        """Deposited structures fetched for the comparison with the training set (``deposited/<target>_ca/``,
        ``deposited/<target>_entities.json``, ``deposited/entries/``)."""
        return Path(self.data).joinpath("deposited", *parts)

    # -- reproduction inputs --------------------------------------------------------------------------------------
    def indexed(self, relative: str | Path) -> Path:
        """A file named in ``index.yaml`` (the campaign of a cell); the index names it from the parent of
        ``reproduce``."""
        return self._root("reproduce").parent / relative

    # -- sampler outputs ------------------------------------------------------------------------------------------
    def run_dir(self, archived_run: str | Path) -> Path:
        """The run folder of a cell, which the tables of cells name below ``runs``."""
        return self._root("runs") / archived_run

    def tree_run(self, tree: str, target: str, method: str = "iid") -> Path:
        """The run folder of a cell of one of the trees ``"matrix_cells"``, ``"eftu_cells"`` or ``"rnp_cells"``."""
        return self._root("runs") / getattr(self, tree) / target / method

    def cell_structures(self, tree: str, target: str, method: str = "iid") -> str:
        """Glob pattern of the structures a cell dumped for replica 0: ``tree`` is ``"matrix_cells"``,
        ``"eftu_cells"`` or ``"rnp_cells"``."""
        return str(self._root("runs") / getattr(self, tree) / target / method / "checkpoints" / "step_*" / "structures" / "r000_w*.cif")

    def pool(self, tree: str, target: str, method: str = "iid") -> list[str]:
        """The files of :meth:`cell_structures`, sorted; empty when ``runs`` is not set."""
        import glob

        return sorted(glob.glob(self.cell_structures(tree, target, method))) if self.runs is not None else []

    # -- force-field inputs ---------------------------------------------------------------------------------------
    @property
    def eftu_forcefield_dir(self) -> Path:
        return Path(self.forcefields) / "eftu"

    def find_structure(self, raw: str | Path) -> Path:
        """A structure file named in a document, wherever the products now are.

        Documents written during the analysis name their structures by the path they had then. The file is looked
        for as given, then under ``analysis`` and ``runs`` by ever shorter tails of that path, then by its file
        name in the structure folders. Returns the path as given when nothing is found.
        """
        p = Path(raw)
        if p.exists():
            return p
        roots = [Path(r) for r in (self.analysis, self.runs) if r is not None]
        parts = p.parts
        for k in range(len(parts)):
            for root in roots:
                cand = root.joinpath(*parts[k:])
                if cand.exists():
                    return cand
        if self.analysis is not None:
            # The structures of the EF-Tu planes first: the documents name them there, and an older generation of
            # files with the same names sits in ``eftu_structures``.
            for folder in (self.eftu_plane_dir / "structures", self.eftu_structure_dir, self.landscape_dir / "structures",
                           self.inset_dir):
                cand = folder / p.name
                if cand.exists():
                    return cand
        return p


def add_root_options(parser: argparse.ArgumentParser) -> None:
    """Add ``--runs``, ``--analysis`` and ``--reproduce`` to a command line; :meth:`PaperPaths.from_options` reads
    them. Each is optional and falls back on its environment variable."""
    parser.add_argument("--runs", type=Path, help="root of the run outputs (default: TPS_PAPER_RUNS)")
    parser.add_argument("--analysis", type=Path, help="root of the analysis products (default: TPS_PAPER_ANALYSIS)")
    parser.add_argument("--reproduce", type=Path,
                        help="folder holding index.yaml and campaigns/ (default: TPS_PAPER_REPRODUCE, else the "
                             "reproduce folder of this checkout)")
