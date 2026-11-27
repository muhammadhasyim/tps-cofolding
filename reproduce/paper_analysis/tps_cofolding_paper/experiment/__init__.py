"""The model against experiment and against its training set.

``tables``     the targets with their crystal references, cores and regions; the measured equilibria; the tables
               of deposited p38alpha entries and chains shipped with the package;
``ensembles``  the ensembles against crystal structures: per-residue moments, flexibility against the crystal
               displacement, the clamp of Src and the direction of its fluctuations;
``equilibria`` the states of EF-Tu with GDP and the table of measured equilibria;
``training``   the states of the model against structures deposited before the training cutoff;
``pockets``    ligand poses and side-chain rotamers of p38alpha against its crystals;
``driver``     the command line.

What has to be fetched, all below the ``data`` root of :class:`~tps_cofolding_paper.settings.PaperPaths`:

``bm_targets/pilot/``   the crystals 1EXM and 1TUI (EF-Tu) and 2SRC and 1Y57 (Src) in the atom order of the model
                        (``cryptic_apo_native_x1.npz``, ``cryptic_gdp_form_native_x1.npz``,
                        ``kinase_dfg_in_native_x1.npz``, ``kinase_dfg_out_native_x1.npz``), from the binaries of
                        the reproduction;
``xtal_refs/``          ``1A9U.cif`` and ``3HVC.cif``, the mmCIF files of these PDB entries
                        (``https://files.rcsb.org/download/<entry>.cif``), and from the binaries of the
                        reproduction the crystal poses of 4-FPP in 2P5A (``twosite_p38_gg5/``) and of SB203580
                        in 1A9U (``mdd_1a9u_sb2/``);
``sucos_refs/``         ``7xlp__1__1.A__1.B.rnp_neighbours.csv``, the training systems that the Runs N' Poses
                        dataset lists as similar to 7XLP (a table derived from that dataset: its licence governs
                        redistribution);
``deposited/``          written by the command ``fetch-chains``: the entities found by the sequence search of the
                        RCSB and the C-alpha atoms of their chains.

The command ``mek1-scan`` fetches about 2,700 PDB entries into the cache of
:mod:`tps_cofolding.cvs.sucos.reference` (``$TPS_SUCOS_CACHE``). Entries of the PDB are in the public
domain. Three tables derived from PDB entries are shipped with the package: ``basin_maps.json`` (the basin labels
of each target's plane at the time of the comparison), ``p38_survey.tsv`` and ``p38_tyr35_chains.tsv``; the
measurements that fill the last two (which molecule sits in which pocket, where the Tyr35 hydroxyl lies) are not
recomputed by this package.

The terminal ensembles of the cells are read from the ``runs`` root. The copies of the ensembles of independent
generation of Src and of nucleotide-free EF-Tu in the public dataset hold values that are not numbers after
about the first hundred thousand structures, so ``moments`` and ``src-clamp`` cannot be recomputed from them in
full; the stored moments of these two cells are part of the analysis products.
"""
from tps_cofolding_paper.experiment.ensembles import (
    ClampPass,
    MomentsPass,
    basin_table,
    feed,
    flexibility_of,
    load_moments,
    moments,
    profile,
    src_clamp,
    src_direction,
)
from tps_cofolding_paper.experiment.equilibria import eftu_gdp_states, equilibria, measured_penalty
from tps_cofolding_paper.experiment.pockets import p38_poses, pose_rmsds, pose_statistics, rotamer_wells, rotamers
from tps_cofolding_paper.experiment.tables import CLAMP, CUTOFF, DEPOSITED, DIRECTION, ENSEMBLES, EQUILIBRIA, MEK1, P38_POCKETS, ROTAMERS, TYR35
from tps_cofolding_paper.experiment.training import (
    NearestPass,
    deposited_chains,
    deposited_states,
    fetch_chains,
    mek1_report,
    mek1_scan,
    mek1_score,
    p38_precedents,
    tyr35_census,
)

__all__ = [
    "CLAMP", "CUTOFF", "DEPOSITED", "DIRECTION", "ENSEMBLES", "EQUILIBRIA", "MEK1", "P38_POCKETS", "ROTAMERS", "TYR35",
    "ClampPass", "MomentsPass", "NearestPass", "basin_table", "deposited_chains", "deposited_states", "eftu_gdp_states",
    "equilibria", "feed", "fetch_chains", "flexibility_of", "load_moments", "measured_penalty", "mek1_report", "mek1_scan",
    "mek1_score", "moments", "p38_poses", "p38_precedents", "pose_rmsds", "pose_statistics", "profile", "rotamer_wells",
    "rotamers", "src_clamp", "src_direction", "tyr35_census",
]
