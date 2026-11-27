"""Preparation of the fetched inputs under ``reproduce/data``: prepared model inputs and reference coordinates.

The runs read binaries that are fetched, not kept in git (``reproduce/data/<kind>/...``). The modules here are
the scripts that built them, so each file can be rebuilt from its sources and checked against the fetched copy:

    boltz_prep            boltz_prep/<group>/boltz_prep_<stem>/   Boltz-2 preprocessing of reproduce/inputs/boltz
    native_refs           bm_targets/{pilot,hero,twosite}/*_native_x1.npz and the two frame files (JSON)
    mdd_bound_reference   bm_targets/mdd/1a9u_bound_native_x1.npz, the p38alpha bound reference in the live layout
    crystal_refs          xtal_refs/<system>/reference*.npz of MAP2K1, p38alpha, Runs N' Poses and the two-site study
    eftu_refs             xtal_refs/eftu_switch/*.npz, the ligand and tRNA references of the EF-Tu input study
    sucos_bundles         sucos_refs/<system>/boltz2.json, the SuCOS reference bundles of the Runs N' Poses cells

Each module's docstring names what it writes, what it reads and the command (``python -m reproduce.prepare.<name>``,
run from the repository root). Crystal structures are read from a folder given on the command line and fetched
from the RCSB when missing.
"""
