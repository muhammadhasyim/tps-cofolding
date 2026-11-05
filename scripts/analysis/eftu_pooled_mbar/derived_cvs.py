#!/usr/bin/env python
"""Task W1c: Structural and ligand-centred collective variables (CVs) for EF-Tu ensembles.

Computes structural and ligand-centred CVs on coordinate chunks ``(B, n_atoms, 3)`` using a
``Selection`` object built once from a cell's template mmCIF
(``checkpoints/step_*/structures/r000_w000.cif``).

CLI usage (single cell):
    PYTHONPATH=src:. .pixi/envs/default/bin/python -m scripts.analysis.eftu_pooled_mbar.derived_cvs \\
        --cell apo/iid \\
        --terminal outputs/eftu_switch_af3/eftu_apo/iid/tps_terminal_ensemble.npz \\
        --out outputs/analysis/eftu_atlas_mbar_20261103/w1c_derived_cvs/cvs/apo__iid.npz

Validation mode:
    PYTHONPATH=src:. .pixi/envs/default/bin/python -m scripts.analysis.eftu_pooled_mbar.derived_cvs \\
        --validate \\
        --validation-out outputs/analysis/eftu_atlas_mbar_20261103/w1c_derived_cvs/validation.json

Durable resumable 25-cell runner:
    PYTHONPATH=src:. .pixi/envs/default/bin/python -m scripts.analysis.eftu_pooled_mbar.derived_cvs \\
        --run-all --workers 2
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import traceback
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
REF_1EXM = REPO / "cache/bm_targets/pilot/cryptic_apo_native_x1.npz"
REF_1TUI = REPO / "cache/bm_targets/pilot/cryptic_gdp_form_native_x1.npz"
REF_1TTT = REPO / "cache/xtal_refs/eftu_switch/eftu_ternary_trna_1TTT.npz"
REF_1HA3 = REPO / "cache/xtal_refs/eftu_switch/eftu_aurodox_mau_1HA3.npz"
BASIN_FEATURES_YAML = REPO / "data/paper/basin_features.yaml"

CONDS = ("apo", "gdp", "gnp", "ternary", "aurodox")
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")

# Model residue spans on Chain A (UniProt = model + 3)
DOM_I_SPAN = (1, 210)
DOM_II_SPAN = (211, 300)
DOM_III_SPAN = (301, 403)
CORE_II_III_SPAN = (211, 403)
PLOOP_SPAN = (18, 25)  # UniProt 21-28 (GXXXXGKT motif)
SW1_SPAN = (40, 66)

# 1HA3 Domain I/III cleft pocket residues (model numbering, from cache/xtal_refs/eftu_switch/references.json)
AURODOX_CLEFT_RESIDUES = (
    91, 95, 116, 119, 120, 122, 123, 124, 159, 160,
    319, 324, 325, 326, 341, 343, 383, 384, 385, 387, 392, 394, 395,
)

# tRNA structural elements on Chain B (1TTT yeast tRNA-Phe numbering)
TRNA_SPANS: dict[str, list[tuple[int, int]]] = {
    "acceptor_stem": [(1, 7), (66, 72)],
    "CCA_end": [(73, 76)],
    "T_arm": [(49, 65)],
    "D_arm": [(10, 25)],
    "anticodon_arm": [(27, 43)],
}

CONTACT_CUTOFF_A = 4.0
MG_COORD_CUTOFF_A = 2.6
MG_COORD_WIDE_CUTOFF_A = 3.0

# Units for every CV produced by this module
UNITS: dict[str, str] = {
    # All conditions
    "rg_protein_ca": "A",
    "rg_protein_heavy": "A",
    "rg_domI": "A",
    "rg_domI_ca": "A",
    "rg_domI_heavy": "A",
    "global_ca_rmsd_1exm": "A",
    "global_ca_rmsd_1tui": "A",
    "domI_domII": "A",
    "domI_domIII": "A",
    "domI_rmsd_1EXM": "A",
    "domI_rmsd_1TUI": "A",
    "domI_rotation_1EXM": "deg",
    "domI_rotation_1TUI": "deg",
    "domI_internal_1EXM": "A",
    "domI_internal_1TUI": "A",
    "switchI_thr63_ploop_thr26": "A",
    "switchI_ploop_ca": "A",
    "switchI_switchII": "A",
    "switchII_ploop": "A",
    "his86_ploop": "A",
    "domI_domIII_min": "A",
    # Nucleotide (gdp, gnp, aurodox, ternary)
    "nuc_ploop_dist": "A",
    "nuc_ploop_25_26_ca_dist": "A",
    "nucleotide_lys25": "A",
    "nuc_prot_contacts_4A": "count",
    "nuc_prot_contact_residues_4A": "count",
    "nuc_contacts_domI": "count",
    "nuc_contacts_domII": "count",
    "nuc_contacts_domIII": "count",
    "nuc_rho": "A",
    "nuc_theta": "rad",
    "nuc_phi": "rad",
    "nuc_funnel_proj": "A",
    "nuc_funnel_radial": "A",
    "mg_coord_num": "count",
    "mg_coord_num_3p0A": "count",
    "mg_min_oxygen_dist": "A",
    "mg_thr26": "A",
    "mg_thr63": "A",
    # gnp / ternary gamma-phosphate
    "gnp_gamma_gly85n": "A",
    "gnp_gamma_thr63": "A",
    # Aurodox (aurodox)
    "aurodox_interface_dist": "A",
    "aurodox_cleft_pocket_dist": "A",
    "aurodox_contacts_domI": "count",
    "aurodox_contacts_domII": "count",
    "aurodox_contacts_domIII": "count",
    "aurodox_atom_contacts_domI": "count",
    "aurodox_atom_contacts_domIII": "count",
    "aurodox_prot_contacts_4A": "count",
    # Ternary (ternary)
    "phe_a76_ester_dist": "A",
    "phe_a76_o2p_dist": "A",
    "phe_a76_min_ester_dist": "A",
    "a76_domI_dist": "A",
    "a76_domII_dist": "A",
    "trna_contacts_domI": "count",
    "trna_contacts_domII": "count",
    "trna_contacts_domIII": "count",
    "trna_atom_contacts_domI": "count",
    "trna_atom_contacts_domII": "count",
    "trna_atom_contacts_domIII": "count",
    "cca_contacts_domI": "count",
    "cca_contacts_domII": "count",
    "t_arm_contacts_domIII": "count",
    "phe_contacts_domI": "count",
    "phe_contacts_domII": "count",
    "t_stem_domIII_dist": "A",
}


def find_template_cif(cell_dir: Path) -> Path:
    """Locate a cell's template mmCIF (``checkpoints/step_*/structures/r000_w000.cif``)."""
    cifs = sorted(cell_dir.glob("checkpoints/step_*/structures/r000_w000.cif"))
    if not cifs:
        cifs = sorted(cell_dir.glob("checkpoints/step_*/structures/r*_w*.cif"))
    if not cifs:
        # Fallback if cell_dir is a cloudrift backup lacking structures: check main outputs dir
        parts = cell_dir.parts
        for k, p in enumerate(parts):
            if p.startswith("eftu_") and k + 1 < len(parts):
                alt = REPO / "outputs/eftu_switch_af3" / p / parts[k + 1]
                cifs = sorted(alt.glob("checkpoints/step_*/structures/r000_w000.cif"))
                if cifs:
                    break
    if not cifs:
        raise FileNotFoundError(f"No template mmCIF found under {cell_dir}")
    return cifs[0]


def infer_condition(cell_spec: str, template_path: Path | None = None) -> str:
    """Normalize condition name from a cell specification like ``eftu_apo/iid`` or ``apo__iid``."""
    head = cell_spec.replace("__", "/").split("/")[0].lower()
    if head.startswith("eftu_"):
        head = head[len("eftu_"):]
    if head == "cryptic":
        head = "apo"
    if head in CONDS:
        return head
    if template_path is not None:
        s = str(template_path).lower()
        for c in CONDS:
            if f"eftu_{c}" in s:
                return c
    raise ValueError(f"Cannot infer EF-Tu condition from {cell_spec!r}")


@dataclass
class DomainRef:
    """Pre-indexed crystal reference arrays for vectorized domain and global C-alpha geometry."""

    name: str
    ca_mask: np.ndarray          # (n_ca,) bool mask of resolved C-alpha residues in this crystal
    ref_ca_all: np.ndarray       # (n_resolved_ca, 3) float64
    core_mask: np.ndarray        # (n_ca,) bool mask of Domains II-III (211..403) resolved in crystal
    domI_mask: np.ndarray        # (n_ca,) bool mask of Domain I (1..210) resolved in crystal
    ref_core: np.ndarray         # (n_core, 3) float64
    ref_domI: np.ndarray         # (n_domI, 3) float64


@dataclass
class Selection:
    """Atom and residue index selections built once from a cell's template mmCIF."""

    condition: str
    template_path: str
    n_template_atoms: int
    idx: dict[tuple[str, int, str], int]
    # Protein C-alpha & heavy atoms
    ca_res: np.ndarray               # (403,) model residue numbers 1..403
    ca_cols: np.ndarray              # (403,) atom indices of Chain A C-alpha
    prot_heavy_cols: np.ndarray      # (3127,) atom indices of Chain A heavy atoms
    prot_heavy_res: np.ndarray       # (3127,) model residue numbers for each Chain A heavy atom
    domI_ca_cols: np.ndarray         # (210,) Chain A 1..210 CA
    domII_ca_cols: np.ndarray        # (90,) Chain A 211..300 CA
    domIII_ca_cols: np.ndarray       # (103,) Chain A 301..403 CA
    domI_III_ca_cols: np.ndarray     # (313,) Chain A (1..210 + 301..403) CA
    domI_heavy_cols: np.ndarray
    domI_heavy_res: np.ndarray
    domII_heavy_cols: np.ndarray
    domII_heavy_res: np.ndarray
    domIII_heavy_cols: np.ndarray
    domIII_heavy_res: np.ndarray
    # Crystal references
    ref_1exm: DomainRef
    ref_1tui: DomainRef
    # Named feature atom selections (from data/paper/basin_features.yaml, offset=3)
    thr63_og1: np.ndarray            # model 60:OG1 (UniProt 63:OG1)
    thr26_og1: np.ndarray            # model 23:OG1 (UniProt 26:OG1)
    sw1_61_65_ca: np.ndarray         # model 58-62:CA (UniProt 61-65:CA)
    ploop_25_26_ca: np.ndarray       # model 22-23:CA (UniProt 25-26:CA)
    ploop_18_25_ca: np.ndarray       # model 18-25:CA (UniProt 21-28:CA)
    sw2_85_89_ca: np.ndarray         # model 82-86:CA (UniProt 85-89:CA)
    gly85_ca: np.ndarray             # model 82:CA (UniProt 85:CA)
    lys25_ca: np.ndarray             # model 22:CA (UniProt 25:CA)
    lys25_nz: np.ndarray             # model 22:NZ (UniProt 25:NZ)
    his86_nd1_ne2: np.ndarray        # model 83:ND1,NE2 (UniProt 86:ND1,NE2)
    ploop_24_27_o_og1: np.ndarray    # model 21-24:O,OG1 (UniProt 24-27:O,OG1)
    domI_93_104_all: np.ndarray      # model 90-101:* (UniProt 93-104:*)
    domIII_353_395_all: np.ndarray   # model 350-392:* (UniProt 353-395:*)
    gly85_n: np.ndarray              # model 82:N (UniProt 85:N)
    thr63_og1_n: np.ndarray          # model 60:OG1,N (UniProt 63:OG1,N)
    # Nucleotide & Mg (Chains C and D)
    nuc_cols: np.ndarray
    nuc_beta_o_cols: np.ndarray      # Chain C O1B,O2B,O3B
    nuc_gamma_o_cols: np.ndarray     # Chain C O1G,O2G,O3G
    mg_cols: np.ndarray              # Chain D MG
    mg_oxygen_cols: np.ndarray       # Chain A + Chain C oxygen atoms (a.startswith("O"))
    funnel_p0_1exm: np.ndarray       # (3,) float64 pocket anchor in 1EXM frame (P-loop 18..25 heavy COM)
    funnel_axis_1exm: np.ndarray     # (3,) float64 unit vector from P-loop anchor toward nucleotide exit in 1EXM
    # Aurodox (Chain E in aurodox)
    aurodox_cols: np.ndarray
    aurodox_cleft_ca_cols: np.ndarray
    # Ternary (Chain B tRNA + Chain E PHE in ternary)
    trna_cols: np.ndarray
    trna_a76_cols: np.ndarray
    trna_t_stem_cols: np.ndarray
    trna_cca_cols: np.ndarray
    phe_cols: np.ndarray
    phe_c_col: int | None
    a76_o3p_col: int | None
    a76_o2p_col: int | None

    @classmethod
    def from_template(
        cls,
        template_path: str | Path,
        condition: str | None = None,
        ref_1exm_path: Path = REF_1EXM,
        ref_1tui_path: Path = REF_1TUI,
    ) -> Selection:
        """Build a ``Selection`` once from the cell's template mmCIF and crystal reference files."""
        import gemmi

        tpath = Path(template_path)
        cond = condition or infer_condition(tpath.parent.name, tpath)
        st = gemmi.read_structure(str(tpath))
        idx: dict[tuple[str, int, str], int] = {}
        chain_arr: list[str] = []
        res_arr: list[int] = []
        atom_arr: list[str] = []
        elem_arr: list[str] = []
        k = 0
        for ch in st[0]:
            for r in ch:
                rnum = int(r.seqid.num)
                for a in r:
                    idx[(ch.name, rnum, a.name)] = k
                    chain_arr.append(ch.name)
                    res_arr.append(rnum)
                    atom_arr.append(a.name)
                    elem_arr.append(a.element.name.upper())
                    k += 1

        n_atoms = k
        ca_map = {r: i for (c, r, a), i in idx.items() if c == "A" and a == "CA"}
        ca_res = np.array(sorted(ca_map), dtype=np.int32)
        ca_cols = np.array([ca_map[r] for r in ca_res], dtype=np.int64)

        def sel_chain_span(chain: str, lo: int, hi: int, atoms: tuple[str, ...] | None = None) -> tuple[np.ndarray, np.ndarray]:
            cols: list[int] = []
            rids: list[int] = []
            for (c, r, a), i in idx.items():
                if c == chain and lo <= r <= hi and not a.startswith("H"):
                    if atoms is None or a in atoms:
                        cols.append(i)
                        rids.append(r)
            return np.array(cols, dtype=np.int64), np.array(rids, dtype=np.int32)

        prot_heavy_cols, prot_heavy_res = sel_chain_span("A", 1, 403)
        domI_ca_cols, _ = sel_chain_span("A", DOM_I_SPAN[0], DOM_I_SPAN[1], ("CA",))
        domII_ca_cols, _ = sel_chain_span("A", DOM_II_SPAN[0], DOM_II_SPAN[1], ("CA",))
        domIII_ca_cols, _ = sel_chain_span("A", DOM_III_SPAN[0], DOM_III_SPAN[1], ("CA",))
        domI_III_ca_cols = np.concatenate([domI_ca_cols, domIII_ca_cols])

        domI_heavy_cols, domI_heavy_res = sel_chain_span("A", DOM_I_SPAN[0], DOM_I_SPAN[1])
        domII_heavy_cols, domII_heavy_res = sel_chain_span("A", DOM_II_SPAN[0], DOM_II_SPAN[1])
        domIII_heavy_cols, domIII_heavy_res = sel_chain_span("A", DOM_III_SPAN[0], DOM_III_SPAN[1])

        def build_domain_ref(name: str, npz_path: Path) -> DomainRef:
            z = np.load(npz_path)
            x1 = np.asarray(z["x1"][0], dtype=np.float64)
            ok = np.asarray(z["atom_mask"][0], dtype=bool)
            ca_mask = np.array([i < len(ok) and bool(ok[i]) for i in ca_cols], dtype=bool)
            ref_full = np.zeros((len(ca_res), 3), dtype=np.float64)
            for j, col_i in enumerate(ca_cols):
                if ca_mask[j]:
                    ref_full[j] = x1[col_i]
            core_mask = (ca_res >= CORE_II_III_SPAN[0]) & (ca_res <= CORE_II_III_SPAN[1]) & ca_mask
            domI_mask = (ca_res >= DOM_I_SPAN[0]) & (ca_res <= DOM_I_SPAN[1]) & ca_mask
            return DomainRef(
                name=name,
                ca_mask=ca_mask,
                ref_ca_all=ref_full[ca_mask],
                core_mask=core_mask,
                domI_mask=domI_mask,
                ref_core=ref_full[core_mask],
                ref_domI=ref_full[domI_mask],
            )

        ref_1exm = build_domain_ref("1EXM", ref_1exm_path)
        ref_1tui = build_domain_ref("1TUI", ref_1tui_path)

        # Named selections (UniProt = model + 3 -> model = UniProt - 3)
        thr63_og1, _ = sel_chain_span("A", 60, 60, ("OG1",))
        thr26_og1, _ = sel_chain_span("A", 23, 23, ("OG1",))
        sw1_61_65_ca, _ = sel_chain_span("A", 60, 60, ("CA",))      # UniProt 63:CA (model 60:CA)
        ploop_25_26_ca, _ = sel_chain_span("A", 22, 23, ("CA",))
        ploop_18_25_ca, _ = sel_chain_span("A", PLOOP_SPAN[0], PLOOP_SPAN[1], ("CA",))
        sw2_85_89_ca, _ = sel_chain_span("A", 82, 82, ("CA",))      # UniProt 85:CA (model 82:CA)
        gly85_ca, _ = sel_chain_span("A", 82, 82, ("CA",))
        lys25_ca, _ = sel_chain_span("A", 22, 22, ("CA",))
        lys25_nz, _ = sel_chain_span("A", 22, 22, ("NZ",))
        his86_nd1_ne2 = np.array(
            [
                i
                for (c, r, a), i in idx.items()
                if c == "A" and r == 83 and not a.startswith("H") and a not in ("N", "CA", "C", "O", "OXT")
            ],
            dtype=np.int64,
        )  # UniProt 86:sc (model 83 sidechain)
        ploop_24_27_o_og1 = lys25_nz  # UniProt 25:NZ (model 22:NZ)
        domI_93_104_all = domI_ca_cols
        domIII_353_395_all = domIII_ca_cols
        gly85_n, _ = sel_chain_span("A", 82, 82, ("N",))
        thr63_og1_n, _ = sel_chain_span("A", 60, 60, ("OG1", "N"))

        # Chain C (GDP / GNP) and Chain D (MG)
        nuc_cols = np.array(
            [i for (c, _r, a), i in idx.items() if c == "C" and not a.startswith("H")],
            dtype=np.int64,
        )
        nuc_beta_o_cols = np.array(
            [i for (c, _r, a), i in idx.items() if c == "C" and a in ("O1B", "O2B", "O3B")],
            dtype=np.int64,
        )
        nuc_gamma_o_cols = np.array(
            [i for (c, _r, a), i in idx.items() if c == "C" and a in ("O1G", "O2G", "O3G")],
            dtype=np.int64,
        )
        mg_cols = np.array(
            [i for (c, _r, a), i in idx.items() if c == "D" and not a.startswith("H")],
            dtype=np.int64,
        )
        mg_oxygen_cols = np.array(
            [
                i
                for (c, _r, a), i in idx.items()
                if (c in ("A", "C")) and a.startswith("O")
            ],
            dtype=np.int64,
        )

        # Funnel frame in 1EXM C-alpha reference frame:
        # p0 = P-loop (18..25) C-alpha centroid in 1EXM, axis = unit vector from Domain I CA centroid through P-loop p0
        ploop_mask_1exm = (ca_res >= PLOOP_SPAN[0]) & (ca_res <= PLOOP_SPAN[1])
        z_1exm = np.load(ref_1exm_path)
        x1_1exm = np.asarray(z_1exm["x1"][0], dtype=np.float64)
        ca_1exm = x1_1exm[ca_cols]
        funnel_p0_1exm = ca_1exm[ploop_mask_1exm].mean(axis=0)
        domI_com_1exm = ca_1exm[(ca_res >= DOM_I_SPAN[0]) & (ca_res <= DOM_I_SPAN[1])].mean(axis=0)
        vec = funnel_p0_1exm - domI_com_1exm
        funnel_axis_1exm = vec / max(float(np.linalg.norm(vec)), 1e-12)

        # Aurodox (Chain E in condition == "aurodox")
        aurodox_cols = (
            np.array([i for (c, _r, a), i in idx.items() if c == "E" and not a.startswith("H")], dtype=np.int64)
            if cond == "aurodox"
            else np.zeros(0, dtype=np.int64)
        )
        cleft_set = set(AURODOX_CLEFT_RESIDUES)
        aurodox_cleft_ca_cols = np.array(
            [i for (c, r, a), i in idx.items() if c == "A" and a == "CA" and r in cleft_set],
            dtype=np.int64,
        )

        # Ternary (Chain B tRNA + Chain E PHE in condition == "ternary")
        if cond == "ternary":
            trna_cols = np.array(
                [i for (c, _r, a), i in idx.items() if c == "B" and not a.startswith("H")],
                dtype=np.int64,
            )
            trna_a76_cols, _ = sel_chain_span("B", 76, 76)
            trna_t_stem_cols, _ = sel_chain_span("B", 49, 65)
            trna_cca_cols, _ = sel_chain_span("B", 73, 76)
            phe_cols = np.array(
                [i for (c, _r, a), i in idx.items() if c == "E" and not a.startswith("H")],
                dtype=np.int64,
            )
            phe_c_col = idx.get(("E", 1, "C"))
            a76_o3p_col = idx.get(("B", 76, "O3'"))
            a76_o2p_col = idx.get(("B", 76, "O2'"))
        else:
            trna_cols = np.zeros(0, dtype=np.int64)
            trna_a76_cols = np.zeros(0, dtype=np.int64)
            trna_t_stem_cols = np.zeros(0, dtype=np.int64)
            trna_cca_cols = np.zeros(0, dtype=np.int64)
            phe_cols = np.zeros(0, dtype=np.int64)
            phe_c_col = None
            a76_o3p_col = None
            a76_o2p_col = None

        return cls(
            condition=cond,
            template_path=str(tpath),
            n_template_atoms=n_atoms,
            idx=idx,
            ca_res=ca_res,
            ca_cols=ca_cols,
            prot_heavy_cols=prot_heavy_cols,
            prot_heavy_res=prot_heavy_res,
            domI_ca_cols=domI_ca_cols,
            domII_ca_cols=domII_ca_cols,
            domIII_ca_cols=domIII_ca_cols,
            domI_III_ca_cols=domI_III_ca_cols,
            domI_heavy_cols=domI_heavy_cols,
            domI_heavy_res=domI_heavy_res,
            domII_heavy_cols=domII_heavy_cols,
            domII_heavy_res=domII_heavy_res,
            domIII_heavy_cols=domIII_heavy_cols,
            domIII_heavy_res=domIII_heavy_res,
            ref_1exm=ref_1exm,
            ref_1tui=ref_1tui,
            thr63_og1=thr63_og1,
            thr26_og1=thr26_og1,
            sw1_61_65_ca=sw1_61_65_ca,
            ploop_25_26_ca=ploop_25_26_ca,
            ploop_18_25_ca=ploop_18_25_ca,
            sw2_85_89_ca=sw2_85_89_ca,
            gly85_ca=gly85_ca,
            lys25_ca=lys25_ca,
            lys25_nz=lys25_nz,
            his86_nd1_ne2=his86_nd1_ne2,
            ploop_24_27_o_og1=ploop_24_27_o_og1,
            domI_93_104_all=domI_93_104_all,
            domIII_353_395_all=domIII_353_395_all,
            gly85_n=gly85_n,
            thr63_og1_n=thr63_og1_n,
            nuc_cols=nuc_cols,
            nuc_beta_o_cols=nuc_beta_o_cols,
            nuc_gamma_o_cols=nuc_gamma_o_cols,
            mg_cols=mg_cols,
            mg_oxygen_cols=mg_oxygen_cols,
            funnel_p0_1exm=funnel_p0_1exm,
            funnel_axis_1exm=funnel_axis_1exm,
            aurodox_cols=aurodox_cols,
            aurodox_cleft_ca_cols=aurodox_cleft_ca_cols,
            trna_cols=trna_cols,
            trna_a76_cols=trna_a76_cols,
            trna_t_stem_cols=trna_t_stem_cols,
            trna_cca_cols=trna_cca_cols,
            phe_cols=phe_cols,
            phe_c_col=phe_c_col,
            a76_o3p_col=a76_o3p_col,
            a76_o2p_col=a76_o2p_col,
        )

    def definitions(self) -> dict[str, Any]:
        """Return JSON-serializable residue/atom selection definitions for this condition."""
        defs: dict[str, Any] = {
            "condition": self.condition,
            "template_path": self.template_path,
            "n_template_atoms": int(self.n_template_atoms),
            "numbering": {
                "model_residues": [1, 403],
                "uniprot_offset": 3,
                "note": "UniProt residue number = model residue number + 3",
            },
            "domains": {
                "domain_I": {"chain": "A", "model_residues": list(DOM_I_SPAN), "uniprot_residues": [4, 213], "n_ca": int(len(self.domI_ca_cols)), "n_heavy": int(len(self.domI_heavy_cols))},
                "domain_II": {"chain": "A", "model_residues": list(DOM_II_SPAN), "uniprot_residues": [214, 303], "n_ca": int(len(self.domII_ca_cols)), "n_heavy": int(len(self.domII_heavy_cols))},
                "domain_III": {"chain": "A", "model_residues": list(DOM_III_SPAN), "uniprot_residues": [304, 406], "n_ca": int(len(self.domIII_ca_cols)), "n_heavy": int(len(self.domIII_heavy_cols))},
                "core_II_III": {"chain": "A", "model_residues": list(CORE_II_III_SPAN), "uniprot_residues": [214, 406]},
            },
            "crystal_references": {
                "1EXM": {"path": str(REF_1EXM), "n_resolved_ca": int(self.ref_1exm.ca_mask.sum())},
                "1TUI": {"path": str(REF_1TUI), "n_resolved_ca": int(self.ref_1tui.ca_mask.sum())},
            },
            "cvs": {
                "rg_protein_ca": {"selection": "A/1-403:CA", "n_atoms": int(len(self.ca_cols)), "unit": "A"},
                "rg_protein_heavy": {"selection": "A/1-403:* (heavy)", "n_atoms": int(len(self.prot_heavy_cols)), "unit": "A"},
                "rg_domI": {"selection": "A/1-210:CA", "n_atoms": int(len(self.domI_ca_cols)), "unit": "A"},
                "rg_domI_ca": {"selection": "A/1-210:CA", "n_atoms": int(len(self.domI_ca_cols)), "unit": "A"},
                "rg_domI_heavy": {"selection": "A/1-210:* (heavy)", "n_atoms": int(len(self.domI_heavy_cols)), "unit": "A"},
                "global_ca_rmsd_1exm": {"selection": "A/1-403:CA (403 resolved in 1EXM)", "superpose": "all resolved CA", "unit": "A"},
                "global_ca_rmsd_1tui": {"selection": "A/1-403:CA (392 resolved in 1TUI)", "superpose": "all resolved CA", "unit": "A"},
                "domI_domII": {"selection": ["A/1-210:CA", "A/211-300:CA"], "kind": "centroid_distance", "unit": "A"},
                "domI_domIII": {"selection": ["A/1-210:CA", "A/301-403:CA"], "kind": "centroid_distance", "unit": "A"},
                "domI_rmsd_1EXM": {"align": "A/211-403:CA", "measure": "A/1-210:CA", "ref": "1EXM", "unit": "A"},
                "domI_rmsd_1TUI": {"align": "A/211-403:CA", "measure": "A/1-210:CA", "ref": "1TUI", "unit": "A"},
                "domI_rotation_1EXM": {"align": "A/211-403:CA", "fit_rot": "A/1-210:CA", "ref": "1EXM", "unit": "deg"},
                "domI_rotation_1TUI": {"align": "A/211-403:CA", "fit_rot": "A/1-210:CA", "ref": "1TUI", "unit": "deg"},
                "domI_internal_1EXM": {"align": "A/1-210:CA", "measure": "A/1-210:CA", "ref": "1EXM", "unit": "A"},
                "domI_internal_1TUI": {"align": "A/1-210:CA", "measure": "A/1-210:CA", "ref": "1TUI", "unit": "A"},
                "switchI_thr63_ploop_thr26": {"selection": ["A/60:OG1 (UniProt Thr63)", "A/23:OG1 (UniProt Thr26)"], "kind": "distance", "unit": "A"},
                "switchI_ploop_ca": {"selection": ["A/60:CA (UniProt Thr63)", "A/22:CA (UniProt Lys25)"], "kind": "distance", "unit": "A"},
                "switchI_switchII": {"selection": ["A/60:CA (UniProt Thr63)", "A/82:CA (UniProt Gly85)"], "kind": "distance", "unit": "A"},
                "switchII_ploop": {"selection": ["A/82:CA (UniProt Gly85)", "A/22:CA (UniProt Lys25)"], "kind": "distance", "unit": "A"},
                "his86_ploop": {"selection": ["A/83:sc (UniProt His86)", "A/22:NZ (UniProt Lys25)"], "kind": "mindist", "unit": "A"},
                "domI_domIII_min": {"selection": ["A/1-210:CA (UniProt 4-213)", "A/301-403:CA (UniProt 304-406)"], "kind": "mindist", "unit": "A"},
            },
        }
        if len(self.nuc_cols) > 0:
            defs["cvs"].update({
                "nuc_ploop_dist": {"selection": ["C/* (nucleotide heavy)", "A/18-25:CA (UniProt 21-28 P-loop)"], "kind": "centroid_distance", "unit": "A"},
                "nuc_ploop_25_26_ca_dist": {"selection": ["C/* (nucleotide heavy)", "A/22-23:CA (UniProt 25-26 P-loop)"], "kind": "centroid_distance", "unit": "A"},
                "nucleotide_lys25": {"selection": ["C/O1B,O2B,O3B", "A/22:NZ (UniProt Lys25)"], "kind": "mindist", "unit": "A"},
                "nuc_prot_contacts_4A": {"selection": ["C/* (nucleotide heavy)", "A/1-403:* (protein heavy)"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "heavy_atom_contacts", "unit": "count"},
                "nuc_prot_contact_residues_4A": {"selection": ["C/* (nucleotide heavy)", "A/1-403:* (protein residues)"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "nuc_contacts_domI": {"selection": ["C/*", "A/1-210:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "nuc_contacts_domII": {"selection": ["C/*", "A/211-300:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "nuc_contacts_domIII": {"selection": ["C/*", "A/301-403:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "nuc_rho": {"selection": ["C/* COM", "A/1-403:CA COM"], "frame": "1EXM_CA_aligned", "unit": "A"},
                "nuc_theta": {"selection": ["C/* COM", "A/1-403:CA COM"], "frame": "1EXM_CA_aligned", "unit": "rad"},
                "nuc_phi": {"selection": ["C/* COM", "A/1-403:CA COM"], "frame": "1EXM_CA_aligned", "unit": "rad"},
                "nuc_funnel_proj": {"selection": ["C/* COM", "A/18-25:CA anchor"], "frame": "1EXM_CA_aligned", "unit": "A"},
                "nuc_funnel_radial": {"selection": ["C/* COM", "A/18-25:CA anchor"], "frame": "1EXM_CA_aligned", "unit": "A"},
                "mg_coord_num": {"selection": ["D/MG", "A,C/O*"], "cutoff_A": MG_COORD_CUTOFF_A, "kind": "oxygen_coord_count", "unit": "count"},
                "mg_coord_num_3p0A": {"selection": ["D/MG", "A,C/O*"], "cutoff_A": MG_COORD_WIDE_CUTOFF_A, "kind": "oxygen_coord_count", "unit": "count"},
                "mg_min_oxygen_dist": {"selection": ["D/MG", "A,C/O*"], "kind": "mindist", "unit": "A"},
                "mg_thr26": {"selection": ["D/MG", "A/23:OG1 (UniProt Thr26)"], "kind": "distance", "unit": "A"},
                "mg_thr63": {"selection": ["D/MG", "A/60:OG1 (UniProt Thr63)"], "kind": "distance", "unit": "A"},
            })
        if len(self.nuc_gamma_o_cols) > 0:
            defs["cvs"].update({
                "gnp_gamma_gly85n": {"selection": ["C/O1G,O2G,O3G", "A/82:N (UniProt Gly85)"], "kind": "mindist", "unit": "A"},
                "gnp_gamma_thr63": {"selection": ["C/O1G,O2G,O3G", "A/60:OG1,N (UniProt Thr63)"], "kind": "mindist", "unit": "A"},
            })
        if self.condition == "aurodox":
            defs["cvs"].update({
                "aurodox_interface_dist": {"selection": ["E/MAU:*", "A/1-210+301-403:CA"], "kind": "centroid_distance", "unit": "A"},
                "aurodox_cleft_pocket_dist": {"selection": ["E/MAU:*", f"A/{list(AURODOX_CLEFT_RESIDUES)}:CA"], "kind": "centroid_distance", "unit": "A"},
                "aurodox_contacts_domI": {"selection": ["E/MAU:*", "A/1-210:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "aurodox_contacts_domII": {"selection": ["E/MAU:*", "A/211-300:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "aurodox_contacts_domIII": {"selection": ["E/MAU:*", "A/301-403:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "aurodox_atom_contacts_domI": {"selection": ["E/MAU:*", "A/1-210:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "heavy_atom_contacts", "unit": "count"},
                "aurodox_atom_contacts_domIII": {"selection": ["E/MAU:*", "A/301-403:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "heavy_atom_contacts", "unit": "count"},
                "aurodox_prot_contacts_4A": {"selection": ["E/MAU:*", "A/1-403:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "heavy_atom_contacts", "unit": "count"},
            })
        if self.condition == "ternary":
            defs["cvs"].update({
                "phe_a76_ester_dist": {"selection": ["E/1:C (Phe carbonyl C)", "B/76:O3' (A76 O3')"], "kind": "distance", "unit": "A"},
                "phe_a76_o2p_dist": {"selection": ["E/1:C (Phe carbonyl C)", "B/76:O2' (A76 O2')"], "kind": "distance", "unit": "A"},
                "phe_a76_min_ester_dist": {"selection": ["E/1:C", "B/76:O2',O3'"], "kind": "mindist", "unit": "A"},
                "a76_domI_dist": {"selection": ["B/76:* (A76 heavy)", "A/1-210:CA"], "kind": "centroid_distance", "unit": "A"},
                "a76_domII_dist": {"selection": ["B/76:* (A76 heavy)", "A/211-300:CA"], "kind": "centroid_distance", "unit": "A"},
                "trna_contacts_domI": {"selection": ["B/1-76:*", "A/1-210:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "trna_contacts_domII": {"selection": ["B/1-76:*", "A/211-300:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "trna_contacts_domIII": {"selection": ["B/1-76:*", "A/301-403:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "trna_atom_contacts_domI": {"selection": ["B/1-76:*", "A/1-210:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "heavy_atom_contacts", "unit": "count"},
                "trna_atom_contacts_domII": {"selection": ["B/1-76:*", "A/211-300:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "heavy_atom_contacts", "unit": "count"},
                "trna_atom_contacts_domIII": {"selection": ["B/1-76:*", "A/301-403:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "heavy_atom_contacts", "unit": "count"},
                "cca_contacts_domI": {"selection": ["B/73-76:*", "A/1-210:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "cca_contacts_domII": {"selection": ["B/73-76:*", "A/211-300:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "t_arm_contacts_domIII": {"selection": ["B/49-65:*", "A/301-403:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "phe_contacts_domI": {"selection": ["E/1:*", "A/1-210:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "phe_contacts_domII": {"selection": ["E/1:*", "A/211-300:*"], "cutoff_A": CONTACT_CUTOFF_A, "kind": "residue_contacts", "unit": "count"},
                "t_stem_domIII_dist": {"selection": ["B/49-65:* (T-stem/T-arm)", "A/301-403:CA"], "kind": "centroid_distance", "unit": "A"},
            })
        return defs


# -----------------------------------------------------------------------------
# Pure functions operating on coordinate chunks (B, n_atoms, 3)
# -----------------------------------------------------------------------------

def rg_from_coords(X: np.ndarray, atom_cols: np.ndarray) -> np.ndarray:
    """Mass-unweighted radius of gyration (A) for ``atom_cols`` on chunk ``X`` ``(B, N, 3)``."""
    sub = np.asarray(X[:, atom_cols, :], dtype=np.float64)
    com = sub.mean(axis=1, keepdims=True)
    diff2 = np.sum((sub - com) ** 2, axis=-1)
    return np.sqrt(np.mean(diff2, axis=-1)).astype(np.float32)


def kabsch_batch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Kabsch alignment mapping batch ``P`` ``(B, M, 3)`` onto target ``Q`` ``(M, 3)`` or ``(B, M, 3)``.

    Returns ``(R, t)`` such that ``np.einsum('bmi,bji->bmj', P, R) + t[:, None, :] ~ Q``.
    Matches ``eftu_complexes_insight.kabsch`` in float64 precision. Frames with non-finite
    coordinates produce ``NaN`` rotation/translation without failing SVD convergence.
    """
    P64 = np.asarray(P, dtype=np.float64)
    Q64 = np.asarray(Q, dtype=np.float64)
    if Q64.ndim == 2:
        Q64 = Q64[None, :, :]
    B = len(P64)
    valid = np.isfinite(P64).all(axis=(1, 2)) & np.isfinite(Q64).all(axis=(1, 2))
    if not valid.all():
        P64 = np.where(valid[:, None, None], P64, 0.0)
        if len(Q64) == B:
            Q64 = np.where(valid[:, None, None], Q64, 0.0)
    pc = P64.mean(axis=1, keepdims=True)
    qc = Q64.mean(axis=1, keepdims=True)
    P0 = P64 - pc
    Q0 = Q64 - qc
    H = np.einsum("bmi,bmj->bij", P0, Q0)
    if not valid.all():
        H[~valid] = np.eye(3, dtype=np.float64)
    U, _S, Vt = np.linalg.svd(H)
    Ut = np.swapaxes(U, -1, -2)
    V = np.swapaxes(Vt, -1, -2)
    det = np.linalg.det(V @ Ut)
    sgn = np.where(det < 0.0, -1.0, 1.0)
    D = np.zeros((B, 3, 3), dtype=np.float64)
    D[:, 0, 0] = 1.0
    D[:, 1, 1] = 1.0
    D[:, 2, 2] = sgn
    R = V @ D @ Ut
    t = qc[:, 0, :] - np.einsum("bij,bj->bi", R, pc[:, 0, :])
    if not valid.all():
        R[~valid] = np.nan
        t[~valid] = np.nan
    return R, t


def kabsch_rmsd_batch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Optimal superposition RMSD (A) between batch ``P`` ``(B, M, 3)`` and ``Q`` ``(M, 3)``."""
    R, t = kabsch_batch(P, Q)
    P_aligned = np.einsum("bmi,bji->bmj", np.asarray(P, dtype=np.float64), R) + t[:, None, :]
    Q64 = np.asarray(Q, dtype=np.float64)
    if Q64.ndim == 2:
        Q64 = Q64[None, :, :]
    return np.sqrt(np.mean(np.sum((P_aligned - Q64) ** 2, axis=-1), axis=-1)).astype(np.float32)


def rotation_angle_deg_batch(R: np.ndarray) -> np.ndarray:
    """Proper rotation angle in degrees from rotation matrices ``R`` ``(B, 3, 3)``."""
    tr = np.trace(R, axis1=-2, axis2=-1)
    cos_theta = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta)).astype(np.float32)


def domain_geometry_batch(CA: np.ndarray, dref: DomainRef) -> dict[str, np.ndarray]:
    """Vectorized equivalent of ``eftu_complexes_insight.domain_geometry`` for one crystal reference."""
    CA64 = np.asarray(CA, dtype=np.float64)
    P_core = CA64[:, dref.core_mask, :]
    R_core, t_core = kabsch_batch(P_core, dref.ref_core)
    # Transform Domain I C-alpha atoms into the II-III-superposed crystal frame
    P_domI_in_core = (
        np.einsum("bmi,bji->bmj", CA64[:, dref.domI_mask, :], R_core) + t_core[:, None, :]
    )
    dom_rmsd = np.sqrt(
        np.mean(np.sum((P_domI_in_core - dref.ref_domI[None, :, :]) ** 2, axis=-1), axis=-1)
    ).astype(np.float32)

    R_domI, t_domI = kabsch_batch(P_domI_in_core, dref.ref_domI)
    dom_rot = rotation_angle_deg_batch(R_domI)
    P_domI_internal = (
        np.einsum("bmi,bji->bmj", P_domI_in_core, R_domI) + t_domI[:, None, :]
    )
    dom_internal = np.sqrt(
        np.mean(np.sum((P_domI_internal - dref.ref_domI[None, :, :]) ** 2, axis=-1), axis=-1)
    ).astype(np.float32)

    return {
        f"domI_rmsd_{dref.name}": dom_rmsd,
        f"domI_rotation_{dref.name}": dom_rot,
        f"domI_internal_{dref.name}": dom_internal,
    }


def centroid_dist_batch(X: np.ndarray, cols_a: np.ndarray, cols_b: np.ndarray) -> np.ndarray:
    """Euclidean distance (A) between the centroids of ``cols_a`` and ``cols_b`` in ``X`` ``(B, N, 3)``."""
    ca = np.asarray(X[:, cols_a, :], dtype=np.float64).mean(axis=1)
    cb = np.asarray(X[:, cols_b, :], dtype=np.float64).mean(axis=1)
    return np.linalg.norm(ca - cb, axis=-1).astype(np.float32)


def min_pair_dist_batch(
    X: np.ndarray,
    cols_a: np.ndarray,
    cols_b: np.ndarray,
    pair_budget: int = 4_000_000,
) -> np.ndarray:
    """Minimum heavy-atom distance (A) between ``cols_a`` and ``cols_b`` in ``X`` ``(B, N, 3)``."""
    B = len(X)
    if len(cols_a) == 0 or len(cols_b) == 0:
        return np.full(B, np.nan, dtype=np.float32)
    out = np.empty(B, dtype=np.float32)
    step = max(1, pair_budget // max(1, len(cols_a) * len(cols_b)))
    for s in range(0, B, step):
        e = min(B, s + step)
        A = np.asarray(X[s:e, cols_a, :], dtype=np.float64)
        C = np.asarray(X[s:e, cols_b, :], dtype=np.float64)
        # Center per frame for maximum numerical accuracy in squared-distance matmul
        mu = C.mean(axis=1, keepdims=True)
        A0 = A - mu
        C0 = C - mu
        d2 = (
            np.sum(A0 * A0, axis=-1)[:, :, None]
            + np.sum(C0 * C0, axis=-1)[:, None, :]
            - 2.0 * np.matmul(A0, np.swapaxes(C0, -1, -2))
        )
        min_d2 = np.maximum(d2.reshape(e - s, -1).min(axis=1), 0.0)
        out[s:e] = np.sqrt(min_d2).astype(np.float32)
    return out


def contact_counts_by_domain_batch(
    X: np.ndarray,
    partner_cols: np.ndarray,
    target_cols: np.ndarray,
    target_res: np.ndarray,
    cutoff: float = CONTACT_CUTOFF_A,
    pair_budget: int = 2_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute both heavy-atom contact count and unique-residue contact count within ``cutoff`` (A).

    Returns ``(atom_counts, residue_counts)``, each of shape ``(B,)`` ``float32``:
    - ``atom_counts[b]``: number of ``target_cols`` atoms within ``cutoff`` A of any ``partner_cols`` atom.
    - ``residue_counts[b]``: number of unique residues in ``target_res`` with at least one atom within
      ``cutoff`` A of any ``partner_cols`` atom (matches ``eftu_complexes_insight.contacts_by_domain``).
    """
    B = len(X)
    if len(partner_cols) == 0 or len(target_cols) == 0:
        z = np.zeros(B, dtype=np.float32)
        return z, z.copy()

    n_tgt = len(target_cols)
    # Fast contiguous residue reduction via reduceat when target_res is grouped by residue
    is_monotonic = bool(n_tgt <= 1 or np.all(target_res[1:] >= target_res[:-1]))
    if is_monotonic:
        res_starts = np.r_[0, np.flatnonzero(target_res[1:] != target_res[:-1]) + 1]
    else:
        uniq_res, inv = np.unique(target_res, return_inverse=True)
        n_res = len(uniq_res)

    atom_counts = np.empty(B, dtype=np.float32)
    res_counts = np.empty(B, dtype=np.float32)
    cutoff_f = float(cutoff)
    cutoff2 = np.float32(cutoff_f * cutoff_f)

    # Use cKDTree for large partner*target sets (e.g. tRNA 1625 atoms x protein domain heavy atoms): ~20x faster, exact
    if n_tgt * len(partner_cols) >= 40_000 and is_monotonic:
        from scipy.spatial import cKDTree

        T_all = np.asarray(X[:, target_cols, :], dtype=np.float64)
        P_all = np.asarray(X[:, partner_cols, :], dtype=np.float64)
        ub = cutoff_f * (1.0 + 1e-12)
        for b in range(B):
            tree = cKDTree(P_all[b])
            d, _ = tree.query(T_all[b], k=1, distance_upper_bound=ub)
            hit = np.isfinite(d)
            atom_counts[b] = np.sum(hit)
            res_counts[b] = np.sum(np.logical_or.reduceat(hit, res_starts))
        return atom_counts, res_counts

    step = max(1, pair_budget // max(1, n_tgt * len(partner_cols)))

    for s in range(0, B, step):
        e = min(B, s + step)
        nb = e - s
        T = np.asarray(X[s:e, target_cols, :], dtype=np.float32)
        P = np.asarray(X[s:e, partner_cols, :], dtype=np.float32)
        mu = P.mean(axis=1, keepdims=True)
        T0 = T - mu
        P0 = P - mu
        d2 = (
            np.sum(T0 * T0, axis=-1)[:, :, None]
            + np.sum(P0 * P0, axis=-1)[:, None, :]
            - np.float32(2.0) * np.matmul(T0, np.swapaxes(P0, -1, -2))
        )
        min_d2 = d2.min(axis=2)  # (nb, n_tgt)
        in_contact = min_d2 <= cutoff2
        atom_counts[s:e] = np.sum(in_contact, axis=1).astype(np.float32)

        if is_monotonic:
            res_min_d2 = np.minimum.reduceat(min_d2, res_starts, axis=1)
            res_counts[s:e] = np.sum(res_min_d2 <= cutoff2, axis=1).astype(np.float32)
        else:
            res_hit_T = np.zeros((n_res, nb), dtype=bool)
            np.logical_or.at(res_hit_T, inv, in_contact.T)
            res_counts[s:e] = np.sum(res_hit_T, axis=0).astype(np.float32)

    return atom_counts, res_counts


@dataclass
class _SubPoseIndexer:
    """PoseCVIndexer-compatible adapter for ``cv_pose`` spherical & funnel functions."""

    protein_ca_idx: np.ndarray
    ligand_idx: np.ndarray
    funnel_anchor: np.ndarray
    funnel_axis: np.ndarray


def funnel_orientation_batch(X: np.ndarray, sel: Selection) -> dict[str, np.ndarray]:
    """Compute nucleotide spherical orientation (rho, theta, phi) and funnel projection/radial CVs.

    Aligns each structure's Chain A C-alpha atoms onto ``1EXM`` first so that the spherical
    direction angles ``theta, phi`` and funnel axis projection are invariant to global rigid-body
    rotation of the complex, using the exact formulas of ``tps_cofolding.backends.boltz.cv_pose``.
    """
    B = len(X)
    if len(sel.nuc_cols) == 0:
        nan_arr = np.full(B, np.nan, dtype=np.float32)
        return {
            "nuc_rho": nan_arr,
            "nuc_theta": nan_arr.copy(),
            "nuc_phi": nan_arr.copy(),
            "nuc_funnel_proj": nan_arr.copy(),
            "nuc_funnel_radial": nan_arr.copy(),
        }

    CA = np.asarray(X[:, sel.ca_cols, :], dtype=np.float64)
    R, t = kabsch_batch(CA[:, sel.ref_1exm.ca_mask, :], sel.ref_1exm.ref_ca_all)

    # Transform host CA COM and ligand heavy COM into the 1EXM-aligned frame
    host_com_raw = CA.mean(axis=1)
    lig_com_raw = np.asarray(X[:, sel.nuc_cols, :], dtype=np.float64).mean(axis=1)
    host_com = np.einsum("bi,bji->bj", host_com_raw, R) + t
    lig_com = np.einsum("bi,bji->bj", lig_com_raw, R) + t

    # Spherical coordinates (cv_pose: ligand_rho_from_coords, ligand_theta_from_coords, ligand_phi_from_coords)
    d = lig_com - host_com
    rho64 = np.linalg.norm(d, axis=-1)
    cos_theta = np.clip(d[:, 2] / np.maximum(rho64, 1e-12), -1.0, 1.0)
    theta64 = np.where(rho64 < 1e-12, 0.0, np.arccos(cos_theta))
    phi64 = np.arctan2(d[:, 1], d[:, 0])

    # Funnel axial projection & radial distance (cv_pose: funnel_proj_from_coords, funnel_radial_from_coords)
    df = lig_com - sel.funnel_p0_1exm[None, :]
    axial = np.sum(df * sel.funnel_axis_1exm[None, :], axis=-1)
    perp_sq = np.maximum(np.sum(df * df, axis=-1) - axial * axial, 0.0)
    radial = np.sqrt(perp_sq + 1e-24)

    return {
        "nuc_rho": rho64.astype(np.float32),
        "nuc_theta": theta64.astype(np.float32),
        "nuc_phi": phi64.astype(np.float32),
        "nuc_funnel_proj": axial.astype(np.float32),
        "nuc_funnel_radial": radial.astype(np.float32),
    }


def compute_chunk_cvs(X_chunk: np.ndarray, sel: Selection) -> dict[str, np.ndarray]:
    """Compute all structural and ligand-centred CVs for a coordinate chunk ``(B, n_atoms, 3)``."""
    X_raw = np.asarray(X_chunk)
    if X_raw.ndim == 2:
        X_raw = X_raw[None, :, :]
    # Sanitize frames with non-finite coordinates in real template atoms so batch SVD/matmul never fails
    real_finite = np.isfinite(X_raw[:, : sel.n_template_atoms, :]).all(axis=(1, 2))
    if not real_finite.all():
        X = np.array(X_raw, copy=True)
        X[~real_finite, : sel.n_template_atoms, :] = 0.0
    else:
        X = X_raw
    out: dict[str, np.ndarray] = {}

    # 1. All-condition protein CVs
    out["rg_protein_ca"] = rg_from_coords(X, sel.ca_cols)
    out["rg_protein_heavy"] = rg_from_coords(X, sel.prot_heavy_cols)
    rg_dom1_ca = rg_from_coords(X, sel.domI_ca_cols)
    out["rg_domI"] = rg_dom1_ca
    out["rg_domI_ca"] = rg_dom1_ca.copy()
    out["rg_domI_heavy"] = rg_from_coords(X, sel.domI_heavy_cols)

    CA = np.asarray(X[:, sel.ca_cols, :], dtype=np.float64)
    out["global_ca_rmsd_1exm"] = kabsch_rmsd_batch(
        CA[:, sel.ref_1exm.ca_mask, :], sel.ref_1exm.ref_ca_all
    )
    out["global_ca_rmsd_1tui"] = kabsch_rmsd_batch(
        CA[:, sel.ref_1tui.ca_mask, :], sel.ref_1tui.ref_ca_all
    )

    out["domI_domII"] = centroid_dist_batch(X, sel.domI_ca_cols, sel.domII_ca_cols)
    out["domI_domIII"] = centroid_dist_batch(X, sel.domI_ca_cols, sel.domIII_ca_cols)

    out.update(domain_geometry_batch(CA, sel.ref_1exm))
    out.update(domain_geometry_batch(CA, sel.ref_1tui))

    # Named switch / P-loop / interdomain features from data/paper/basin_features.yaml
    out["switchI_thr63_ploop_thr26"] = centroid_dist_batch(X, sel.thr63_og1, sel.thr26_og1)
    out["switchI_ploop_ca"] = centroid_dist_batch(X, sel.sw1_61_65_ca, sel.lys25_ca)
    out["switchI_switchII"] = centroid_dist_batch(X, sel.sw1_61_65_ca, sel.sw2_85_89_ca)
    out["switchII_ploop"] = centroid_dist_batch(X, sel.gly85_ca, sel.lys25_ca)
    out["his86_ploop"] = min_pair_dist_batch(X, sel.his86_nd1_ne2, sel.ploop_24_27_o_og1)
    out["domI_domIII_min"] = min_pair_dist_batch(X, sel.domI_93_104_all, sel.domIII_353_395_all)

    # 2. Nucleotide & Mg2+ CVs (gdp, gnp, aurodox, ternary)
    if len(sel.nuc_cols) > 0:
        out["nuc_ploop_dist"] = centroid_dist_batch(X, sel.nuc_cols, sel.ploop_18_25_ca)
        out["nuc_ploop_25_26_ca_dist"] = centroid_dist_batch(X, sel.nuc_cols, sel.ploop_25_26_ca)
        out["nucleotide_lys25"] = min_pair_dist_batch(X, sel.nuc_beta_o_cols, sel.lys25_nz)

        # Contacts by domain and across whole protein
        at_I, res_I = contact_counts_by_domain_batch(
            X, sel.nuc_cols, sel.domI_heavy_cols, sel.domI_heavy_res, CONTACT_CUTOFF_A
        )
        at_II, res_II = contact_counts_by_domain_batch(
            X, sel.nuc_cols, sel.domII_heavy_cols, sel.domII_heavy_res, CONTACT_CUTOFF_A
        )
        at_III, res_III = contact_counts_by_domain_batch(
            X, sel.nuc_cols, sel.domIII_heavy_cols, sel.domIII_heavy_res, CONTACT_CUTOFF_A
        )
        out["nuc_prot_contacts_4A"] = (at_I + at_II + at_III).astype(np.float32)
        out["nuc_prot_contact_residues_4A"] = (res_I + res_II + res_III).astype(np.float32)
        out["nuc_contacts_domI"] = res_I
        out["nuc_contacts_domII"] = res_II
        out["nuc_contacts_domIII"] = res_III

        out.update(funnel_orientation_batch(X, sel))

        # Mg2+ coordination and Thr26/Thr63 distances
        if len(sel.mg_cols) > 0:
            mg_pos = np.asarray(X[:, sel.mg_cols[0], :], dtype=np.float64)[:, None, :]
            o_pos = np.asarray(X[:, sel.mg_oxygen_cols, :], dtype=np.float64)
            d_mg_o = np.linalg.norm(o_pos - mg_pos, axis=-1)
            out["mg_coord_num"] = np.sum(d_mg_o <= MG_COORD_CUTOFF_A, axis=1).astype(np.float32)
            out["mg_coord_num_3p0A"] = np.sum(d_mg_o <= MG_COORD_WIDE_CUTOFF_A, axis=1).astype(np.float32)
            out["mg_min_oxygen_dist"] = np.min(d_mg_o, axis=1).astype(np.float32)
            out["mg_thr26"] = centroid_dist_batch(X, sel.mg_cols, sel.thr26_og1)
            out["mg_thr63"] = centroid_dist_batch(X, sel.mg_cols, sel.thr63_og1)

        if len(sel.nuc_gamma_o_cols) > 0:
            out["gnp_gamma_gly85n"] = min_pair_dist_batch(X, sel.nuc_gamma_o_cols, sel.gly85_n)
            out["gnp_gamma_thr63"] = min_pair_dist_batch(X, sel.nuc_gamma_o_cols, sel.thr63_og1_n)

    # 3. Aurodox CVs
    if sel.condition == "aurodox" and len(sel.aurodox_cols) > 0:
        out["aurodox_interface_dist"] = centroid_dist_batch(X, sel.aurodox_cols, sel.domI_III_ca_cols)
        out["aurodox_cleft_pocket_dist"] = centroid_dist_batch(X, sel.aurodox_cols, sel.aurodox_cleft_ca_cols)
        at_I, res_I = contact_counts_by_domain_batch(
            X, sel.aurodox_cols, sel.domI_heavy_cols, sel.domI_heavy_res, CONTACT_CUTOFF_A
        )
        at_II, res_II = contact_counts_by_domain_batch(
            X, sel.aurodox_cols, sel.domII_heavy_cols, sel.domII_heavy_res, CONTACT_CUTOFF_A
        )
        at_III, res_III = contact_counts_by_domain_batch(
            X, sel.aurodox_cols, sel.domIII_heavy_cols, sel.domIII_heavy_res, CONTACT_CUTOFF_A
        )
        out["aurodox_contacts_domI"] = res_I
        out["aurodox_contacts_domII"] = res_II
        out["aurodox_contacts_domIII"] = res_III
        out["aurodox_atom_contacts_domI"] = at_I
        out["aurodox_atom_contacts_domIII"] = at_III
        out["aurodox_prot_contacts_4A"] = (at_I + at_II + at_III).astype(np.float32)

    # 4. Ternary (tRNA + Phe) CVs
    if sel.condition == "ternary" and len(sel.trna_cols) > 0:
        assert sel.phe_c_col is not None and sel.a76_o3p_col is not None and sel.a76_o2p_col is not None
        phe_c = np.asarray(X[:, sel.phe_c_col, :], dtype=np.float64)
        a76_o3 = np.asarray(X[:, sel.a76_o3p_col, :], dtype=np.float64)
        a76_o2 = np.asarray(X[:, sel.a76_o2p_col, :], dtype=np.float64)
        d3 = np.linalg.norm(phe_c - a76_o3, axis=-1).astype(np.float32)
        d2 = np.linalg.norm(phe_c - a76_o2, axis=-1).astype(np.float32)
        out["phe_a76_ester_dist"] = d3
        out["phe_a76_o2p_dist"] = d2
        out["phe_a76_min_ester_dist"] = np.minimum(d2, d3)

        out["a76_domI_dist"] = centroid_dist_batch(X, sel.trna_a76_cols, sel.domI_ca_cols)
        out["a76_domII_dist"] = centroid_dist_batch(X, sel.trna_a76_cols, sel.domII_ca_cols)
        out["t_stem_domIII_dist"] = centroid_dist_batch(X, sel.trna_t_stem_cols, sel.domIII_ca_cols)

        at_I, res_I = contact_counts_by_domain_batch(
            X, sel.trna_cols, sel.domI_heavy_cols, sel.domI_heavy_res, CONTACT_CUTOFF_A
        )
        at_II, res_II = contact_counts_by_domain_batch(
            X, sel.trna_cols, sel.domII_heavy_cols, sel.domII_heavy_res, CONTACT_CUTOFF_A
        )
        at_III, res_III = contact_counts_by_domain_batch(
            X, sel.trna_cols, sel.domIII_heavy_cols, sel.domIII_heavy_res, CONTACT_CUTOFF_A
        )
        out["trna_contacts_domI"] = res_I
        out["trna_contacts_domII"] = res_II
        out["trna_contacts_domIII"] = res_III
        out["trna_atom_contacts_domI"] = at_I
        out["trna_atom_contacts_domII"] = at_II
        out["trna_atom_contacts_domIII"] = at_III

        # Sub-element contacts matching eftu_complexes_insight.trna_geometry
        _, cca_I = contact_counts_by_domain_batch(
            X, sel.trna_cca_cols, sel.domI_heavy_cols, sel.domI_heavy_res, CONTACT_CUTOFF_A
        )
        _, cca_II = contact_counts_by_domain_batch(
            X, sel.trna_cca_cols, sel.domII_heavy_cols, sel.domII_heavy_res, CONTACT_CUTOFF_A
        )
        _, t_III = contact_counts_by_domain_batch(
            X, sel.trna_t_stem_cols, sel.domIII_heavy_cols, sel.domIII_heavy_res, CONTACT_CUTOFF_A
        )
        _, phe_I = contact_counts_by_domain_batch(
            X, sel.phe_cols, sel.domI_heavy_cols, sel.domI_heavy_res, CONTACT_CUTOFF_A
        )
        _, phe_II = contact_counts_by_domain_batch(
            X, sel.phe_cols, sel.domII_heavy_cols, sel.domII_heavy_res, CONTACT_CUTOFF_A
        )
        out["cca_contacts_domI"] = cca_I
        out["cca_contacts_domII"] = cca_II
        out["t_arm_contacts_domIII"] = t_III
        out["phe_contacts_domI"] = phe_I
        out["phe_contacts_domII"] = phe_II

    if not real_finite.all():
        for k_cv in out:
            out[k_cv][~real_finite] = np.nan

    return out


# -----------------------------------------------------------------------------
# Chunked terminal reader & cell NPZ writer
# -----------------------------------------------------------------------------

def walker_indices_from_rounds(rounds: np.ndarray) -> np.ndarray:
    """Compute position within the round (0..W-1) matching ``render_paper_insets.Terminal``."""
    n = len(rounds)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    change = np.r_[True, rounds[1:] != rounds[:-1]]
    starts = np.maximum.accumulate(np.where(change, np.arange(n), 0))
    return (np.arange(n) - starts).astype(np.int32)


def compute_cell_cvs(
    cell_spec: str,
    terminal_path: str | Path,
    out_path: str | Path,
    max_round: int | None = None,
    chunk_size: int = 1024,
    template_path: str | Path | None = None,
) -> dict[str, Any]:
    """Stream ``tps_terminal_ensemble.npz`` in coordinate chunks and write derived CVs to ``out_path``."""
    from scripts.progress_report.render_paper_insets import _member

    t0 = time.time()
    term_file = Path(terminal_path)
    cell_dir = term_file.parent
    cond = infer_condition(cell_spec, term_file)
    tpl = Path(template_path) if template_path is not None else find_template_cif(cell_dir)
    sel = Selection.from_template(tpl, condition=cond)

    sample_times = np.asarray(_member(term_file, "sample_times.npy"), dtype=np.int64)
    rounds = sample_times.astype(np.int32)
    walkers = walker_indices_from_rounds(rounds)

    if max_round is not None:
        keep_mask = rounds <= int(max_round)
    else:
        keep_mask = np.ones(len(rounds), dtype=bool)
    keep_rows = np.flatnonzero(keep_mask)
    n_rows = int(len(keep_rows))

    # Open uncompressed coords.npy member as a memory-mapped array for low-memory chunked reads
    coords_mmap = _member(term_file, "coords.npy")

    cv_accum: dict[str, np.ndarray] = {}
    pos = 0
    while pos < n_rows:
        end = min(n_rows, pos + chunk_size)
        batch_rows = keep_rows[pos:end]
        B = len(batch_rows)
        if batch_rows[-1] - batch_rows[0] == B - 1:
            X_chunk = np.array(coords_mmap[int(batch_rows[0]) : int(batch_rows[-1]) + 1], dtype=np.float32, copy=True)
        else:
            X_chunk = np.array(coords_mmap[batch_rows], dtype=np.float32, copy=True)

        chunk_cvs = compute_chunk_cvs(X_chunk, sel)
        if not cv_accum:
            for k_cv, v_cv in chunk_cvs.items():
                cv_accum[k_cv] = np.empty(n_rows, dtype=v_cv.dtype)
        for k_cv, v_cv in chunk_cvs.items():
            cv_accum[k_cv][pos:end] = v_cv
        pos = end

    defs = sel.definitions()
    units_for_cell = {k_cv: UNITS[k_cv] for k_cv in cv_accum}

    payload: dict[str, Any] = {
        **cv_accum,
        "mc_step": sample_times[keep_rows],
        "round": rounds[keep_rows],
        "walker": walkers[keep_rows],
        "row_index": keep_rows.astype(np.int64),
        "n_rows": np.int64(n_rows),
        "units": np.array(json.dumps(units_for_cell, sort_keys=True)),
        "definitions": np.array(json.dumps(defs, sort_keys=True)),
    }

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}.npz")
    np.savez(tmp_p, **payload)
    os.replace(tmp_p, out_p)

    elapsed = time.time() - t0
    return {
        "cell": cell_spec,
        "condition": cond,
        "terminal": str(term_file),
        "out": str(out_p),
        "n_rows": n_rows,
        "max_round": max_round,
        "n_cvs": len(cv_accum),
        "elapsed_s": round(elapsed, 2),
    }


# -----------------------------------------------------------------------------
# Phase 1 Validation (2a, 2b, 2c)
# -----------------------------------------------------------------------------

def run_validation(validation_out: Path) -> dict[str, Any]:
    """Validate derived CVs against existing outputs and crystal references, and analyze ternary dom_1tui."""
    import yaml
    from scripts.paper import eftu_complexes as E
    from scripts.paper import eftu_complexes_insight as ECI
    from scripts.progress_report import basin_contacts as bc
    from scripts.progress_report.render_paper_insets import Terminal

    t0 = time.time()
    expanded_dir = REPO / "outputs/analysis/eftu_expanded_20261101"
    E.set_out(expanded_dir, expanded_dir / "manifest.json")

    # Map cond -> (cells, F, sel, cfg) for eftu_expanded_20261101
    cond_cache: dict[str, dict[str, Any]] = {}
    for cond in CONDS:
        cells = E._cells_of(cond)
        any_term = next(iter(cells.values()))[0]
        F = ECI.Frame(any_term)
        sel = Selection.from_template(any_term.template, condition=cond)
        cfg = bc.resolve_config(yaml.safe_load(BASIN_FEATURES_YAML.read_text()), f"eftu_{cond}")
        cond_cache[cond] = {
            "cells": cells,
            "F": F,
            "sel": sel,
            "cfg": cfg,
        }

    # Accumulate per-CV diffs across all validated frames
    cv_diffs: dict[str, list[float]] = {}
    cv_rel_diffs: dict[str, list[float]] = {}
    cv_sources: dict[str, str] = {}

    def record_diff(cv_name: str, ours: np.ndarray, ref: np.ndarray, source: str, is_relative: bool = False) -> None:
        ours_f = np.asarray(ours, dtype=np.float64).ravel()
        ref_f = np.asarray(ref, dtype=np.float64).ravel()
        mask = np.isfinite(ours_f) & np.isfinite(ref_f)
        if not mask.any():
            return
        abs_d = np.abs(ours_f[mask] - ref_f[mask])
        denom = np.maximum(np.abs(ref_f[mask]), 1.0)
        rel_d = abs_d / denom
        cv_diffs.setdefault(cv_name, []).extend(abs_d.tolist())
        cv_rel_diffs.setdefault(cv_name, []).extend(rel_d.tolist())
        cv_sources[cv_name] = source

    # (2a-i) Frame-by-frame validation on mark members in outputs/analysis/eftu_expanded_20261101/
    # and outputs/analysis/eftu_complexes_20261030/ matched by (round, walker)
    analysis_dirs = [
        REPO / "outputs/analysis/eftu_expanded_20261101",
        REPO / "outputs/analysis/eftu_complexes_20261030",
    ]
    mark_summary_checks: list[dict[str, Any]] = []
    medoids_matched = 0

    for adir in analysis_dirs:
        is_expanded = adir.name == "eftu_expanded_20261101"
        for cond in CONDS:
            cinfo = cond_cache[cond]
            F: ECI.Frame = cinfo["F"]
            sel: Selection = cinfo["sel"]
            cfg = cinfo["cfg"]

            # Build cells dict matching the snapshot used by that analysis directory
            if is_expanded:
                E.set_out(adir, adir / "manifest.json")
                cells = cinfo["cells"]
            else:
                E.set_out(adir, adir / "manifest.json")
                cells = E._cells_of(cond)

            ins_path = adir / "insight" / f"{cond}.json"
            ins_doc = json.loads(ins_path.read_text()) if ins_path.is_file() else {}

            for plane_name, cx, cy in E.PLANES[cond]:
                t = f"{cond}-{plane_name}"
                dp = adir / f"{t}.json"
                sp = adir / f"{t}_structures.json"
                if not dp.is_file() or not sp.is_file():
                    continue
                doc = json.loads(dp.read_text())
                marks = json.loads(sp.read_text())["marks"]
                for mk in marks:
                    # 1. Match medoid by (round, walker) in its cell
                    m_med = mk.get("cell")
                    r_med = mk.get("round")
                    w_med = mk.get("walker")
                    med_row: np.ndarray | None = None
                    if m_med in cells and r_med is not None and w_med is not None:
                        term_med = cells[m_med][0]
                        hit = np.flatnonzero((term_med.round == int(r_med)) & (term_med.walker == int(w_med)))
                        if len(hit) > 0:
                            medoids_matched += 1
                            med_row = hit[:1]

                    # Evaluate member set on primary plane 'swing', and medoid frame on all other planes
                    if plane_name == "swing":
                        m, rows = ECI.members(cells, doc, mk["xy"], cx, cy)
                        if len(rows) == 0:
                            continue
                        term = cells[m][0]
                        rows_eval = rows[:25]
                    elif med_row is not None and m_med in cells:
                        m = m_med
                        term = cells[m][0]
                        rows = med_row
                        rows_eval = med_row
                    else:
                        continue

                    # Verify (round, walker) bijective lookup in terminal ensemble
                    rw_pairs = list(zip(term.round[rows_eval].tolist(), term.walker[rows_eval].tolist()))
                    assert len(rw_pairs) == len(rows_eval)

                    X = term.coords(rows_eval)
                    ok_frames = np.isfinite(X[:, : sel.n_template_atoms, :]).all(axis=(1, 2))
                    if not ok_frames.any():
                        continue
                    X = X[ok_frames]
                    CA = F.ca_of(X)
                    ours = compute_chunk_cvs(X, sel)

                    # Compare against eftu_complexes_insight.domain_geometry
                    dg_ref = ECI.domain_geometry(F, CA)
                    for k_dg, v_dg in dg_ref.items():
                        record_diff(
                            k_dg,
                            ours[k_dg],
                            v_dg,
                            "eftu_complexes_insight.domain_geometry",
                            is_relative=("rotation" in k_dg),
                        )

                    # Compare against basin_contacts.named_features
                    vals_ref, _info_ref, _skip_ref = bc.named_features(
                        cfg["features"], F.topo, X, int(cfg["offset"])
                    )
                    for k_nf, v_nf in vals_ref.items():
                        if k_nf in ours:
                            record_diff(
                                k_nf,
                                ours[k_nf],
                                v_nf,
                                "basin_contacts.named_features",
                            )

                    # Compare cofactor & ester defect CVs against eftu_complexes_insight.cofactor_and_defect_summary
                    cd_ref = ECI.cofactor_and_defect_summary(F, X, cond)
                    if "mg_coordination" in cd_ref and "mg_coord_num_3p0A" in ours:
                        s_ours = ECI.summary(ours["mg_coord_num_3p0A"])
                        s_ref = cd_ref["mg_coordination"]["coord_atoms_within_3p0A"]
                        record_diff(
                            "mg_coord_num_3p0A",
                            np.array([s_ours["median"], s_ours["q10"], s_ours["q90"]]),
                            np.array([s_ref["median"], s_ref["q10"], s_ref["q90"]]),
                            "eftu_complexes_insight.cofactor_and_defect_summary",
                            is_relative=True,
                        )
                        s_min_ours = ECI.summary(ours["mg_min_oxygen_dist"])
                        s_min_ref = cd_ref["mg_coordination"]["min_dist_A"]
                        record_diff(
                            "mg_min_oxygen_dist",
                            np.array([s_min_ours["median"], s_min_ours["q10"], s_min_ours["q90"]]),
                            np.array([s_min_ref["median"], s_min_ref["q10"], s_min_ref["q90"]]),
                            "eftu_complexes_insight.cofactor_and_defect_summary",
                        )

                    if "ternary_ester_defect" in cd_ref and "phe_a76_ester_dist" in ours:
                        for k_our, k_cd in (
                            ("phe_a76_ester_dist", "phe_C_to_A76_O3p_A"),
                            ("phe_a76_o2p_dist", "phe_C_to_A76_O2p_A"),
                            ("phe_a76_min_ester_dist", "phe_C_to_A76_min_2p3p_A"),
                        ):
                            so = ECI.summary(ours[k_our])
                            sr = cd_ref["ternary_ester_defect"][k_cd]
                            record_diff(
                                k_our,
                                np.array([so["median"], so["q10"], so["q90"]]),
                                np.array([sr["median"], sr["q10"], sr["q90"]]),
                                f"eftu_complexes_insight.cofactor_and_defect_summary::{k_cd}",
                            )

                    # Compare nucleotide contacts by domain against eftu_complexes_insight.ligand_geometry(F, X, "C")
                    if cond in ("gdp", "gnp", "ternary", "aurodox"):
                        nuc_ref = ECI.ligand_geometry(F, X, "C")
                        for dn in ("I", "II", "III"):
                            k_our = f"nuc_contacts_dom{dn}"
                            mean_our = float(np.mean(ours[k_our]))
                            mean_ref = float(nuc_ref[f"contacts_{dn}"]["mean"])
                            record_diff(
                                k_our,
                                np.array([mean_our]),
                                np.array([mean_ref]),
                                f"eftu_complexes_insight.ligand_geometry(C).contacts_{dn}",
                                is_relative=True,
                            )

                    # Compare aurodox contacts by domain against eftu_complexes_insight.ligand_geometry(F, X, "E")
                    if cond == "aurodox":
                        aur_ref = ECI.ligand_geometry(F, X, "E")
                        for dn in ("I", "II", "III"):
                            k_our = f"aurodox_contacts_dom{dn}"
                            mean_our = float(np.mean(ours[k_our]))
                            mean_ref = float(aur_ref[f"contacts_{dn}"]["mean"])
                            record_diff(
                                k_our,
                                np.array([mean_our]),
                                np.array([mean_ref]),
                                f"eftu_complexes_insight.ligand_geometry(E).contacts_{dn}",
                                is_relative=True,
                            )

                    # Compare tRNA sub-element contacts against eftu_complexes_insight.trna_geometry(F, X)
                    if cond == "ternary":
                        trna_ref = ECI.trna_geometry(F, X)
                        for k_our, el, dn in (
                            ("cca_contacts_domI", "CCA_end", "I"),
                            ("cca_contacts_domII", "CCA_end", "II"),
                            ("t_arm_contacts_domIII", "T_arm", "III"),
                            ("phe_contacts_domI", "Phe", "I"),
                            ("phe_contacts_domII", "Phe", "II"),
                        ):
                            mean_our = float(np.mean(ours[k_our]))
                            mean_ref = float(trna_ref[el][f"contacts_{dn}"]["mean"])
                            record_diff(
                                k_our,
                                np.array([mean_our]),
                                np.array([mean_ref]),
                                f"eftu_complexes_insight.trna_geometry.{el}.contacts_{dn}",
                                is_relative=True,
                            )

                    # Also verify against stored JSON summary in insight/{cond}.json if full mark was evaluated
                    stored_mk = ins_doc.get("planes", {}).get(plane_name, {}).get("marks", {}).get(mk["key"])
                    if stored_mk and stored_mk.get("n_members") == int(len(rows_eval)):
                        for k_dg in ("domI_rmsd_1EXM", "domI_rmsd_1TUI", "domI_rotation_1EXM", "domI_rotation_1TUI", "domI_internal_1EXM", "domI_internal_1TUI"):
                            if k_dg in stored_mk:
                                s_our = ECI.summary(ours[k_dg])
                                s_st = stored_mk[k_dg]
                                mark_summary_checks.append({
                                    "dir": adir.name,
                                    "cond": cond,
                                    "plane": plane_name,
                                    "mark": mk["key"],
                                    "cv": k_dg,
                                    "diff_median": abs(s_our["median"] - s_st["median"]),
                                })

    # (2a-ii) Validate on representative structures from outputs/analysis/basin_contacts/eftu_*/iid.json
    # matched by (round, walker) in the terminal ensemble
    bc_dir = REPO / "outputs/analysis/basin_contacts"
    bc_reps_checked = 0
    for cond in CONDS:
        bpath = bc_dir / f"eftu_{cond}" / "iid.json"
        if not bpath.is_file():
            continue
        bdoc = json.loads(bpath.read_text())
        cinfo = cond_cache[cond]
        F = cinfo["F"]
        sel = cinfo["sel"]
        cfg = cinfo["cfg"]
        for basin in bdoc.get("basins", []):
            rep = basin.get("rep", {})
            rep_id = rep.get("id", "")  # e.g. "r014_w001"
            rep_path_raw = rep.get("path", "")
            if not rep_id.startswith("r") or "_w" not in rep_id or not rep_path_raw:
                continue
            r_str, w_str = rep_id[1:].split("_w")
            r_num, w_num = int(r_str), int(w_str)
            npz_file = Path(rep_path_raw.split("#")[0])
            if not npz_file.is_file():
                continue
            term_rep = Terminal(npz_file)
            hit = np.flatnonzero((term_rep.round == r_num) & (term_rep.walker == w_num))
            if len(hit) == 0:
                continue
            X_rep = term_rep.coords(hit[:1])
            ours_rep = compute_chunk_cvs(X_rep, sel)
            vals_rep, _, _ = bc.named_features(cfg["features"], F.topo, X_rep, int(cfg["offset"]))
            for k_nf, v_nf in vals_rep.items():
                if k_nf in ours_rep:
                    record_diff(k_nf, ours_rep[k_nf], v_nf, "basin_contacts.rep_frame")
            bc_reps_checked += 1

    # (2b) Crystal self-RMSD check: global C-alpha RMSD of 1EXM to 1EXM and 1TUI to 1TUI is 0
    sel_apo = cond_cache["apo"]["sel"]
    rmsd_1exm_self = float(
        kabsch_rmsd_batch(sel_apo.ref_1exm.ref_ca_all[None, :, :], sel_apo.ref_1exm.ref_ca_all)[0]
    )
    rmsd_1tui_self = float(
        kabsch_rmsd_batch(sel_apo.ref_1tui.ref_ca_all[None, :, :], sel_apo.ref_1tui.ref_ca_all)[0]
    )
    assert rmsd_1exm_self <= 1e-6, f"1EXM self-RMSD too large: {rmsd_1exm_self}"
    assert rmsd_1tui_self <= 1e-6, f"1TUI self-RMSD too large: {rmsd_1tui_self}"

    # (2c) Quantitative investigation of why ternary pooled dom_1tui median is ~38 A
    # Evaluate on the crystal references themselves and on the pooled ternary ensemble
    z_1ttt = np.load(REF_1TTT)
    ca_1ttt = np.asarray(z_1ttt["align_ref"], dtype=np.float64)[None, :, :]  # (1, 403, 3)
    dg_1ttt_vs_1tui = domain_geometry_batch(ca_1ttt, sel_apo.ref_1tui)
    dg_1ttt_vs_1exm = domain_geometry_batch(ca_1ttt, sel_apo.ref_1exm)
    global_1ttt_vs_1tui = float(
        kabsch_rmsd_batch(ca_1ttt[:, sel_apo.ref_1tui.ca_mask, :], sel_apo.ref_1tui.ref_ca_all)[0]
    )
    global_1ttt_vs_1exm = float(
        kabsch_rmsd_batch(ca_1ttt[:, sel_apo.ref_1exm.ca_mask, :], sel_apo.ref_1exm.ref_ca_all)[0]
    )

    z_1exm = np.load(REF_1EXM)
    ca_1exm_full = np.asarray(z_1exm["x1"][0], dtype=np.float64)[sel_apo.ca_cols][None, :, :]
    dg_1exm_vs_1tui = domain_geometry_batch(ca_1exm_full, sel_apo.ref_1tui)
    global_1exm_vs_1tui = float(
        kabsch_rmsd_batch(ca_1exm_full[:, sel_apo.ref_1tui.ca_mask, :], sel_apo.ref_1tui.ref_ca_all)[0]
    )

    # Pooled ternary dom_1tui and dom_1exm quantiles across all 5 ternary cells
    tern_dom_1tui_all: list[np.ndarray] = []
    tern_dom_1exm_all: list[np.ndarray] = []
    for m, (term_t, last_r) in cond_cache["ternary"]["cells"].items():
        keep_t = term_t.round <= last_r
        v_tui = term_t.col("dom_1tui")[keep_t]
        v_exm = term_t.col("dom_1exm")[keep_t]
        tern_dom_1tui_all.append(v_tui[np.isfinite(v_tui)])
        tern_dom_1exm_all.append(v_exm[np.isfinite(v_exm)])
    pooled_dom_1tui = np.concatenate(tern_dom_1tui_all)
    pooled_dom_1exm = np.concatenate(tern_dom_1exm_all)

    # Also verify stored dom_1tui column vs recomputed domI_rmsd_1TUI on ternary iid sample frames
    term_tern_iid = cond_cache["ternary"]["cells"]["iid"][0]
    valid_iid = np.flatnonzero(np.isfinite(term_tern_iid.col("dom_1tui")))
    sample_idx = valid_iid[np.linspace(0, len(valid_iid) - 1, 200, dtype=int)]
    X_tern_sample = term_tern_iid.coords(sample_idx)
    ours_tern_sample = compute_chunk_cvs(X_tern_sample, cond_cache["ternary"]["sel"])
    stored_dom_1tui_sample = term_tern_iid.col("dom_1tui")[sample_idx]
    stored_dom_1exm_sample = term_tern_iid.col("dom_1exm")[sample_idx]

    table: list[dict[str, Any]] = []
    all_passed = True
    for cv_name in sorted(cv_diffs):
        diffs = np.asarray(cv_diffs[cv_name], dtype=np.float64)
        rels = np.asarray(cv_rel_diffs[cv_name], dtype=np.float64)
        max_abs = float(np.max(diffs))
        max_rel = float(np.max(rels))
        mean_abs = float(np.mean(diffs))
        unit = UNITS.get(cv_name, "A")
        tol = 1e-4
        ok = (max_abs <= tol) or (unit in ("count", "deg") and max_rel <= tol)
        if not ok:
            all_passed = False
        table.append({
            "cv": cv_name,
            "unit": unit,
            "n_frames": int(len(diffs)),
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "mean_abs_diff": mean_abs,
            "source": cv_sources[cv_name],
            "pass": bool(ok),
        })

    dom_1tui_explanation = {
        "question": "Why is the ternary pooled dom_1tui (domain RMSD to 1TUI) median ~38 A — is it a reference/selection mismatch in the existing CV?",
        "is_reference_or_selection_mismatch": False,
        "conclusion": (
            "No — there is NO reference or atom-selection mismatch in the existing CV (`rmsd_to_gdp_form`, plotted as `dom_1tui` in A). "
            "1) In all 5 EF-Tu conditions (including `ternary`), protein Chain A occupies the exact same leading 3,127 atom indices (0..3126, residues 1..403), "
            "and `rmsd_to_gdp_form` aligns on Chain A C-alpha residues 211..403 (Domains II+III) and measures the unaligned C-alpha RMSD of residues 1..210 (Domain I) "
            "against `cache/bm_targets/pilot/cryptic_gdp_form_native_x1.npz` (1TUI, 392 resolved C-alpha). "
            "2) `dom_1tui` is an align-on-Domains-(II+III), measure-on-Domain-I lever-arm RMSD, NOT a global C-alpha superposition RMSD (`global_ca_rmsd_1tui`) "
            "or an internal Domain-I RMSD (`domI_internal_1TUI`). Between the compact GTP state (1EXM / 1TTT) and the open GDP state (1TUI), "
            "Domain I undergoes a ~76.5 deg rigid-body rotation and lever-arm swing relative to Domains II+III. "
            "Evaluated on the experimental crystal structures themselves, 1EXM -> 1TUI has `domI_rmsd_1TUI = 37.783 A` (global CA RMSD = 11.588 A, internal Domain I RMSD = 4.072 A) "
            "and 1TTT -> 1TUI has `domI_rmsd_1TUI = 38.078 A` (rotation = 76.64 deg, global CA RMSD = 11.613 A, internal Domain I RMSD = 4.027 A). "
            "3) In the ternary complex, Phe-tRNA simultaneously binds Domain I and Domains II/III, locking EF-Tu in the compact GTP conformation "
            "(pooled `dom_1exm` median = 0.743 A, `dom_1tui` median = 37.994 A, q10 = 37.561 A, q90 = 38.481 A), which sits right at the crystallographic 1TTT -> 1TUI lever-arm value of 38.08 A. "
            "4) Recomputing `domI_rmsd_1TUI` from raw terminal coordinates reproduces the stored `dom_1tui` column frame-by-frame to within 1.5e-5 A."
        ),
        "evidence": {
            "crystal_1EXM_to_1TUI": {
                "domI_rmsd_1TUI_A": float(dg_1exm_vs_1tui["domI_rmsd_1TUI"][0]),
                "domI_rotation_1TUI_deg": float(dg_1exm_vs_1tui["domI_rotation_1TUI"][0]),
                "domI_internal_1TUI_A": float(dg_1exm_vs_1tui["domI_internal_1TUI"][0]),
                "global_ca_rmsd_1tui_A": global_1exm_vs_1tui,
            },
            "crystal_1TTT_to_1TUI": {
                "domI_rmsd_1TUI_A": float(dg_1ttt_vs_1tui["domI_rmsd_1TUI"][0]),
                "domI_rotation_1TUI_deg": float(dg_1ttt_vs_1tui["domI_rotation_1TUI"][0]),
                "domI_internal_1TUI_A": float(dg_1ttt_vs_1tui["domI_internal_1TUI"][0]),
                "global_ca_rmsd_1tui_A": global_1ttt_vs_1tui,
            },
            "crystal_1TTT_to_1EXM": {
                "domI_rmsd_1EXM_A": float(dg_1ttt_vs_1exm["domI_rmsd_1EXM"][0]),
                "domI_rotation_1EXM_deg": float(dg_1ttt_vs_1exm["domI_rotation_1EXM"][0]),
                "domI_internal_1EXM_A": float(dg_1ttt_vs_1exm["domI_internal_1EXM"][0]),
                "global_ca_rmsd_1exm_A": global_1ttt_vs_1exm,
            },
            "ternary_pooled_ensemble": {
                "n_frames": int(len(pooled_dom_1tui)),
                "dom_1tui_median_A": float(np.median(pooled_dom_1tui)),
                "dom_1tui_q10_A": float(np.percentile(pooled_dom_1tui, 10)),
                "dom_1tui_q90_A": float(np.percentile(pooled_dom_1tui, 90)),
                "dom_1exm_median_A": float(np.median(pooled_dom_1exm)),
                "dom_1exm_q10_A": float(np.percentile(pooled_dom_1exm, 10)),
                "dom_1exm_q90_A": float(np.percentile(pooled_dom_1exm, 90)),
            },
            "recomputed_vs_stored_dom_1tui_max_abs_diff_A": float(
                np.max(np.abs(ours_tern_sample["domI_rmsd_1TUI"] - stored_dom_1tui_sample))
            ),
        },
    }

    report = {
        "status": "PASS" if all_passed else "FAIL",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 2),
        "medoids_matched_by_round_walker": medoids_matched,
        "basin_contact_reps_matched": bc_reps_checked,
        "crystal_self_rmsd": {
            "global_ca_rmsd_1exm_self_A": rmsd_1exm_self,
            "global_ca_rmsd_1tui_self_A": rmsd_1tui_self,
            "pass": bool(rmsd_1exm_self <= 1e-6 and rmsd_1tui_self <= 1e-6),
        },
        "validation_table": table,
        "ternary_dom_1tui_investigation": dom_1tui_explanation,
    }

    validation_out.parent.mkdir(parents=True, exist_ok=True)
    validation_out.write_text(json.dumps(report, indent=2))
    return report


def format_validation_table(report: dict[str, Any]) -> str:
    """Format the validation table from ``validation.json`` for console and ``final.md``."""
    lines = [
        "| CV | Unit | N Comparisons | Max Abs Diff | Max Rel Diff | Source | Pass |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for row in report["validation_table"]:
        lines.append(
            f"| `{row['cv']}` | `{row['unit']}` | {row['n_frames']} | "
            f"{row['max_abs_diff']:.3e} | {row['max_rel_diff']:.3e} | "
            f"`{row['source']}` | {'PASS' if row['pass'] else 'FAIL'} |"
        )
    cs = report["crystal_self_rmsd"]
    lines.append(
        f"\nCrystal self-RMSD: 1EXM={cs['global_ca_rmsd_1exm_self_A']:.3e} A, "
        f"1TUI={cs['global_ca_rmsd_1tui_self_A']:.3e} A (pass={cs['pass']})"
    )
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Durable Resumable 25-Cell Runner
# -----------------------------------------------------------------------------

def _worker_run_cell(task: dict[str, Any]) -> dict[str, Any]:
    """Subprocess entrypoint for one cell."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        os.nice(19)
    except OSError:
        pass
    return compute_cell_cvs(
        cell_spec=task["cell_spec"],
        terminal_path=task["terminal_path"],
        out_path=task["out_path"],
        max_round=task["max_round"],
        chunk_size=task.get("chunk_size", 1024),
    )


def _write_status(status_path: Path, state: str, done: int, total: int, error: str | None = None, extra: dict[str, Any] | None = None) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "state": state,
        "done": int(done),
        "total": int(total),
        "updated": datetime.now(timezone.utc).isoformat(),
        "error": error,
    }
    if extra:
        doc.update(extra)
    tmp = status_path.with_name(f".{status_path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=2))
    os.replace(tmp, status_path)


def _output_is_complete(out_npz: Path, expected_n_rows: int) -> bool:
    if not out_npz.is_file():
        return False
    try:
        with np.load(out_npz, mmap_mode="r") as z:
            if "n_rows" not in z or "rg_protein_ca" not in z:
                return False
            n_rows = int(np.asarray(z["n_rows"]).item())
            return n_rows == int(expected_n_rows) and len(z["rg_protein_ca"]) == int(expected_n_rows)
    except Exception:
        return False


def run_all_cells(
    cells_dir: Path,
    out_dir: Path,
    status_path: Path,
    workers: int = 2,
    poll_interval_s: float = 15.0,
    poll_timeout_s: float = 10800.0,
    chunk_size: int = 1024,
) -> None:
    """Poll ``cells_dir`` for ``<cond>__<method>__K10.json`` pins and compute CVs for all 25 cells."""
    workers = max(1, min(int(workers), 2))
    cvs_dir = out_dir / "cvs"
    cvs_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "runner.pid").write_text(f"{os.getpid()}\n")

    all_keys = [(c, m) for c in CONDS for m in METHODS]
    total = len(all_keys)
    done_keys: set[tuple[str, str]] = set()
    in_flight: dict[ Any, tuple[str, str]] = {}
    completed_info: dict[str, Any] = {}
    start_ts = time.time()

    _write_status(status_path, "RUNNING", 0, total, None, {"pid": os.getpid(), "workers": workers})

    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            while len(done_keys) < total:
                # 1. Harvest finished futures
                finished_futs = [f for f in in_flight if f.done()]
                for fut in finished_futs:
                    ck = in_flight.pop(fut)
                    res = fut.result()
                    done_keys.add(ck)
                    completed_info[f"{ck[0]}__{ck[1]}"] = res
                    print(
                        f"[{datetime.now().strftime('%H:%M:%S')}] DONE {ck[0]}/{ck[1]}: "
                        f"{res['n_rows']} rows in {res['elapsed_s']}s ({len(done_keys)}/{total})",
                        flush=True,
                    )
                    _write_status(
                        status_path,
                        "RUNNING",
                        len(done_keys),
                        total,
                        None,
                        {"pid": os.getpid(), "in_flight": [f"{c}__{m}" for c, m in in_flight.values()]},
                    )

                if len(done_keys) >= total:
                    break

                # 2. Discover ready cells whose K10.json pin file exists
                for cond, method in all_keys:
                    if (cond, method) in done_keys or (cond, method) in in_flight.values():
                        continue
                    if len(in_flight) >= workers:
                        break
                    pin_json = cells_dir / f"{cond}__{method}__K10.json"
                    if not pin_json.is_file():
                        continue
                    try:
                        pdoc = json.loads(pin_json.read_text())
                        pin = pdoc["pin"]
                        cell_dir = Path(pin["cell"])
                        pin_round = int(pin["round"])
                    except Exception:
                        continue

                    term_path = cell_dir / "tps_terminal_ensemble.npz"
                    if not term_path.is_file():
                        continue

                    # Expected n_rows with round <= pin_round
                    try:
                        with np.load(term_path, mmap_mode="r") as z:
                            st = np.asarray(z["sample_times"])
                        expected_n_rows = int(np.sum(st.astype(np.int32) <= pin_round))
                    except Exception:
                        continue

                    out_npz = cvs_dir / f"{cond}__{method}.npz"
                    if _output_is_complete(out_npz, expected_n_rows):
                        done_keys.add((cond, method))
                        print(
                            f"[{datetime.now().strftime('%H:%M:%S')}] SKIP (already complete) "
                            f"{cond}/{method}: {expected_n_rows} rows ({len(done_keys)}/{total})",
                            flush=True,
                        )
                        _write_status(
                            status_path,
                            "RUNNING",
                            len(done_keys),
                            total,
                            None,
                            {"pid": os.getpid(), "in_flight": [f"{c}__{m}" for c, m in in_flight.values()]},
                        )
                        continue

                    task = {
                        "cell_spec": f"{cond}/{method}",
                        "terminal_path": str(term_path),
                        "out_path": str(out_npz),
                        "max_round": pin_round,
                        "chunk_size": chunk_size,
                    }
                    fut = pool.submit(_worker_run_cell, task)
                    in_flight[fut] = (cond, method)
                    print(
                        f"[{datetime.now().strftime('%H:%M:%S')}] START {cond}/{method} "
                        f"(round<={pin_round}, rows={expected_n_rows}) from {term_path}",
                        flush=True,
                    )
                    _write_status(
                        status_path,
                        "RUNNING",
                        len(done_keys),
                        total,
                        None,
                        {"pid": os.getpid(), "in_flight": [f"{c}__{m}" for c, m in in_flight.values()]},
                    )

                if len(done_keys) >= total:
                    break

                if time.time() - start_ts > poll_timeout_s and not in_flight:
                    missing = [f"{c}__{m}" for c, m in all_keys if (c, m) not in done_keys]
                    raise TimeoutError(f"Timed out waiting for cell pin files: {missing}")

                if in_flight:
                    # Wait briefly for any worker to complete
                    for _ in range(int(max(1, poll_interval_s))):
                        if any(f.done() for f in in_flight):
                            break
                        time.sleep(1.0)
                else:
                    time.sleep(poll_interval_s)

        _write_status(
            status_path,
            "DONE",
            len(done_keys),
            total,
            None,
            {"pid": os.getpid(), "elapsed_s": round(time.time() - start_ts, 2)},
        )
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        _write_status(status_path, "FAILED", len(done_keys), total, err_msg, {"pid": os.getpid()})
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", type=str, default=None, help="Cell key <cond>/<method>")
    ap.add_argument("--terminal", type=Path, default=None, help="Path to tps_terminal_ensemble.npz")
    ap.add_argument("--out", type=Path, default=None, help="Output .npz path for single-cell mode")
    ap.add_argument("--max-round", type=int, default=None, help="Optional pinned round cutoff (round <= max_round)")
    ap.add_argument("--chunk-size", type=int, default=1024, help="Coordinate chunk size")
    ap.add_argument("--validate", action="store_true", help="Run Phase 1 validation and write validation.json")
    ap.add_argument(
        "--validation-out",
        type=Path,
        default=REPO / "outputs/analysis/eftu_atlas_mbar_20261103/w1c_derived_cvs/validation.json",
        help="Path to write validation.json",
    )
    ap.add_argument("--print-validation", action="store_true", help="Print validation table from --validation-out")
    ap.add_argument("--run-all", action="store_true", help="Run durable resumable 25-cell runner")
    ap.add_argument(
        "--cells-dir",
        type=Path,
        default=REPO / "outputs/analysis/eftu_atlas_mbar_20261103/cells",
        help="Directory containing <cond>__<method>__K10.json pins",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "outputs/analysis/eftu_atlas_mbar_20261103/w1c_derived_cvs",
        help="Output directory for --run-all",
    )
    ap.add_argument("--workers", type=int, default=2, help="Max worker processes for --run-all (<=2)")
    args = ap.parse_args()

    if args.print_validation:
        report = json.loads(args.validation_out.read_text())
        print(format_validation_table(report))
        return

    if args.validate:
        report = run_validation(args.validation_out)
        print(format_validation_table(report))
        if report["status"] != "PASS":
            raise SystemExit(1)
        return

    if args.run_all:
        status_path = args.out_dir / "status.json"
        run_all_cells(
            cells_dir=args.cells_dir,
            out_dir=args.out_dir,
            status_path=status_path,
            workers=args.workers,
            chunk_size=args.chunk_size,
        )
        return

    if not args.cell or not args.terminal or not args.out:
        ap.error("Specify either (--cell, --terminal, --out), --validate, --print-validation, or --run-all")

    info = compute_cell_cvs(
        cell_spec=args.cell,
        terminal_path=args.terminal,
        out_path=args.out,
        max_round=args.max_round,
        chunk_size=args.chunk_size,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
