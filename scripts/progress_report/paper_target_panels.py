#!/usr/bin/env python
"""Target-by-target figure pages: each target's free-energy surface with its structures as insets around it.

Each panel holds the best single surface of one target on its basin map (``basin_fes_by_method.py``), the basins
numbered, and two or three structure insets (``render_paper_insets.py``) joined to the point of the surface they
come from by a leader line. On the insets, arrows drawn over the render mark each conformational change between
basin 1 and the basin shown (their pixel positions are projected from the atoms by the renderer), and labels name
residues (UniProt numbering), domains and ligands.

    pixi run python -m scripts.progress_report.paper_target_panels --out <paper>/figures [--preview]

Writes ``fig_targets_boltz.pdf`` (chignolin, MAP2K1–FZC, Src kinase, EF-Tu), ``fig_targets_p38.pdf``
(p38α with SB203580, with 4-FPP, with both, without ligand), and ``fig_targets_confornet.pdf`` (PF0708, OCC_13226,
TSIB_1728) and ``fig_targets_confornet2.pdf`` (TM_1701, mdfA, bcMalT/ptsG): the transporters of the ConforNet ladder,
each on its inward/outward-facing plane with both references marked, drawn from the i.i.d. cell, with an inset for
every basin holding at least CN_MIN_IID i.i.d. samples and its state read from the lobe gaps (``cn_state``).

The Boltz-2 rows (``target_row``, PANELS) mark on the surface the basins of the map, CV regions counted directly in the
i.i.d. cell (``basin_fes_by_method.REGIONS``: EF-Tu's half-open and open forms, p38α's ligand swap), the Src tour stops
or a point read from an inset; populations come from the i.i.d. cell over all its draws where it holds at least MIN_IID
samples, else the sample count is printed; every leader rises to a rail above the row without crossing another
(``route_leaders``), and labels take the first place clear of marks, leaders and each other. Captions are computed from
the inset notes; every number behind the two pages goes to ``basin_structures/boltz_p38_figure_numbers.json``.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
BFES = _REPO / "outputs/analysis/basin_fes"
INS = _REPO / "outputs/analysis/paper_insets"

INK = "#26332a"
ARROW = "#8a6418"
SLATE = "#4b5f9e"
CAP = 12.0
#: Free energy, low to high: deep slate through sage to a pale sand; above the cap a light warm grey.
FES_CMAP = LinearSegmentedColormap.from_list("fes_soft", ["#24305a", "#3f5a92", "#5f8fa8", "#8dba8f", "#c9dcaa", "#f1efd9"])
ABOVE = (0.88, 0.88, 0.85, 1.0)

plt.rcParams.update({"font.size": 6, "font.family": "serif", "axes.linewidth": 0.45, "xtick.major.width": 0.45,
                     "ytick.major.width": 0.45, "pdf.fonttype": 42, "axes.edgecolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})

NM = {"ligand_pocket_dist", "rmsd_to_dfg_in", "rmsd_to_dfg_out", "rmsd_to_apo", "rg", "rmsd_to_lipid_open",
      "rmsd_to_atp_holo", "rmsd_to_state1", "rmsd_to_state2"}
CV_LABEL = {
    "d_asp3n_gly7o": "Asp3 N–Gly7 O (Å)", "d_asp3n_thr8o": "Asp3 N–Thr8 O (Å)",
    "ligand_rmsd_xtal": "ligand RMSD to crystal (Å)", "ligand_pocket_dist": "ligand–pocket distance (Å)",
    "ligand_contacts": "ligand–pocket contacts",
    "rmsd_to_dfg_in": "RMSD to inactive 2SRC (Å)", "rmsd_to_dfg_out": "RMSD to active-like 1Y57 (Å)",
    "rmsd_to_apo": "pocket RMSD to 1EXM (Å)", "rg": r"$R_g$ (Å)",
    "ligand_rmsd_site2_xtal": "RMSD to lipid-pocket pose (Å)",
    "rmsd_to_lipid_open": "lipid pocket, RMSD to holo (Å)",
    "rmsd_to_atp_holo": "ATP site, RMSD to holo (Å)",
    "rmsd_to_state1": "RMSD to inward-facing (Å)", "rmsd_to_state2": "RMSD to outward-facing (Å)",
}
METHOD = {"iid": "i.i.d.", "opes_metad": "OPES MetaD", "opes_explore": "OPES Explore",
          "composite_metad": "Composite MetaD", "composite_explore": "Composite Explore"}
BADGE = "①②③④"

#: Panel layout in inches inside a 3.3 x 3.0 in panel: the surface, and the boxes an inset may take.
PANEL_W, PANEL_H = 3.3, 3.0
FES_BOX = (0.42, 0.36, 1.18, 1.18)
SLOTS = {"R1": (1.78, 1.52, 1.50, 1.24), "R2": (1.78, 0.10, 1.50, 1.30), "T": (0.10, 1.72, 1.55, 1.04),
         "RB": (1.78, 0.10, 1.50, 2.66)}


def sc(cv: str) -> float:
    return 10.0 if cv in NM else 1.0


def arr(rows) -> np.ndarray:
    return np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)


def pct(p: float) -> str:
    if p >= 0.1:
        return f"{100 * p:.0f}%"
    if p >= 0.001:
        return f"{100 * p:.1f}%"
    return f"{p:.0e}".replace("e-0", "e-").replace("e-", "×10^-")


def pop_text(B: dict, k: int, method: str | None = None) -> str:
    if method:  # a surface without an i.i.d. reference: the population by the drawn method (named on the surface)
        p = B["cells"][method]["pop"][k - 1]
        if p >= 0.001:
            return pct(p)
        e = int(math.floor(math.log10(p)))
        return rf"${p / 10 ** e:.1f}\times10^{{{e}}}$"
    iid = B["cells"].get("iid")
    if iid and iid["n_basin"][k - 1] >= 20:
        p = iid["pop"][k - 1]
        if p >= 0.001:
            return pct(p)
        e = int(math.floor(math.log10(p)))
        return rf"${p / 10 ** e:.1f}\times10^{{{e}}}$"
    n = iid["n_basin"][k - 1] if iid else 0
    return f"{n} i.i.d. sample{'s' if n != 1 else ''}"


# ------------------------------------------------------------------------------------------------- panels
def notes(stem: str) -> dict:
    """The notes ``render_paper_insets`` wrote for inset ``stem``."""
    return json.loads((INS / f"{stem}.json").read_text())["notes"]


def pop_fmt(p: float) -> str:
    """A population on the Boltz-2 pages: two decimals near one (99.98%), else as ``pct``, below 0.1% as a power."""
    if 0.995 <= p < 0.99995:
        return f"{100 * p:.2f}%"
    if p >= 0.001:
        return pct(p)
    e = int(math.floor(math.log10(p)))
    return rf"${p / 10 ** e:.1f}\times10^{{{e}}}$"


#: A population is quoted from the i.i.d. cell when it holds at least this many samples of the basin or region; below
#: that, the number of samples (as on the ConforNet pages, CN_MIN_IID).
MIN_IID = 20


def iid_of(B: dict, src: tuple) -> tuple[float, int]:
    """(population, samples) of a basin (``("basin", k)``) or a CV region (``("region", name)``,
    basin_fes_by_method.REGIONS) in the i.i.d. cell."""
    iid = B["cells"]["iid"]
    if src[0] == "basin":
        return iid["pop"][src[1] - 1], iid["n_basin"][src[1] - 1]
    r = iid["regions"][src[1]]
    return r["pop"], r["n"]


def iid_text(B: dict, src: tuple) -> str:
    p, n = iid_of(B, src)
    return pop_fmt(p) if n >= MIN_IID else f"{n} i.i.d. sample{'s' if n != 1 else ''}"


def _deg(v: float) -> str:
    return f"{v:+.0f}°".replace("-", "−")


#: Per target: the surface (method), the marks on it (``marks``: a basin of the map, a CV region of
#: basin_fes_by_method.REGIONS at the median of its i.i.d. draws, a stop of the Src tour, or a point read from an inset's
#: notes; ``text`` is the number in the mark and on its inset, ``pop`` the basin or region its population comes from),
#: overlays (``boxes``: CV regions drawn as dotted windows over the span of their i.i.d. draws; ``path``: marks joined
#: in order), extra room on the plane (``pad``: left, right, bottom, top, fractions of the range), and the insets: image
#: stem, the mark it shows, caption (a function of the target's numbers) and labels (anchor -> text; residue anchors
#: "res:..." label themselves). Captions and the numbers behind them are read from the inset notes
#: (render_paper_insets), never typed in.
NB = "\u00a0"  # a space a caption is not broken at (between a residue and its atom, a number and its unit)


def _chig_caption(key: str) -> str:
    if key == "folded":
        return f"folded β-hairpin; H-bonds Asp3{NB}N–Thr8{NB}O and Asp3{NB}O–Gly7{NB}N (dashed)"
    r = notes("chignolin_frayed")
    return (f"frayed hairpin, Tyr2–Trp9 packed (OPES MetaD walker at the median excursion, Asp3{NB}N–Thr8{NB}O "
            f"{r['rep']['d_N3_O8']:.1f}{NB}Å)")


def _mek_caption(key: str) -> str:
    a, b = notes("mek1_lig_b1"), notes("mek1_lig_b2")
    if key == "lig1":
        return f"ring (gold) anti, torsion {a['torsion_C17_O18_C19_C20']:.0f}°; NH$_2$ to Ser194{NB}O, Asn195"
    return (f"ring turned {abs(b['torsion_C17_O18_C19_C20'] - a['torsion_C17_O18_C19_C20']):.0f}° about the O–C bond "
            f"(torsion {b['torsion_C17_O18_C19_C20']:.0f}°); NH$_2$ to Ser150, Asp152")


def _src_caption(key: str) -> str:
    return {"A": "tip of the upper tongue", "B": "minimum: inactive, as 2SRC",
            "C": "bottom of the lower lobe"}[key]


def _eftu_caption(key: str) -> str:
    n = notes({"b1": "eftu_b1", "half": "eftu_half", "open": "eftu_open"}[key])["rep"]
    if key == "b1":
        return "compact"
    if key == "half":
        return f"half-open: switch I refolded, domain I turned {n['theta_I_deg_vs_1EXM']:.0f}°"
    return f"open GDP form, {n['ca_rmsd_1TUI_A']:.1f}{NB}Å from 1TUI"


def _p38_caption(key: str) -> str:
    if key == "spread":
        return f"the {notes('1a9u_spread')['n_poses']} i.i.d. poses saved in the basin"
    if key == "lipid":
        b2 = notes("p38_gg5_b2")
        return (f"the lipid pocket: Trp197 closed (χ1 {_deg(notes('p38_gg5_lipid')['trp197_chi1'])}), as in "
                f"{b2['trp197_closed']} of the {b2['n_iid']}")
    a = notes("p38_apo_b1")["tyr35_chi1"]
    if key == "apo1":
        return f"Tyr35 χ1 {_deg(a['1'])}: folded over the ATP site"
    return f"Tyr35 χ1 {_deg(a['2'])}: swung out, site open"


PANELS = {
    "chignolin": dict(
        title="Chignolin", method="iid", cap=14.0, order=["folded", "FES", "frayed"],
        marks=[dict(key="b1", at=("basin", 1), text="1"),
               dict(key="frayed", at=("note", "chignolin_frayed", "d_N3_O7", "d_N3_O8"), style="diamond")],
        insets={"folded": dict(stem="chignolin_folded", mark="b1", caption=lambda: _chig_caption("folded"),
                               labels={"Tyr2": "Tyr2", "Trp9": "Trp9"}),
                "frayed": dict(stem="chignolin_frayed", mark="frayed", caption=lambda: _chig_caption("frayed"),
                               nobadge=True, labels={"Tyr2": "Tyr2", "Trp9": "Trp9"})}),
    "mek1": dict(
        title="MAP2K1–FZC", method="opes_metad", order=["whole", "lig1", "FES", "lig2"],
        marks=[dict(key="b1", at=("basin", 1), text="1"), dict(key="b2", at=("basin", 2), text="2"),
               dict(key="b3", at=("basin", 3), text="3")],
        insets={"whole": dict(stem="mek1_whole", mark="b1", caption=lambda: "FZC in the ATP site", nobadge=True,
                              labels={"ligand": "FZC"}),
                "lig1": dict(stem="mek1_lig_b1", mark="b1", caption=lambda: _mek_caption("lig1"),
                             labels={"amine": "NH$_2$"}),
                "lig2": dict(stem="mek1_lig_b2", mark="b2", caption=lambda: _mek_caption("lig2"),
                             labels={"amine": "NH$_2$"})}),
    "kinase": dict(
        title="Src kinase", method="opes_metad", order=["A", "B", "FES", "C"], path=["A", "B", "C"],
        marks=[dict(key=s, at=("stop", "src_tour_A", s), text=s, style="stop") for s in "ABC"],
        insets={"A": dict(stem="src_tour_A", mark="A", caption=lambda: _src_caption("A"),
                          labels={"aC": "αC", "seg413": "Asp413–Ala418", "Gln420": "Gln420"}),
                "B": dict(stem="src_tour_B", mark="B", caption=lambda: _src_caption("B"),
                          labels={"aC": "αC", "Aloop": "A-loop", "Tyr416": "Tyr416"}),
                "C": dict(stem="src_tour_C", mark="C", caption=lambda: _src_caption("C"),
                          labels={"aC": "αC", "preaC": "pre-αC loop", "glyloop": "Gly-rich loop"})}),
    "cryptic": dict(
        title="EF-Tu", method="iid", order=["b1", "FES", "half", "open"], boxes=["half_open", "open"],
        pad=(0.0, 0.07, 0.0, 0.0),
        marks=[dict(key="b1", at=("basin", 1), text="1", pop=("region", "compact")),
               dict(key="half", at=("region", "half_open"), text="2"),
               dict(key="open", at=("region", "open"), text="3")],
        insets={"b1": dict(stem="eftu_b1", mark="b1", caption=lambda: _eftu_caption("b1"), big_labels=True,
                           labels={"domI": "I", "domII": "II", "domIII": "III", "effector": "effector region"}),
                "half": dict(stem="eftu_half", mark="half", caption=lambda: _eftu_caption("half"), big_labels=True,
                             labels={"domI": "I", "domII": "II", "domIII": "III", "hairpin": "β-hairpin"}),
                "open": dict(stem="eftu_open", mark="open", caption=lambda: _eftu_caption("open"), big_labels=True,
                             labels={"domI": "I", "domII": "II", "domIII": "III"})}),
    "1a9u": dict(
        title="p38α–SB203580 (1a9u)", method="iid", order=["whole", "FES", "spread"],
        marks=[dict(key=f"b{k}", at=("basin", k), text=str(k)) for k in (1, 2, 3)],
        insets={"whole": dict(stem="1a9u_whole", mark="b1", caption=lambda: "SB203580 in the ATP site",
                              labels={"ligand": "SB203580"}),
                "spread": dict(stem="1a9u_spread", mark="b1", caption=lambda: _p38_caption("spread"), nobadge=True,
                               labels={})}),
    "p38_gg5": dict(
        title="p38α + 4-FPP", method="iid", order=["b1", "FES", "b2", "lipid"],
        marks=[dict(key="b1", at=("basin", 1), text="1"), dict(key="b2", at=("basin", 2), text="2")],
        insets={"b1": dict(stem="p38_gg5_b1", mark="b1", caption=lambda: "4-FPP in the ATP site",
                           labels={"GG5": "4-FPP", "lipid_pocket": "lipid pocket"}),
                "b2": dict(stem="p38_gg5_b2", mark="b2", caption=lambda: "4-FPP in the lipid pocket",
                           labels={"GG5": "4-FPP"}),
                "lipid": dict(stem="p38_gg5_lipid", mark="b2", caption=lambda: _p38_caption("lipid"), nobadge=True,
                              labels={})}),
    "p38_sb2_gg5": dict(
        title="p38α + SB203580 + 4-FPP", method="iid", order=["b1", "swap", "FES"],
        marks=[dict(key="b1", at=("basin", 1), text="1"), dict(key="swap", at=("region", "swap"), text="2"),
               dict(key="b2", at=("basin", 2), text="3")],
        insets={"b1": dict(stem="p38_sb2_gg5_b1", mark="b1",
                           caption=lambda: "SB203580 in the ATP site, 4-FPP in the lipid pocket",
                           labels={"SB2": "SB203580", "GG5": "4-FPP"}),
                "swap": dict(stem="p38_sb2_gg5_b2", mark="swap", caption=lambda: "the ligands swap sites",
                             labels={"SB2": "SB203580", "GG5": "4-FPP"})}),
    "p38_apo": dict(
        title="p38α, no ligand", method="iid", order=["b1", "FES", "b2"],
        marks=[dict(key="b1", at=("basin", 1), text="1"), dict(key="b2", at=("basin", 2), text="2")],
        insets={"b1": dict(stem="p38_apo_b1", mark="b1", caption=lambda: _p38_caption("apo1"),
                           labels={"Tyr35": "Tyr35", "ligand_site": "ATP site"}),
                "b2": dict(stem="p38_apo_b2", mark="b2", caption=lambda: _p38_caption("apo2"),
                           labels={"Tyr35": "Tyr35", "ligand_site": "ATP site"})}),
}
#: The ConforNet transporters: name on the figure and fold. Sequence identity to PF0708 (Needleman–Wunsch) and the
#: structural distance d_TM from PF0708 come from ``confornet_dtm.py`` (``DTM``).
CN_ROWS = {"PF0708": ("PF0708 (PfMATE)", "MATE"), "OCC_13226": ("OCC_13226", "MATE"),
           "TSIB_1728": ("TSIB_1728", "MATE"), "TM_1701": ("TM_1701", "MATE"), "mdfA": ("mdfA", "MFS"),
           "ptsG": ("bcMalT (ptsG)", "EIIC")}
DTM = _REPO / "outputs/analysis/confornet_dtm/dtm.json"
#: Every ConforNet surface is the i.i.d. cell's, so that populations are exact (pop_text gives a count below 20).
CN_METHOD = "iid"
#: A basin is shown (an inset, joined to the surface) when the i.i.d. cell holds at least this many of its samples.
CN_MIN_IID = 20

#: Static core and moving part, by fold (as in render_paper_insets.CN_PARTS).
CN_PARTS = {"MATE": ("N-lobe", "C-lobe"), "MFS": ("C-domain", "N-domain"), "EIIC": ("scaffold", "transport domain")}

#: What a basin is, from its representative's lobe gaps (render_paper_insets notes ``lobe_gap_A``: the distance between
#: the centroids of the static and the moving part on the periplasmic and on the cytoplasmic half of the protein).
#: On each side s the openness is o_s = (gap_s - closed_s) / (open_s - closed_s), where open_s is the gap of the
#: reference that is open on that side (OF on the periplasmic side, IF on the cytoplasmic side) and closed_s that of the
#: other reference: 0 is as closed as the closed reference, 1 as open as the open one. Thresholds:
#:   a side is closed      when o_s <= CN_CLOSED = 0.25 (its gap is below the open reference's by at least three
#:                         quarters of the closed-to-open span), else open, and "partly closed" while o_s < CN_WIDE = 0.75;
#:   off the IF-OF path    when a half of the moving part has moved away from the other reference by more than
#:                         CN_OFFPATH = 0.25 of the distance between the references (``fraction_toward_other`` < -0.25).
#: outward-facing: periplasm open, cytoplasm closed; inward-facing: the reverse; occluded: closed on both sides;
#: neither: off the path, or open on both sides. Off the path is tested first.
CN_CLOSED, CN_WIDE, CN_OFFPATH = 0.25, 0.75, -0.25
SIDES = ("periplasmic", "cytoplasmic")


def cn_shown(t: str) -> tuple[int, ...]:
    """Basins of ConforNet target ``t`` that get an inset: every basin of the map holding at least CN_MIN_IID i.i.d.
    samples (a map with one basin: that one; none reaching it: the most-sampled one). Shared with the renderer."""
    n = json.loads((BFES / f"{t}.json").read_text())["cells"][CN_METHOD]["n_basin"]
    return tuple(k + 1 for k, v in enumerate(n) if v >= CN_MIN_IID) or (int(np.argmax(n)) + 1,)


def cn_state(t: str, k: int) -> dict:
    """The state of basin ``k`` of ``t`` from its inset notes (see CN_CLOSED), with the numbers behind it."""
    n = json.loads((INS / f"cn_{t}_b{k}.json").read_text())["notes"]
    ref = n.get("lobe_gap_ref_A") or json.loads((INS / f"cn_{t}_refs.json").read_text())["notes"]["lobe_gap_A"]
    opened = {"periplasmic": ref["OF"]["periplasmic"], "cytoplasmic": ref["IF"]["cytoplasmic"]}
    closed = {"periplasmic": ref["IF"]["periplasmic"], "cytoplasmic": ref["OF"]["cytoplasmic"]}
    gap = n["lobe_gap_A"]
    o = {s: (gap[s] - closed[s]) / (opened[s] - closed[s]) for s in SIDES}
    way = n["fraction_toward_other"]
    peri, cyto = (o[s] > CN_CLOSED for s in SIDES)
    other = "IF" if n["nearer"] == "OF" else "OF"
    if min(way.values()) < CN_OFFPATH:
        cls, text = "neither", f"neither state: beyond {n['nearer']}, away from {other}"
    elif peri and not cyto:
        cls, text = "outward-facing", "outward-facing" + (", periplasm partly closed" if o["periplasmic"] < CN_WIDE else "")
    elif cyto and not peri:
        cls, text = "inward-facing", "inward-facing" + (", cytoplasm partly closed" if o["cytoplasmic"] < CN_WIDE else "")
    elif not peri and not cyto:
        cls, text = "occluded", "occluded"
    else:
        cls, text = "neither", "neither state: open on both sides"
    rep = n.get("rep_A", n["centre_A"])
    return {"class": cls, "text": text, "rep_rmsd_A": {"IF": rep[0], "OF": rep[1]},
            "centre_rmsd_A": {"IF": n["centre_A"][0], "OF": n["centre_A"][1]}, "nearer": n["nearer"],
            "lobe_gap_A": gap, "ref_lobe_gap_A": ref, "openness": o, "fraction_toward_other": way,
            "rep": n.get("rep"), "thresholds": {"closed": CN_CLOSED, "wide": CN_WIDE, "off_path": CN_OFFPATH}}


def _cn_caption(t: str, k: int) -> list[str]:
    """The caption of a basin inset as lines: the state (split after its first comma or colon) and the RMSD of the
    representative to each reference; draw_inset puts the population in front."""
    s = cn_state(t, k)
    cut = min((i for i in (s["text"].find(", "), s["text"].find(": ")) if i >= 0), default=-1)
    head = [s["text"]] if cut < 0 else [s["text"][:cut + 1], s["text"][cut + 2:]]
    return head + [f"{s['rep_rmsd_A']['IF']:.1f} / {s['rep_rmsd_A']['OF']:.1f} Å from IF / OF"]


def cn_panel(t: str) -> dict:
    """The panel of ConforNet target ``t``: the i.i.d. surface, the references inset on the left, and the shown basins
    on the right, ordered by decreasing RMSD to IF of their centres so that the leaders (up from each basin, along the
    top, down into its inset) nest without crossing."""
    name, fold = CN_ROWS[t]
    D = json.loads(DTM.read_text())[t]
    B = json.loads((BFES / f"{t}.json").read_text())
    show = sorted(cn_shown(t), key=lambda k: -B["basins"][k - 1]["centre"][0])
    parts = dict(zip(("moving", "static"), CN_PARTS[fold][::-1]))  # the moving part labelled first
    return dict(title=f"{name} · {fold} · id. {D['seq_identity']:.3f} · $d_{{\\mathrm{{TM}}}}$ {D['d_tm']:.3f}",
                method=CN_METHOD, refs=True, cn=True, order=["refs", "FES"] + [f"b{k}" for k in show],
                identity=D["seq_identity"], d_tm=D["d_tm"],
                insets={"refs": dict(stem=f"cn_{t}_refs", at=("ref", "IF"), nobadge=True, fit_labels=True,
                                     caption="references: IF (colour) over OF (grey)", no_scale_note=True, labels=parts),
                        **{f"b{k}": dict(stem=f"cn_{t}_b{k}", at=("basin", k), caption=None, no_scale_note=True,
                                         fit_labels=True, labels=parts) for k in show}})


ARROW_TEXT = {"GG5": "", "SB2": "", "domain I swing": "", "pose spread": "", "SH2 βD": "", "SH2 loop": "",
              "A-loop tip": "", "Gly-rich loop": "", "strand 2 peels off": "",
              "amine swings": "", "Tyr35 swings": "", "αC": "", "A-loop (N)": "", "A-loop (C)": "",
              "Asp413–Ala418": "", "pre-αC loop": ""}


def place(fig, x0: float, y0: float, box: tuple[float, float, float, float], aspect: float | None = None):
    """Axes at ``box`` (x, y, w, h in panel inches) of the panel at figure inches (x0, y0); for an image of
    ``aspect`` = h/w, shrink to fit and centre."""
    FW, FH = fig.get_size_inches()
    x, y, w, h = box
    if aspect is not None:
        if h / w > aspect:
            nh = w * aspect
            y, h = y + (h - nh) / 2, nh
        else:
            nw = h / aspect
            x, w = x + (w - nw) / 2, nw
    return fig.add_axes([(x0 + x) / FW, (y0 + y) / FH, w / FW, h / FH])


def draw_fes(ax, t: str, method: str, cap: float = CAP, label: bool = True) -> tuple[dict, dict]:
    """The cell's smoothed fine-grid surface as filled contours, grey above ``cap``, thin isolines, and the pooled
    basins as soft dashed outlines. Without ``label`` the method label is left to the caller (``_cn_labels``), and the
    surface's cell centres and mask are kept in ``B["_surface"]``."""
    from scipy.ndimage import gaussian_filter, zoom

    B = json.loads((BFES / f"{t}.json").read_text())
    c = B["cells"][method]
    f = arr(c["f_hi"])  # [iy][ix]
    sx, sy = sc(B["cv_x"]), sc(B["cv_y"])
    nh = f.shape[0]
    ext = [B["x"][0] * sx, B["x"][1] * sx, B["y"][0] * sy, B["y"][1] * sy]
    xs = np.linspace(ext[0], ext[1], nh + 1); ys = np.linspace(ext[2], ext[3], nh + 1)
    xc, yc = 0.5 * (xs[1:] + xs[:-1]), 0.5 * (ys[1:] + ys[:-1])
    fin = np.isfinite(f)
    ax.contourf(xc, yc, np.where(fin & (f <= cap), f, np.nan), levels=np.linspace(0, cap, 25), cmap=FES_CMAP, zorder=1)
    ax.contourf(xc, yc, np.where(fin & (f > cap), 1.0, np.nan), levels=[0.5, 1.5], colors=[ABOVE[:3]], zorder=1)
    step = 2.0 if cap <= 20 else 20.0
    ax.contour(xc, yc, np.where(fin, f, np.nan), levels=np.arange(step, cap + 1e-6, step), colors=[INK], linewidths=0.25,
               alpha=0.45, zorder=2)
    nb = int(B["nb"])
    lab = np.array(B["labels"]).T  # [iy][ix] on the coarse grid
    xb = np.linspace(ext[0], ext[1], nb + 1); yb = np.linspace(ext[2], ext[3], nb + 1)
    outlines = []
    for k in range(1, len(B["basins"]) + 1):
        m = gaussian_filter(zoom((lab == k).astype(float), nh / nb, order=1), 1.5)
        cs = ax.contour(xc, yc, m, levels=[0.5], colors=[INK], linewidths=0.5, linestyles=[(0, (3, 1.5))], zorder=3)
        outlines += [pth.vertices for pth in cs.get_paths()]
    jj, ii = np.nonzero(fin | (zoom((lab > 0).astype(float), nh / nb, order=0) > 0.5))
    x0, x1 = xs[max(ii.min() - 4, 0)], xs[min(ii.max() + 5, nh)]
    y0, y1 = ys[max(jj.min() - 4, 0)], ys[min(jj.max() + 5, nh)]
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_xlabel(CV_LABEL.get(B["cv_x"], B["cv_x"]), fontsize=5.2, labelpad=1)
    ax.set_ylabel(CV_LABEL.get(B["cv_y"], B["cv_y"]), fontsize=5.2, labelpad=1)
    ax.tick_params(labelsize=4.6, length=1.5, pad=1)
    pts = {k + 1: (b["centre"][0] * sx, b["centre"][1] * sy) for k, b in enumerate(B["basins"])}
    if not label:
        B["_surface"] = (xc, yc, fin & (f <= cap))
        B["_outlines"] = outlines
        return B, pts
    # the method label goes in the emptiest corner: no basin near it, least surface under it
    fx_ = (xc - x0) / (x1 - x0)
    fy_ = (yc - y0) / (y1 - y0)
    best = None
    for cx, cy in ((1, 0), (0, 1), (1, 1), (0, 0)):
        inx = (fx_ > 0.55) if cx else (fx_ < 0.45)
        iny = (fy_ > 0.78) if cy else (fy_ < 0.22)
        dens = float(np.mean(np.isfinite(f[np.ix_(iny, inx)]) & (f[np.ix_(iny, inx)] <= cap))) if inx.any() and iny.any() else 0.0
        near = sum(1 for q in pts.values()  # inside the footprint of the label (about 2/3 of the width, 1/6 of the height)
                   if (((q[0] - x0) / (x1 - x0) > 0.33) if cx else ((q[0] - x0) / (x1 - x0) < 0.67))
                   and (((q[1] - y0) / (y1 - y0) > 0.8) if cy else ((q[1] - y0) / (y1 - y0) < 0.2)))
        score = 10 * near + dens
        if best is None or score < best[0]:
            best = (score, cx, cy)
    _, cx, cy = best
    ax.text(0.97 if cx else 0.03, 0.97 if cy else 0.03, f"{METHOD[method]} · {c['round']:,} rounds", transform=ax.transAxes,
            fontsize=4.4, ha="right" if cx else "left", va="top" if cy else "bottom", zorder=10,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    return B, pts


def draw_inset(fig, x0, y0, spec: dict, B: dict, k, box):
    d = json.loads((INS / f"{spec['stem']}.json").read_text())
    img = plt.imread(INS / d["png"])
    h, w = img.shape[:2]
    ax = place(fig, x0, y0, box, aspect=h / w)
    ax.imshow(img)
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    ax.set_xticks([]); ax.set_yticks([])
    opaque_edge = img.shape[2] == 4 and float(np.median(img[:3, :, 3])) > 0.9
    if spec.get("frame_cut") and img.shape[2] == 4:  # a render cut by the image's edge reads as a window: framed
        a = img[..., 3] > 0.5
        opaque_edge = opaque_edge or max(a[:2].mean(), a[-2:].mean(), a[:, :2].mean(), a[:, -2:].mean()) > 0.15
    for sp in ax.spines.values():
        sp.set_visible(opaque_edge)
        sp.set_linewidth(0.5)
        sp.set_color(INK)
    if not opaque_edge:
        ax.set_frame_on(False)
    # arrows over the render
    for a in d["arrows"]:
        if a.get("kind") in ("axis", "spin"):  # a rotation axis: dashed, no head
            ax.plot([a["from"][0], a["to"][0]], [a["from"][1], a["to"][1]], ls=(0, (2.5, 1.5)), lw=0.9, color=INK,
                    zorder=5)
            if a["kind"] == "spin":  # the rotation symbol: an arc wrapped around the axis, arrowhead at its end
                f0, f1 = np.array(a["from"]), np.array(a["to"])
                u = (f1 - f0) / np.linalg.norm(f1 - f0)
                n = np.array([-u[1], u[0]])
                c = f0 + 0.72 * (f1 - f0)
                r1, r2 = 0.085 * w, 0.03 * w
                ts = np.radians(np.linspace(-160, 150, 60))
                pts = np.stack([c + r1 * np.cos(tt) * n + r2 * np.sin(tt) * u for tt in ts])
                from matplotlib.path import Path as MPath

                ax.add_patch(FancyArrowPatch(path=MPath(pts), arrowstyle="-|>,head_length=4.2,head_width=2.2", lw=1.3,
                                             color=ARROW, zorder=6))
                lab_at = c - 1.6 * r1 * n
                ax.annotate(a["label"], lab_at, ha="center", va="center", fontsize=5.6, color=ARROW, fontweight="bold",
                            zorder=7, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
            continue
        style = "<|-|>,head_length=3.2,head_width=1.7" if a.get("both") else "-|>,head_length=3.6,head_width=1.9"
        ax.add_patch(FancyArrowPatch(a["from"], a["to"], arrowstyle=style, connectionstyle=f"arc3,rad={a['rad']}",
                                     lw=1.25, color=ARROW, shrinkA=1, shrinkB=1, zorder=5))
        txt = ARROW_TEXT.get(a["label"], a["label"])
        if txt:
            mx, my = (a["from"][0] + a["to"][0]) / 2, (a["from"][1] + a["to"][1]) / 2
            ax.annotate(txt, (mx, my), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=4.3,
                        color=ARROW, style="italic", zorder=6)
    for a in d.get("arcs", []):  # a rotation about an axis seen end-on: an arc around it, arrow at the end
        c = np.array(a["center"]); u, v = np.array(a["from"]) - c, np.array(a["to"]) - c
        t1, t2 = math.atan2(u[1], u[0]), math.atan2(v[1], v[0])
        dt = (t2 - t1 + math.pi) % (2 * math.pi) - math.pi
        r = max(0.5 * (np.linalg.norm(u) + np.linalg.norm(v)), 0.16 * w)
        ts = np.linspace(t1, t1 + dt, 40)
        from matplotlib.path import Path as MPath

        pts = np.stack([c[0] + r * np.cos(ts), c[1] + r * np.sin(ts)], 1)
        ax.add_patch(FancyArrowPatch(path=MPath(pts), arrowstyle="-|>,head_length=3.6,head_width=1.9", lw=1.1,
                                     color=ARROW, zorder=6))
        mid = t1 + dt / 2
        ax.annotate(a["label"], (c[0] + 1.18 * r * math.cos(mid), c[1] + 1.18 * r * math.sin(mid)), ha="center",
                    va="center", fontsize=5.0, color=ARROW, fontweight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
    for m in d["marks"]:
        ax.add_patch(Circle(m["at"], m["r_px"], fill=False, ls=(0, (2, 1.5)), lw=0.7, ec=SLATE, zorder=5))
    # labels: residues (UniProt numbering) and named anchors
    lab = dict(spec.get("labels", {}))
    for key in d["anchors"]:
        if key.startswith("res:"):
            lab[key] = key[4:]
    if spec.get("fit_labels"):  # labels kept inside the image and off the arrows (and each other)
        from matplotlib.transforms import Bbox

        renderer, px = fig.canvas.get_renderer(), fig.dpi / 72
        hard = []
        for a in d["arrows"]:
            p0, p1 = ax.transData.transform(a["from"]), ax.transData.transform(a["to"])
            # the arrow as drawn: arc3 bends the shaft into a quadratic Bezier about this control point
            ctl = (p0 + p1) / 2 + a.get("rad", 0.0) * np.array([p1[1] - p0[1], -(p1[0] - p0[0])])
            for u in np.linspace(0, 1, 50):
                c = (1 - u) ** 2 * p0 + 2 * (1 - u) * u * ctl + u ** 2 * p1
                r = (2.6 if u > 0.8 else 1.2) * px  # shaft, then the head
                hard.append(Bbox.from_extents(c[0] - r, c[1] - r, c[0] + r, c[1] + r))
        for ln in d.get("lines", []):  # drawn in the render (hydrogen bonds)
            p0, p1 = ax.transData.transform(ln["from"]), ax.transData.transform(ln["to"])
            for u in np.linspace(0, 1, 30):
                c = p0 + u * (p1 - p0)
                hard.append(Bbox.from_extents(c[0] - px, c[1] - px, c[0] + px, c[1] + px))
        for a in d["arrows"]:  # the rotation symbol of a spin axis, and its label (draw_inset's geometry)
            if a.get("kind") == "spin":
                f0, f1 = np.array(a["from"]), np.array(a["to"])
                u_ = (f1 - f0) / np.linalg.norm(f1 - f0)
                cc = f0 + 0.72 * (f1 - f0)
                q0, q1 = ax.transData.transform(cc - 0.18 * w * np.array([-u_[1], u_[0]]) - 0.05 * w * u_), \
                    ax.transData.transform(cc + 0.18 * w * np.array([-u_[1], u_[0]]) + 0.05 * w * u_)
                hard.append(Bbox.from_extents(min(q0[0], q1[0]), min(q0[1], q1[1]), max(q0[0], q1[0]), max(q0[1], q1[1])))
    for key, text in lab.items():
        if key not in d["anchors"] or not text:
            continue
        x, y = d["anchors"][key]
        big = spec.get("big_labels") and key.startswith("dom")
        edge = x > 0.78 * w  # near the right edge: the label goes to the left of its point
        style = dict(fontsize=6.5 if big else 4.4, fontweight="bold" if big else "normal", color=INK, zorder=7,
                     bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72))
        if spec.get("fit_labels") and not big:
            # the usual place first, then centred over or under the point (the label stays on its part), then the
            # other side
            side = (-1 if edge else 1)
            cands = [(2.5 * side, 2.5, "right" if edge else "left", "bottom"), (0, 4, "center", "bottom"),
                     (0, -4, "center", "top"), (2.5 * side, -2.5, "right" if edge else "left", "top"),
                     (-2.5 * side, 2.5, "left" if edge else "right", "bottom"),
                     (-2.5 * side, -2.5, "left" if edge else "right", "top")]
            _a, bb, _c = _place(ax, renderer, lambda c, x=x, y=y, text=text: ax.annotate(
                text, (x, y), xytext=c[:2], textcoords="offset points", ha=c[2], va=c[3], **style), cands, hard,
                0.12 * 4.4 + 0.3)
            hard.append(bb)
            continue
        if spec.get("fit_labels") and big:  # a domain name: on its centroid, else just beside it, clear of the arrows
            cands = [(0, 0, "center", "center")] + [(r * math.cos(math.radians(g)), r * math.sin(math.radians(g)),
                                                     "center", "center") for r in (6, 9, 12) for g in range(0, 360, 45)]
            _a, bb, _c = _place(ax, renderer, lambda c, x=x, y=y, text=text: ax.annotate(
                text, (x, y), xytext=c[:2], textcoords="offset points", ha=c[2], va=c[3], **style), cands, hard,
                0.12 * 6.5 + 0.3)
            hard.append(bb)
            continue
        ax.annotate(text, (x, y), xytext=(0, 0) if big else ((-2.5 if edge else 2.5), 2.5), textcoords="offset points",
                    ha="center" if big else ("right" if edge else "left"), va="center" if big else "bottom", **style)
    # caption above the image, the basin number in a circle as on the surface
    pop = spec["pop"] if "pop" in spec else (
        "" if spec.get("nobadge") or not isinstance(k, int) else pop_text(B, k, spec.get("pop_method")))
    if spec.get("caption") is None and spec["stem"].startswith("cn_"):
        spec = {**spec, "caption": _cn_caption(spec["stem"][3:spec["stem"].rindex("_b")], k)}
    pos = ax.get_position()
    FW = fig.get_size_inches()[0]
    tx = pos.x0
    badge = spec.get("badge", k)
    if not spec.get("nobadge") and badge is not None:
        fig.text(pos.x0 + 0.045 / FW, pos.y0 - 0.008, str(badge), fontsize=4.4, fontweight="bold", ha="center",
                 va="top", bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=INK, lw=0.5))
        tx = pos.x0 + 0.12 / FW
    import textwrap

    scales = sorted({a["scale"] for a in d["arrows"] if a.get("scale", 1.0) != 1.0})
    note = f" (arrows ×{scales[0]:g})" if scales and not spec.get("no_scale_note") else ""
    if isinstance(spec["caption"], list):  # explicit lines (ConforNet): the population leads the first
        text = "\n".join([f"{pop} · {spec['caption'][0]}" if pop else spec["caption"][0]] + spec["caption"][1:])
    else:
        body = f"{spec['caption']}{' · ' + pop if pop else ''}{note}"
        text = "\n".join(textwrap.wrap(body, max(18, int(32 * (pos.x1 - pos.x0) * FW / 1.45))))
    fig.text(tx, pos.y0 - 0.006, text, fontsize=4.9, ha="left", va="top", linespacing=1.15)
    return ax


ROW_H = 1.92            # inches per target row
FES_W = 1.30            # surface axes, square
BLOCK_W = 2.05          # the surface, its axis labels and colour bar
PAGE_W = 6.75
CAP_H = 0.27            # caption strip above an inset


def _fig_pt(fig, ax, xy):
    return fig.transFigure.inverted().transform(ax.transData.transform(xy))


#: A ConforNet row keeps a band above its insets for the leader rails: the title band, then up to three nested rails
#: CN_RAIL_DY apart (mdfA has three basins on the right), with a margin above the insets and below the title.
CN_RAIL_DY = 0.035
CN_TOP = 0.13 + 0.07 + 2 * CN_RAIL_DY
MARK_MS, SQ_MS = 6.5, 4.2  # basin marker and reference square sizes (pt)


def _pad(bb, px: float):
    from matplotlib.transforms import Bbox

    return Bbox.from_extents(bb.x0 - px, bb.y0 - px, bb.x1 + px, bb.y1 + px)


def _overlap(bb, obstacles) -> float:
    return sum(max(0.0, min(bb.x1, o.x1) - max(bb.x0, o.x0)) * max(0.0, min(bb.y1, o.y1) - max(bb.y0, o.y0))
               for o in obstacles)


def _place(ax, renderer, make, cands, hard, pad_pt: float, soft=(), density=None, near=None, tier=None):
    """Draw ``make(cand)`` for each candidate and keep the best: inside ``ax`` (and, with ``near`` = (own point, other
    points) in display coordinates, nearer its own point than any other), then the least overlap with the ``hard``
    obstacles (display boxes: markers, leaders, lines, labels), then with the ``soft`` ones (basin outlines), then the
    least ``density(box)`` (surface under it), then the earliest candidate; ``tier(cand)``, if given, ranks before the
    soft overlap (a label close to its point over an outline beats one clear of it but farther). Returns (artist,
    padded box, cost)."""
    px = pad_pt * ax.figure.dpi / 72
    inner = ax.get_window_extent(renderer)
    best = None
    for i, cand in enumerate(cands):
        a = make(cand)
        bb = _pad(a.get_window_extent(renderer), px)
        bad = bb.x0 < inner.x0 or bb.x1 > inner.x1 or bb.y0 < inner.y0 or bb.y1 > inner.y1
        if near is not None:
            own, others = near
            dist = lambda q: math.hypot(max(bb.x0 - q[0], 0, q[0] - bb.x1), max(bb.y0 - q[1], 0, q[1] - bb.y1))  # noqa: E731
            bad = bad or any(dist(q) < 1.5 * dist(own) for q in others)  # clearly this point's label
        cost = (int(bad), _overlap(bb, hard), tier(cand) if tier else 0, _overlap(bb, soft),
                density(bb) if density else 0.0, i)
        if best is None or cost < best[0]:
            if best is not None:
                best[1].remove()
            best = (cost, a, bb)
        else:
            a.remove()
    return best[1], best[2], best[0]


def _ring(pref: float, radii) -> list[tuple]:
    """Label places around a point: offsets (points) on circles of ``radii`` every 30 degrees, nearest circle first and
    on each the angles nearest ``pref`` first, with the alignment that keeps the label off the point."""
    out = []
    for r in radii:
        for ang in sorted(range(0, 360, 30), key=lambda a: abs((a - pref + 180) % 360 - 180)):
            cx, cy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            out.append((r * cx, r * cy, "left" if cx > 0.35 else ("right" if cx < -0.35 else "center"),
                        "bottom" if cy > 0.35 else ("top" if cy < -0.35 else "center")))
    return out


def cn_row(fig, y0: float, t: str, P: dict) -> dict:
    """A ConforNet target: the references inset left of the i.i.d. surface, the shown basins right of it.

    Every leader leaves its point upward, runs along a rail above the insets and drops into the top of its inset (the
    references' from the IF square), so no leader crosses an axis label, the colour bar or another leader: the basins
    are ordered by decreasing RMSD to IF (``cn_panel``) and the nearest inset takes the lowest rail. The reference
    labels, the method label (a corner, on one line or two, the least surface under it) and the ΔF labels (nearer their
    basin than any other) each take the first place clear of every marker, leader, the IF-OF line and the labels
    placed before them, and of the basin outlines where they can."""
    from matplotlib.transforms import Bbox

    FW, FH = fig.get_size_inches()
    order = P["order"]
    i_fes = order.index("FES")
    hs = ROW_H - CAP_H - CN_TOP
    dims = {}
    for key in order:
        if key != "FES":
            w, h = json.loads((INS / f"{P['insets'][key]['stem']}.json").read_text())["size"]
            dims[key] = min(hs * w / h, 2.2)
    shrink = min(1.0, (PAGE_W - 0.1 - BLOCK_W - 0.06 * (len(order) - 1)) / sum(dims.values()))
    widths = [BLOCK_W if k == "FES" else dims[k] * shrink for k in order]
    xs, x = [], (PAGE_W - sum(widths) - 0.06 * (len(order) - 1)) / 2
    for wdt in widths:
        xs.append(x)
        x += wdt + 0.06
    fx, fy = xs[i_fes] + 0.42, 0.27
    fes_ax = place(fig, 0, y0, (fx, fy, FES_W, FES_W))
    B, pts = draw_fes(fes_ax, t, P["method"], CAP, label=False)
    d = json.loads((INS / f"{P['insets']['refs']['stem']}.json").read_text())["notes"]["rmsd_if_of_A"]
    refpts = {"IF": (0.0, d), "OF": (d, 0.0)}  # both references on the plane, d their RMSD
    (_a0, a1), (_b0, b1) = fes_ax.get_xlim(), fes_ax.get_ylim()
    hi = max(a1, b1, d) * 1.06
    fes_ax.set_xlim(-0.04 * hi, hi); fes_ax.set_ylim(-0.04 * hi, hi)
    fes_ax.plot([0, d], [d, 0], ls=(0, (2, 1.5)), lw=0.6, color=SLATE, zorder=4)
    for q in refpts.values():
        fes_ax.plot(*q, marker="s", ms=SQ_MS, mfc=SLATE, mec="white", mew=0.5, zorder=8, clip_on=False)
    for k, q in pts.items():
        fes_ax.plot(*q, marker="o", ms=MARK_MS, mfc="white", mec=INK, mew=0.6, zorder=8)
        fes_ax.text(*q, str(k), fontsize=4.6, ha="center", va="center", zorder=9, fontweight="bold")
    cax = place(fig, 0, y0, (fx + FES_W + 0.05, fy, 0.05, FES_W * 0.55))
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=FES_CMAP, norm=plt.Normalize(0, CAP)), cax=cax)
    cb.ax.tick_params(labelsize=4.0, length=1.1, pad=0.6)
    cb.outline.set_linewidth(0.3)
    cb.set_ticks([0, CAP / 2, CAP])
    cax.set_title(r"$F/k_BT$", fontsize=4.2, pad=3.2)  # clear of the top tick label
    fig.text(0.04 / FW, (y0 + ROW_H - 0.01) / FH, P["title"], fontsize=7.2, fontweight="bold", ha="left", va="top")
    info = {"method": P["method"], "round": B["cells"][P["method"]]["round"], "identity": P["identity"],
            "d_tm": P["d_tm"], "insets": [], "basins": {}}
    axes = {}
    for j, key in enumerate(order):
        if key == "FES":
            continue
        spec = P["insets"][key]
        k = spec["at"][1] if spec["at"][0] == "basin" else None
        axes[key] = draw_inset(fig, 0, y0, spec, B, k, (xs[j], CAP_H, widths[j], hs))
        info["insets"].append({"stem": spec["stem"], "at": str(spec["at"])})
    # leaders: up from the point, along a rail above the insets (and the surface), down into the inset's top
    r_mk, r_sq = (MARK_MS / 2 + 0.3) / 72 / FH, (SQ_MS / 2 + 0.25) / 72 / FH
    top = max(max(a.get_position().y1 for a in axes.values()), fes_ax.get_position().y1 + 0.04 / FH)
    base = top + 0.03 / FH
    verticals = []  # (x, y from, in figure fractions) of each leader inside the plane
    for j, key in enumerate(order):
        if key == "FES":
            continue
        spec, bpos = P["insets"][key], axes[key].get_position()
        qx = (bpos.x0 + bpos.x1) / 2
        if key == "refs":
            p = _fig_pt(fig, fes_ax, refpts["IF"])
            path = [(qx, bpos.y1), (qx, base), (p[0], base), (p[0], p[1] + r_sq)]
            verticals.append((p[0], p[1] + r_sq, "IF"))
        else:
            p = _fig_pt(fig, fes_ax, pts[spec["at"][1]])
            rail = base + (j - i_fes - 1) * CN_RAIL_DY / FH
            path = [(p[0], p[1] + r_mk), (p[0], rail), (qx, rail), (qx, bpos.y1)]
            verticals.append((p[0], p[1] + r_mk, spec["at"][1]))
        fig.add_artist(Line2D([q[0] for q in path], [q[1] for q in path], transform=fig.transFigure, lw=0.45,
                              color=INK, alpha=0.7, zorder=3))
    # what a label must not touch, in display coordinates
    renderer = fig.canvas.get_renderer()
    to_disp = fes_ax.transData.transform
    ftd = fig.transFigure.transform
    ax_top = fes_ax.get_window_extent(renderer).y1
    px = fig.dpi / 72
    obstacles = []
    for q in pts.values():
        c = to_disp(q)
        obstacles.append(Bbox.from_extents(*(c - (MARK_MS / 2 + 0.5) * px), *(c + (MARK_MS / 2 + 0.5) * px)))
    for q in refpts.values():
        c = to_disp(q)
        obstacles.append(Bbox.from_extents(*(c - (SQ_MS / 2 + 0.5) * px), *(c + (SQ_MS / 2 + 0.5) * px)))
    for vx, vy, _o in verticals:
        c = ftd((vx, vy))
        obstacles.append(Bbox.from_extents(c[0] - 0.8 * px, c[1], c[0] + 0.8 * px, ax_top))
    for u in np.linspace(0, 1, 120):  # the IF-OF line
        c = to_disp((u * d, (1 - u) * d))
        obstacles.append(Bbox.from_extents(*(c - 0.8 * px), *(c + 0.8 * px)))
    soft = []
    for v in B.pop("_outlines"):  # the basin outlines (every other vertex of the dashed contours)
        for c in to_disp(v[::2]):
            soft.append(Bbox.from_extents(*(c - 0.6 * px), *(c + 0.6 * px)))
    # a leader must not cross another basin's marker on its way up
    info["leader_hits"] = [(owner, k) for vx, vy, owner in verticals for k, q in pts.items() if k != owner
                           and abs(to_disp(q)[0] - ftd((vx, vy))[0]) < (MARK_MS / 2 + 0.6) * px
                           and to_disp(q)[1] > ftd((vx, vy))[1]]
    cost_of = info.setdefault("label_cost", {})
    lab = dict(fontsize=4.8, color=SLATE, fontweight="bold", zorder=9,
               bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    for name, q in refpts.items():
        _a, bb, cost = _place(fes_ax, renderer, lambda c, n=name, q=q: fes_ax.annotate(
            n, q, xytext=c[:2], textcoords="offset points", ha=c[2], va=c[3], **lab),
            _ring(30 if name == "IF" else 60, (4.5, 7.0, 10.0)), obstacles, 0.1 * 4.8 + 0.3, soft=soft)
        obstacles.append(bb)
        cost_of[name] = cost[:4]
    # the method label: a corner, on one line or two, clear of everything, with the least surface under it
    xc, yc, mask = B.pop("_surface")
    grid = to_disp(np.stack(np.meshgrid(xc, yc), -1).reshape(-1, 2)).reshape(len(yc), len(xc), 2)

    def density(bb) -> float:
        inside = (grid[..., 0] >= bb.x0) & (grid[..., 0] <= bb.x1) & (grid[..., 1] >= bb.y0) & (grid[..., 1] <= bb.y1)
        return float(mask[inside].mean()) if inside.any() else 0.0

    c_ = B["cells"][P["method"]]
    corners = [(0.97, 0.03, "right", "bottom"), (0.03, 0.97, "left", "top"), (0.97, 0.97, "right", "top"),
               (0.03, 0.03, "left", "bottom")]
    corners = [c + (f"{METHOD[P['method']]} · {c_['round']:,} rounds",) for c in corners] + \
              [c + (f"{METHOD[P['method']]}\n{c_['round']:,} rounds",) for c in corners]
    _a, bb, cost = _place(fes_ax, renderer, lambda c: fes_ax.text(
        c[0], c[1], c[4], transform=fes_ax.transAxes, fontsize=4.4, ha=c[2], va=c[3], zorder=10, linespacing=1.1,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)), corners, obstacles, 0.15 * 4.4 + 0.3,
        soft=soft, density=density)
    obstacles.append(bb)
    cost_of["method"] = cost[:5]
    iid = B["cells"].get("iid")
    lims = fes_ax.get_xlim(), fes_ax.get_ylim()
    for k, q in pts.items():
        # ΔF = -ln(p_k/p_1) from the i.i.d. cell where it is a population (CN_MIN_IID samples or more, as pop_text);
        # below that, the number of i.i.d. samples in the basin (none: no label)
        n = iid["n_basin"][k - 1] if iid else 0
        if k == 1 or n == 0:
            continue
        if n >= CN_MIN_IID:
            dF = -math.log(iid["pop"][k - 1] / iid["pop"][0])
            txt = rf"$\Delta F={dF:.1f}$"
            info.setdefault("dF_iid", {})[k] = dF
        else:
            txt = f"$n={n}$"
            info.setdefault("n_iid_rare", {})[k] = n
        right = (q[0] - lims[0][0]) / (lims[0][1] - lims[0][0]) < 0.62
        low = (q[1] - lims[1][0]) / (lims[1][1] - lims[1][0]) < 0.25
        # around the point, nearest first, starting from the side row() would use; clearly nearer this basin
        cands = _ring((0 if right else 180) + (15 if low == right else -15), (7.0, 10.0, 13.0))
        _a, bb, cost = _place(fes_ax, renderer, lambda c, q=q, txt=txt: fes_ax.annotate(
            txt, q, xytext=c[:2], textcoords="offset points", fontsize=4.3, ha=c[2], va=c[3], zorder=9,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8)), cands, obstacles, 0.15 * 4.3 + 0.3,
            soft=soft, near=(to_disp(q), [to_disp(qq) for kk, qq in pts.items() if kk != k]),
            tier=lambda c: round(math.hypot(c[0], c[1])))
        obstacles.append(bb)
        cost_of[f"dF{k}"] = cost[:4]
    for key in order:
        if key.startswith("b"):
            k = int(key[1:])
            info["basins"][k] = {"state": cn_state(t, k), "pop_iid": iid["pop"][k - 1], "n_iid": iid["n_basin"][k - 1]}
    return info


def row(fig, y0: float, t: str) -> dict:
    """One target: a ConforNet transporter (``cn_row``) or a Boltz-2 target (``target_row``)."""
    if t in CN_ROWS:
        return cn_row(fig, y0, t, cn_panel(t))
    return target_row(fig, y0, t)


#: A Boltz-2 row keeps a band above its insets for the title and the leader rails (as CN_TOP), RAIL_DY apart.
TOP_H = CN_TOP
RAIL_DY = CN_RAIL_DY
DIAMOND_MS = 4.4  # the mark of a point read from an inset (chignolin's frayed hairpin)


def _segs(path):
    return list(zip(path[:-1], path[1:]))


def _cross(a, b, c, d) -> bool:
    """Proper crossing of segments ab and cd, or a collinear overlap of more than a point."""
    def orient(p, q, r):
        v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return 0 if abs(v) < 1e-12 else (1 if v > 0 else -1)
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    if o1 == o2 == o3 == o4 == 0:  # collinear: overlapping spans
        k = 0 if abs(a[0] - b[0]) > abs(a[1] - b[1]) else 1
        lo, hi = max(min(a[k], b[k]), min(c[k], d[k])), min(max(a[k], b[k]), max(c[k], d[k]))
        return hi - lo > 1e-9
    return False


def _hits(path, q, rx, ry) -> bool:
    """Does the polyline pass within the box of half-sizes (rx, ry) around q (a mark it does not start from)?"""
    for p0, p1 in _segs(path):
        for u in np.linspace(0, 1, 60):
            x, y = p0[0] + u * (p1[0] - p0[0]), p0[1] + u * (p1[1] - p0[1])
            if abs(x - q[0]) < rx and abs(y - q[1]) < ry:
                return True
    return False


def route_leaders(legs: list[dict], base: float, dy: float, plane: tuple, marks: dict, rx: float, ry: float,
                  obstacles: list) -> dict:
    """Leaders from marks up to rails above the row and down into the top of their insets, without crossings.

    ``legs``: per inset its mark (``p``, figure fractions, the start just above the mark), the mark key, the inset's
    top centre (``q``) and side (-1 left of the surface, +1 right). Each leg takes one rail (``base + r * dy``) and
    either rises straight from its mark or first runs sideways inside the plane (``plane`` = x0, x1) towards its
    inset, by 3 or 6 mark radii or to the plane's edge (a dogleg), when rising straight would cross another leader or
    pass through another mark. Every assignment of rails and doglegs is tried; the best has no crossing (between
    leaders, or with ``obstacles``, segments such as the tour path) and no leader through another mark (``marks``:
    key -> point, half-sizes ``rx``, ``ry``), then the fewest doglegs, then the shortest total length. Legs from the
    same mark may share their rise."""
    import itertools

    n = len(legs)
    best = None
    for rails in itertools.permutations(range(n)):
        for dog in itertools.product((0, 3, 6, None), repeat=n):  # rise straight (0), after 3 or 6 mark radii, or at the edge
            paths = []
            for leg, r, dg in zip(legs, rails, dog):
                (px, py), (qx, qy), s = leg["p"], leg["q"], leg["side"]
                y = base + r * dy
                if dg != 0:
                    ex = (plane[1] - 0.6 * rx if s > 0 else plane[0] + 0.6 * rx) if dg is None else px + s * dg * rx
                    if (ex - px) * s <= 2 * rx or not plane[0] < ex < plane[1]:  # too close to the mark, or off the plane
                        paths = None
                        break
                    sy = leg["mark_xy"][1]
                    paths.append([(px + s * rx, sy), (ex, sy), (ex, y), (qx, y), (qx, qy)])
                else:
                    paths.append([(px, py), (px, y), (qx, y), (qx, qy)])
            if paths is None:
                continue
            bad = 0
            for i, j in itertools.combinations(range(n), 2):
                same = legs[i]["mark"] == legs[j]["mark"] and dog[i] == 0 and dog[j] == 0
                for s1 in _segs(paths[i]):
                    for s2 in _segs(paths[j]):
                        if _cross(*s1, *s2) and not (same and s1[0][0] == s2[0][0] == s1[1][0]):
                            bad += 1
            for i, pth in enumerate(paths):
                for s1 in _segs(pth):
                    for s2 in obstacles:
                        if _cross(*s1, *s2) and not any(np.allclose(s1[0], e) or np.allclose(s1[1], e) for e in s2):
                            bad += 1
                for key, q in marks.items():
                    if key != legs[i]["mark"] and _hits(pth, q, rx, ry):
                        bad += 1
            length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for pth in paths for a, b in _segs(pth))
            cost = (bad, sum(d != 0 for d in dog), length)
            if best is None or cost < best[0]:
                best = (cost, paths)
    return {"paths": best[1], "crossings": best[0][0], "doglegs": best[0][1]}


def target_row(fig, y0: float, t: str) -> dict:
    """One Boltz-2 target: insets left and right of the surface, sized to the row height; every leader rises from its
    mark to a rail above the row and drops into the top of its inset (``route_leaders``); the method label, the
    populations of the marks (Delta F against mark 1 from the i.i.d. cell where it holds MIN_IID samples, else the
    sample count) and the overlays' labels take the first place clear of the marks, the leaders and each other."""
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox

    P = PANELS[t]
    FW, FH = fig.get_size_inches()
    order = P["order"]
    i_fes = order.index("FES")
    hs = ROW_H - CAP_H - TOP_H
    dims = {}
    for key in order:
        if key != "FES":
            w, h = json.loads((INS / f"{P['insets'][key]['stem']}.json").read_text())["size"]
            dims[key] = min(hs * w / h, 2.2)
    shrink = min(1.0, (PAGE_W - 0.1 - BLOCK_W - 0.06 * (len(order) - 1)) / sum(dims.values()))
    widths = [BLOCK_W if k == "FES" else dims[k] * shrink for k in order]
    xs, x = [], (PAGE_W - sum(widths) - 0.06 * (len(order) - 1)) / 2
    for wdt in widths:
        xs.append(x)
        x += wdt + 0.06
    fx, fy = xs[i_fes] + 0.42, 0.27
    fes_ax = place(fig, 0, y0, (fx, fy, FES_W, FES_W))
    cap = P.get("cap", CAP)
    B, _pts = draw_fes(fes_ax, t, P["method"], cap, label=False)
    sx, sy = sc(B["cv_x"]), sc(B["cv_y"])
    # marks: where on the surface each inset comes from
    mpos, msrc = {}, {}
    for m in P["marks"]:
        at = m["at"]
        if at[0] == "basin":
            c = B["basins"][at[1] - 1]["centre"]
            mpos[m["key"]] = (c[0] * sx, c[1] * sy)
        elif at[0] == "region":
            c = B["cells"]["iid"]["regions"][at[1]]["median"]
            mpos[m["key"]] = (c[0] * sx, c[1] * sy)
        elif at[0] == "stop":
            mpos[m["key"]] = tuple(notes(at[1])["stops"][at[2]]["map_point_A"])
        else:  # ("note", stem, x key, y key)
            nn = notes(at[1])
            mpos[m["key"]] = (nn[at[2]], nn[at[3]])
        msrc[m["key"]] = m.get("pop", at if at[0] in ("basin", "region") else None)
    (lx0, lx1), (ly0, ly1) = fes_ax.get_xlim(), fes_ax.get_ylim()
    for k, (qx_, qy_) in mpos.items():  # keep every mark on the plane
        lx0, lx1 = min(lx0, qx_ - 0.04 * (lx1 - lx0)), max(lx1, qx_ + 0.04 * (lx1 - lx0))
        ly0, ly1 = min(ly0, qy_ - 0.04 * (ly1 - ly0)), max(ly1, qy_ + 0.04 * (ly1 - ly0))
    pl, pr, pb, pt = P.get("pad", (0.0, 0.0, 0.0, 0.0))  # extra room (fraction of the range), e.g. for a leader
    fes_ax.set_xlim(lx0 - pl * (lx1 - lx0), lx1 + pr * (lx1 - lx0))
    fes_ax.set_ylim(ly0 - pb * (ly1 - ly0), ly1 + pt * (ly1 - ly0))
    info = {"method": P["method"], "round": B["cells"][P["method"]]["round"], "cap_kT": cap, "marks": {},
            "insets": [], "cv": [B["cv_x"], B["cv_y"]], "units": "A"}
    # overlays: CV windows, the tour path
    box_artists = []
    for name in P.get("boxes", []):
        rg = B["cells"]["iid"]["regions"][name]["range"]
        win = B["regions"][name]
        x0_ = (win.get("x") or [None, None])[0]
        x1_ = (win.get("x") or [None, None])[1]
        y0_ = (win.get("y") or [None, None])[0]
        y1_ = (win.get("y") or [None, None])[1]
        bx0 = (x0_ if x0_ is not None else rg[0][0]) * sx
        bx1 = (x1_ if x1_ is not None else rg[0][1]) * sx
        by0 = (y0_ if y0_ is not None else rg[1][0]) * sy
        by1 = (y1_ if y1_ is not None else rg[1][1]) * sy
        pad = 0.15 * (rg[1][1] - rg[1][0]) * sy if y0_ is None else 0.0
        r = Rectangle((bx0, by0 - pad), bx1 - bx0, by1 - by0 + 2 * pad, fill=False, ec=SLATE, lw=0.55,
                      ls=(0, (1.0, 1.2)), zorder=4)
        fes_ax.add_patch(r)
        box_artists.append(r)
        info.setdefault("boxes", {})[name] = {"x": [bx0, bx1], "y": [by0 - pad, by1 + pad], "window": win}
    path_segs_fig = []
    if P.get("path"):
        seq = [mpos[k] for k in P["path"]]
        fes_ax.plot([q[0] for q in seq], [q[1] for q in seq], ls=(0, (1.2, 1.2)), lw=0.9, color=ARROW, zorder=7)
        pf = [tuple(_fig_pt(fig, fes_ax, q)) for q in seq]
        path_segs_fig = list(zip(pf[:-1], pf[1:]))
    for m in P["marks"]:
        q = mpos[m["key"]]
        style = m.get("style", "basin")
        if style == "diamond":
            fes_ax.plot(*q, marker="D", ms=DIAMOND_MS, mfc=ARROW, mec="white", mew=0.4, zorder=8)
        else:
            fes_ax.plot(*q, marker="o", ms=MARK_MS, mfc="white", mec=ARROW if style == "stop" else INK,
                        mew=0.7 if style == "stop" else 0.6, zorder=8)
            fes_ax.text(*q, m["text"], fontsize=4.6, ha="center", va="center", zorder=9, fontweight="bold",
                        color=ARROW if style == "stop" else INK)
    cax = place(fig, 0, y0, (fx + FES_W + 0.05, fy, 0.05, FES_W * 0.55))
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=FES_CMAP, norm=plt.Normalize(0, cap)), cax=cax)
    cb.ax.tick_params(labelsize=4.0, length=1.1, pad=0.6)
    cb.outline.set_linewidth(0.3)
    cb.set_ticks([0, cap / 2, cap])
    cb.set_ticklabels([f"{v:g}" for v in (0, cap / 2, cap)])
    cax.set_title(r"$F/k_BT$", fontsize=4.2, pad=3.2)
    fig.text(0.04 / FW, (y0 + ROW_H - 0.01) / FH, P["title"], fontsize=7.2, fontweight="bold", ha="left", va="top")
    # insets
    marks_by_key = {m["key"]: m for m in P["marks"]}
    axes = {}
    for j, key in enumerate(order):
        if key == "FES":
            continue
        spec = dict(P["insets"][key])
        m = marks_by_key[spec["mark"]]
        src = msrc[m["key"]]
        spec["badge"] = None if spec.get("nobadge") else m["text"]
        spec["pop"] = "" if spec.get("nobadge") or src is None else iid_text(B, src)
        spec["caption"] = spec["caption"]()
        spec["fit_labels"] = spec["frame_cut"] = True
        axes[key] = draw_inset(fig, 0, y0, spec, B, None, (xs[j], CAP_H, widths[j], hs))
        info["insets"].append({"stem": spec["stem"], "mark": m["key"], "badge": spec["badge"],
                               "caption": spec["caption"], "pop_text": spec["pop"]})
    # leaders: up from the mark, along a rail above the insets, down into the top of the inset
    r_mk = (MARK_MS / 2 + 0.3) / 72
    ftd = fig.transFigure.transform
    fes_pos = fes_ax.get_position()
    top = max(max(a.get_position().y1 for a in axes.values()), fes_pos.y1 + 0.04 / FH)
    base = top + 0.03 / FH
    fes_cx = (fes_pos.x0 + fes_pos.x1) / 2
    legs, mfig = [], {k: tuple(_fig_pt(fig, fes_ax, q)) for k, q in mpos.items()}
    for key in order:
        if key == "FES":
            continue
        spec, bpos = P["insets"][key], axes[key].get_position()
        mk = spec["mark"]
        r = (DIAMOND_MS / 2 + 0.3) / 72 if marks_by_key[mk].get("style") == "diamond" else r_mk
        p = mfig[mk]
        legs.append({"inset": key, "mark": mk, "mark_xy": p, "p": (p[0], p[1] + r / FH),
                     "q": ((bpos.x0 + bpos.x1) / 2, bpos.y1), "side": -1 if (bpos.x0 + bpos.x1) / 2 < fes_cx else 1})
    R = route_leaders(legs, base, RAIL_DY / FH, (fes_pos.x0, fes_pos.x1), mfig, r_mk / FW * 1.15, r_mk / FH * 1.15,
                      path_segs_fig)
    for leg, pth in zip(legs, R["paths"]):
        fig.add_artist(Line2D([q[0] for q in pth], [q[1] for q in pth], transform=fig.transFigure, lw=0.45,
                              color=INK, alpha=0.7, zorder=3))
        leg["path"] = pth
    info["leaders"] = {"crossings": R["crossings"], "doglegs": R["doglegs"]}
    # what a label on the plane must not touch, in display coordinates
    renderer = fig.canvas.get_renderer()
    to_disp = fes_ax.transData.transform
    px = fig.dpi / 72
    obstacles = []
    for m in P["marks"]:
        c = to_disp(mpos[m["key"]])
        h = (DIAMOND_MS if m.get("style") == "diamond" else MARK_MS) / 2 + 0.5
        obstacles.append(Bbox.from_extents(*(c - h * px), *(c + h * px)))
    inner = fes_ax.get_window_extent(renderer)
    for leg in legs:
        for a, b in _segs(leg["path"]):
            a, b = ftd(a), ftd(b)
            for u in np.linspace(0, 1, 40):
                c = a + u * (b - a)
                if inner.x0 <= c[0] <= inner.x1 and inner.y0 <= c[1] <= inner.y1:
                    obstacles.append(Bbox.from_extents(c[0] - 0.8 * px, c[1] - 0.8 * px, c[0] + 0.8 * px, c[1] + 0.8 * px))
    for a, b in path_segs_fig:
        a, b = ftd(a), ftd(b)
        for u in np.linspace(0, 1, 40):
            c = a + u * (b - a)
            obstacles.append(Bbox.from_extents(c[0] - 0.9 * px, c[1] - 0.9 * px, c[0] + 0.9 * px, c[1] + 0.9 * px))
    soft = []
    for v in B.pop("_outlines"):
        for c in to_disp(v[::2]):
            soft.append(Bbox.from_extents(*(c - 0.6 * px), *(c + 0.6 * px)))
    for r in box_artists:
        x0_, y0_ = r.get_xy()
        corners =np.array([(x0_, y0_), (x0_ + r.get_width(), y0_), (x0_ + r.get_width(), y0_ + r.get_height()),
                            (x0_, y0_ + r.get_height()), (x0_, y0_)])
        for a, b in zip(corners[:-1], corners[1:]):
            for u in np.linspace(0, 1, 30):
                c = to_disp(a + u * (b - a))
                obstacles.append(Bbox.from_extents(*(c - 0.7 * px), *(c + 0.7 * px)))
    cost_of = info.setdefault("label_cost", {})
    # the method label: a corner, on one line or two, clear of everything, with the least surface under it
    xc, yc, mask = B.pop("_surface")
    grid = to_disp(np.stack(np.meshgrid(xc, yc), -1).reshape(-1, 2)).reshape(len(yc), len(xc), 2)

    def density(bb) -> float:
        inside = (grid[..., 0] >= bb.x0) & (grid[..., 0] <= bb.x1) & (grid[..., 1] >= bb.y0) & (grid[..., 1] <= bb.y1)
        return float(mask[inside].mean()) if inside.any() else 0.0

    c_ = B["cells"][P["method"]]
    corners = [(0.97, 0.03, "right", "bottom"), (0.03, 0.97, "left", "top"), (0.97, 0.97, "right", "top"),
               (0.03, 0.03, "left", "bottom")]
    corners = [c + (f"{METHOD[P['method']]} · {c_['round']:,} rounds",) for c in corners] + \
              [c + (f"{METHOD[P['method']]}\n{c_['round']:,} rounds",) for c in corners]
    _a, bb, cost = _place(fes_ax, renderer, lambda c: fes_ax.text(
        c[0], c[1], c[4], transform=fes_ax.transAxes, fontsize=4.4, ha=c[2], va=c[3], zorder=10, linespacing=1.1,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)), corners, obstacles, 0.15 * 4.4 + 0.3,
        soft=soft, density=density)
    obstacles.append(bb)
    cost_of["method"] = cost[:5]
    # Delta F of each mark against mark 1 (i.i.d.), or its i.i.d. sample count
    ref = msrc[P["marks"][0]["key"]]
    p1 = iid_of(B, ref)[0] if ref else None
    lims = fes_ax.get_xlim(), fes_ax.get_ylim()
    for i, m in enumerate(P["marks"]):
        src = msrc[m["key"]]
        if src is None:
            continue
        p, n = iid_of(B, src)
        info["marks"][m["key"]] = {"text": m["text"], "at": list(m["at"]), "pop_from": list(src),
                                   "point": list(map(float, mpos[m["key"]])), "pop_iid": p, "n_iid": n}
        if i == 0 or n == 0:
            continue
        if n >= MIN_IID:
            dF = -math.log(p / p1)
            txt = rf"$\Delta F={dF:.1f}$"
            info["marks"][m["key"]]["dF_iid"] = dF
        else:
            txt = f"$n={n}$"
        q = mpos[m["key"]]
        right = (q[0] - lims[0][0]) / (lims[0][1] - lims[0][0]) < 0.62
        low = (q[1] - lims[1][0]) / (lims[1][1] - lims[1][0]) < 0.25
        cands = _ring((0 if right else 180) + (15 if low == right else -15), (7.0, 10.0, 13.0))
        _a, bb, cost = _place(fes_ax, renderer, lambda c, q=q, txt=txt: fes_ax.annotate(
            txt, q, xytext=c[:2], textcoords="offset points", fontsize=4.3, ha=c[2], va=c[3], zorder=9,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8)), cands, obstacles, 0.15 * 4.3 + 0.3,
            soft=soft, near=(to_disp(q), [to_disp(qq) for kk, qq in mpos.items() if kk != m["key"]]),
            tier=lambda c: round(math.hypot(c[0], c[1])))
        obstacles.append(bb)
        cost_of[m["key"]] = cost[:4]
    for m in P["marks"]:  # marks without an i.i.d. population (tour stops, a point read from an inset)
        if m["key"] not in info["marks"]:
            info["marks"][m["key"]] = {"text": m["text"] if "text" in m else None, "at": list(m["at"]),
                                       "point": list(map(float, mpos[m["key"]]))}
    return info


def page(targets: list[str], out: Path, name: str) -> dict:
    FH = len(targets) * ROW_H + 0.04
    fig = plt.figure(figsize=(PAGE_W, FH))
    info = {}
    for i, t in enumerate(targets):
        info[t] = row(fig, FH - (i + 1) * ROW_H, t)
    fig.savefig(out / name, dpi=300)
    plt.close(fig)
    return info


def main() -> None:
    global NUMBERS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="pages to build: boltz, p38, confornet")
    ap.add_argument("--numbers", type=Path, default=None, help=f"where figure_numbers writes (default {NUMBERS})")
    a = ap.parse_args()
    NUMBERS = a.numbers or NUMBERS
    if a.preview:
        from matplotlib.figure import Figure

        _save = Figure.savefig

        def _with_png(self, fname, *args, **kw):
            _save(self, fname, *args, **kw)
            if str(fname).endswith(".pdf"):
                _save(self, str(fname)[:-4] + ".png", dpi=200)

        Figure.savefig = _with_png
    a.out.mkdir(parents=True, exist_ok=True)
    ap_only = getattr(a, "only", None)
    info = {}
    if not ap_only or "boltz" in ap_only:
        info["boltz"] = page(["chignolin", "mek1", "kinase", "cryptic"], a.out, "fig_targets_boltz.pdf")
    if not ap_only or "p38" in ap_only:
        info["p38"] = page(["1a9u", "p38_gg5", "p38_sb2_gg5", "p38_apo"], a.out, "fig_targets_p38.pdf")
    if not ap_only or "confornet" in ap_only:
        info["confornet"] = {**page(["PF0708", "OCC_13226", "TSIB_1728"], a.out, "fig_targets_confornet.pdf"),
                             **page(["TM_1701", "mdfA", "ptsG"], a.out, "fig_targets_confornet2.pdf")}
    nums = a.out / "targets_numbers.json"
    old = json.loads(nums.read_text()) if nums.is_file() else {}
    nums.write_text(json.dumps({**old, **info}, indent=1, default=_jsonable))
    if "boltz" in info or "p38" in info:
        figure_numbers({k: v for k, v in info.items() if k in ("boltz", "p38")})


def _jsonable(o):
    return o.item() if hasattr(o, "item") else str(o)


#: Every number behind the Boltz-2 target pages (figure_numbers).
NUMBERS = _REPO / "outputs/analysis/basin_structures/boltz_p38_figure_numbers.json"
#: Per inset, the notes kept in NUMBERS: what its caption and labels say, and the structure shown.
NOTE_KEYS = {
    "chignolin_folded": ("rep", "d_N3_O8_A", "d_O3_N7_A", "d_N3_O7_A"),
    "chignolin_frayed": ("ident", "rep", "excursion", "moved_ca_gt2A", "fit"),
    "mek1_whole": ("rep",), "mek1_lig_b1": None, "mek1_lig_b2": None,
    "src_tour_A": ("stops", "shift_A", "near", "n_near", "method", "fmax", "numbering"),
    "src_tour_B": (), "src_tour_C": (),
    "eftu_b1": ("n_iid", "n_draws", "median_cv", "ident", "rep", "thermus_offset"),
    "eftu_half": ("n_iid", "n_draws", "median_cv", "ident", "rep", "frac_hairpin_ge4", "median_measures"),
    "eftu_open": ("n_iid", "n_draws", "median_cv", "ident", "rep", "frac_hairpin_ge4", "median_measures"),
    "1a9u_whole": ("rep",), "1a9u_spread": ("n_poses", "rep", "members", "spread_atom", "spread_atom_range_A",
                                           "rms_spread_A"),
    "p38_gg5_b1": ("rep", "where"), "p38_gg5_b2": ("ident", "n_iid", "n_draws", "median_cv", "trp197_chi1_rep",
                                                   "trp197_closed", "where"),
    "p38_gg5_lipid": ("ident", "trp197_chi1"),
    "p38_sb2_gg5_b1": ("rep", "where", "trp197_flip_iid"),
    "p38_sb2_gg5_b2": ("ident", "n_iid", "n_draws", "median_cv", "trp197_chi1_rep", "trp197_closed", "where"),
    "p38_apo_b1": ("reps", "tyr35_chi1", "tyr35_OH_from_1a9u_A", "tyr35_OH_shift_A", "glyloop_ca_rmsd_b2_vs_b1_A",
                   "glyloop_to_hinge_A"), "p38_apo_b2": (),
}


def figure_numbers(pages: dict) -> None:
    """Write NUMBERS: per page and target, the surface drawn (method, rounds, i.i.d. draws and their burn-in, colour
    cap), each mark (basin or region, its point, i.i.d. population and samples, Delta F against mark 1 where the
    i.i.d. cell holds MIN_IID samples), each inset (caption as printed, the population printed, the values behind
    the caption from its notes), the Src tour stops, and the conventions. A page not rebuilt keeps its entry."""
    import datetime

    kept = json.loads(NUMBERS.read_text()).get("pages", {}) if NUMBERS.is_file() else {}
    out = {"written": datetime.datetime.now().isoformat(timespec="seconds"),
           "conventions": {
               "populations": f"i.i.d. cell; quoted where it holds at least {MIN_IID} samples of the basin or region, "
                              "else the sample count",
               "iid_draws": "every i.i.d. draw (basin_fes_by_method --iid-burnin 0; draws are independent)",
               "biased_cells": "campaign burn-in (40%), SNIS weights, bias timing as in each basin_fes options",
               "dF": "-ln(p_k / p_1), p from the i.i.d. cell, mark 1 the reference",
               "numbering": "UniProt (MAP2K1 model + 35, p38alpha model + 3); Src chicken c-Src (model + 81); EF-Tu "
                            "Thermus crystals (model + 2)"},
           "pages": dict(kept)}
    for page_key, rows in pages.items():
        name = {"boltz": "fig_targets_boltz", "p38": "fig_targets_p38"}[page_key]
        out["pages"][name] = {}
        pg = out["pages"][name]
        for t, inf in rows.items():
            B = json.loads((BFES / f"{t}.json").read_text())
            iid = B["cells"]["iid"]
            entry = {"title": PANELS[t]["title"], "method_drawn": inf["method"], "rounds_drawn": inf["round"],
                     "cap_kT": inf.get("cap_kT"), "cv": inf.get("cv"),
                     "iid": {"round": iid["round"], "n_draws": iid["n"], "burnin": iid.get("burnin")},
                     "basin_fes_options": B.get("options"), "marks": inf["marks"], "leaders": inf.get("leaders"),
                     "boxes": inf.get("boxes"), "insets": {}}
            for ins in inf["insets"]:
                nn = notes(ins["stem"])
                keep = NOTE_KEYS.get(ins["stem"], ())
                entry["insets"][ins["stem"]] = {**ins, "values": nn if keep is None else {k: nn[k] for k in keep if k in nn}}
            if t == "kinase":
                st_ = notes("src_tour_A")["stops"]
                entry["stops"] = {s: {"map_point_A": v["map_point_A"], "structure_cv_A": v["cv_A"],
                                      "method": v["method"], "step": v.get("step"), "cif": v["cif"]}
                                  for s, v in st_.items()}
            pg[t] = entry
    NUMBERS.write_text(json.dumps(out, indent=1, default=_jsonable))
    print(f"wrote {NUMBERS}")


if __name__ == "__main__":
    main()
