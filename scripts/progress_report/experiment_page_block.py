"""The "Against experiment and the training set" subsection of the Boltz-2 progress page (paper Sec. 4.3, App. F).

Renders an HTML fragment from ``outputs/analysis/experiment_check`` (flexibility, training-set, basin-table,
Src-clamp and crystal-altloc readouts), in the page's own classes and tokens, and splices it into a built or
downloaded copy of the page: as a subsection of Part 2 after the two-pocket case, with one sentence added to the
Part 2 card. The page's template lives in the main checkout; until the block is moved there, every rebuild of the
page must be followed by this splice.

    python -m scripts.progress_report.experiment_page_block --page live.html --out page.html [--jobs 20441710 20441713]
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import subprocess
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
EC = _REPO / "outputs/analysis/experiment_check"
FIG = EC / "fig_experiment.png"
METHODS = ["iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore"]
MLABEL = {"iid": "i.i.d.", "opes_metad": "OPES MetaD", "opes_explore": "OPES Explore",
          "composite_metad": "Composite MetaD", "composite_explore": "Composite Explore"}
START = "<!-- experiment-block:start -->"
END = "<!-- experiment-block:end -->"


def jload(p: Path) -> dict:
    return json.loads(p.read_text()) if p.is_file() else {}


def rng(vals: list[float], nd: int = 2) -> str:
    vals = [v for v in vals if v is not None and math.isfinite(v)]
    if not vals:
        return "–"
    lo, hi = min(vals), max(vals)
    return f"{lo:.{nd}f}" if round(lo, nd) == round(hi, nd) else f"{lo:.{nd}f}–{hi:.{nd}f}"


def flex(target: str) -> dict:
    d = jload(EC / f"flexibility/{target}.json").get("methods", {})
    out = {"n": len(d), "rmsf": [], "lever": [], "state": [], "max": [], "xmax": []}
    for v in d.values():
        r = v["rmsf_vs_crystal_displacement"]
        out["rmsf"].append(r["measured_region"]["spearman"])
        out["lever"].append(r["measured_region"]["lever_arm"]["spearman"])
        s = v.get("state_displacement_vs_crystal")
        if s:
            out["state"].append(s["measured_region"]["spearman"])
            out["max"].append(s["model_max_A"])
            out["xmax"].append(s["crystal_max_A"])
    return out


def table(head: list[str], rows: list[list[str]], num: set[int] = frozenset()) -> str:
    cls = ' class="n"'

    def attr(i: int) -> str:
        return cls if i in num else ""

    th = "".join(f"<th{attr(i)}>{h}</th>" for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(f"<td{attr(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def job_states(ids: list[str]) -> dict[str, str]:
    if not ids:
        return {}
    try:
        out = subprocess.run(["squeue", "-h", "-j", ",".join(ids), "-o", "%i %T"], capture_output=True, text=True,
                             timeout=30).stdout
    except Exception:  # noqa: BLE001 - the page says "unknown" rather than failing
        return {}
    return dict(line.split()[:2] for line in out.splitlines() if line.strip())


def fragment(jobs: list[str]) -> str:
    ef, sr, gg, sb = flex("cryptic"), flex("kinase"), flex("p38_gg5"), flex("p38_sb2_gg5")
    empty = flex("p38_gg5")["rmsf"] + flex("p38_apo")["rmsf"] + flex("1a9u")["rmsf"]
    motions = table(
        ["Target", "Crystals compared", "What the model moves", "Rank correlation", "Baseline", "Methods"],
        [["EF-Tu", "1EXM → 1TUI, domain I", "its compact → open mean structures"
          f" (up to {rng(ef['max'], 0)} Å; crystals {rng(ef['xmax'], 1)} Å)", rng(ef["state"], 3), rng(ef["lever"]),
          str(ef["n"])],
         ["Src kinase", "2SRC → 1Y57, αC and activation segment", "fluctuations of its single basin",
          rng(sr["rmsf"]), rng(sr["lever"]), str(sr["n"])],
         ["p38α + 4-FPP", "1A9U → 3HVC, lipid-pocket elements", "ATP-site basin → lipid-pocket basin"
          f" (up to {rng(gg['max'], 1)} Å; crystals {rng(gg['xmax'], 1)} Å)", rng(gg["state"]), rng(gg["lever"]),
          str(gg["n"])],
         ["p38α + SB203580 + 4-FPP", "same", "fluctuations, 4-FPP held in the lipid pocket", rng(sb["rmsf"]),
          rng(sb["lever"]), str(sb["n"])],
         ["p38α, pocket empty", "same", "fluctuations (4-FPP alone, no ligand, SB203580)", rng(empty),
          rng(sb["lever"]), "3 systems"]],
        num={3, 4})
    tr_ef = jload(EC / "training/cryptic.json").get("per_sample", {})
    tr_src = jload(EC / "training/kinase.json").get("per_sample", {})
    mek = jload(EC / "training/mek1.json").get("summary", {})
    b2n = mek.get("basin2_nucleotide", {})

    def med(d, k):
        v = d.get(k, {}).get("nearest_rmsd_A_q10_50_90")
        return f"{v[1]:.1f} Å" if v else "–"

    memo = table(
        ["System", "State", "Experimental counterpart", "Nearest training structure (before 1 Jun 2023)", "Reading"],
        [["EF-Tu", "compact (99.98%)", "1EXM, 3.5 Å", f"1TTT, 6WD4, {med(tr_ef, 'domain_I:compact')}",
          "seen; effector region differs"],
         ["EF-Tu", "half-open (1.8×10⁻⁴)", "none", f"pulvomycin-bound 4PC7, 2C78, {med(tr_ef, 'domain_I:half_open')}",
          '<span class="pill early">new</span>'],
         ["EF-Tu", "open, GDP form (3.0×10⁻⁵)", "1TUI, 2.5 Å", f"1TUI, 7VOK, {med(tr_ef, 'domain_I:open')}",
          '<span class="pill done">memorised</span>'],
         ["Src kinase", "single basin", "2SRC, 0.6 Å; tail as in 1Y57",
          f"4K11, 6F3F, {med(tr_src, 'alphaC_Aloop:basin1')}; tail 6L8L, {med(tr_src, 'C_tail:basin1')}; no chain has both",
          '<span class="pill run">recombined</span>'],
         ["MAP2K1–FZC", "basin 1 (92%)", "7XLP, 0.5 Å", "7XLP itself; without it 3ZM4, 3EQF, 5HZE hold the amine site",
          '<span class="pill done">memorised</span>'],
         ["MAP2K1–FZC", "basin 2 (7.6%)", "none",
          f"no inhibitor; ATP ribose O3′ within 1 Å in {b2n.get('n_within_1A_polar', '–')} of {b2n.get('n_ligands', '–')} nucleotide entries",
          '<span class="pill early">new pose, borrowed site</span>'],
         ["p38α–SB203580", "single basin", "1A9U", "1A9U, 3GCP, 3ZS5", '<span class="pill done">memorised</span>'],
         ["p38α + 4-FPP", "lipid pocket (1.8×10⁻⁴)", "3HVC site 2, 1.2 Å; Trp197 not turned",
          "3HVC and 6 others, all with the ATP site filled", '<span class="pill run">pose seen, context not</span>'],
         ["p38α + SB203580 + 4-FPP", "basin 1 (99.99%)", "lipid ligand 0.5 Å from 3HVC", "4FA2 (SB239063 + 4-FPP)",
          '<span class="pill done">memorised analogue</span>'],
         ["p38α + SB203580 + 4-FPP", "swap (2.8×10⁻⁵)", "none", "no pyridinylimidazole in the lipid pocket",
          '<span class="pill early">new (rare)</span>']])
    clamp = jload(EC / "src_clamp.json")
    c5 = clamp.get("displaced", {}).get(">5A", {})
    c10 = clamp.get("displaced", {}).get(">10A", {})
    n_src = clamp.get("n_structures", 0)
    dg_chig = (20.6 - 300 * 0.0669) / 2.494
    sh3_n = clamp.get("elements", {}).get("SH3", {}).get("displaced", {}).get(">5A")
    sh3_df = f"{math.log((n_src - sh3_n) / sh3_n):.1f}" if sh3_n else "–"
    dfg = jload(EC / "p38_dfg.json").get("targets", {}).get("p38_apo", {})
    dfg_n, dfg_tot = dfg.get("n_dfg_out", "–"), f"{dfg.get('n', 0):,}"
    dfg_df = f"{dfg['dF_kT']:.1f}" if dfg.get("dF_kT") else "–"
    thermo = table(
        ["Equilibrium", "Experiment", "Model", "Source"],
        [["Chignolin unfolding", f"+{dg_chig:.1f} k<sub>B</sub>T at 300 K (melts near 308 K)",
          "≥ 10.3 k<sub>B</sub>T (50 of 1,480,000 i.i.d. samples leave the hairpin)",
          'CD, two-state: ΔH 20.6 kJ/mol, ΔS 66.9 J/mol/K (<a href="https://doi.org/10.1016/j.bpj.2012.03.024">Kührová et al. 2012</a>)'],
         ["SH3–SH2 clamp release, Src family", "≈ 1.5 k<sub>B</sub>T (Hck assembled ≈ 82%, Tyr527 unphosphorylated, 10 °C)",
          f"{c5.get('dF_kT', float('nan')):.1f} k<sub>B</sub>T: SH3 or SH2 > 5 Å from 2SRC in {c5.get('n', '–')} of "
          f"{n_src:,} i.i.d. Src structures; > 10 Å in {c10.get('n', '–')}",
          'SAXS fitted with simulated states (<a href="https://doi.org/10.1073/pnas.1004569107">Yang et al. 2010</a>)'],
         ["SH3 release, Src", "≤ 1.7 k<sub>B</sub>T (engaged 85% with the high-affinity pYEEI tail; weaker without it)",
          f"{sh3_df} k<sub>B</sub>T: SH3 > 5 Å from 2SRC in {sh3_n} of {n_src:,} i.i.d. structures",
          'peptide activation: K<sub>act</sub> 22.4 µM, isolated SH3 K<sub>D</sub> 3.42 µM, cycle K = 5.6 '
          '(<a href="https://doi.org/10.1371/journal.pone.0105629">Moroco et al. 2014</a>)'],
         ["DFG-out, ligand-free p38α", "≳ 3.4 k<sub>B</sub>T (DFG-out below 3%)",
          f"{dfg_df} k<sub>B</sub>T: DFG-out-like in {dfg_n} of {dfg_tot} i.i.d. structures (consistent)",
          'type II binders associate > 30-fold more slowly (<a href="https://doi.org/10.1021/bi051714v">Sullivan et al. 2005</a>, '
          'abstract); a bound under conformational selection']])
    bt = jload(EC / "basin_table.json")

    def rare(target, lab):
        cells = bt.get(target, {})
        iid = cells.get("iid", {}).get("labels", {}).get(lab, {}).get("dF_kT")
        biased = [c["labels"][lab]["dF_kT"] for m, c in cells.items() if m != "iid" and lab in c.get("labels", {})
                  and c["labels"][lab]["dF_kT"] is not None]
        return iid, biased, len(biased)

    rows = []
    for name, t, lab in (("EF-Tu half-open", "cryptic", "region_half_open"), ("EF-Tu open (GDP form)", "cryptic", "region_open"),
                         ("p38α lipid pocket (4-FPP alone)", "p38_gg5", "basin2")):
        iid, b, n = rare(t, lab)
        rows.append([name, "–" if iid is None else f"{iid:.1f}", rng(b, 1), str(n)])
    st = job_states(jobs)
    jobtxt = ", ".join(f"{j} ({st.get(j, 'not in queue').lower()})" for j in jobs) if jobs else ""
    secure = table(["State", "i.i.d. ΔF (k<sub>B</sub>T)", "Biased cells (k<sub>B</sub>T)", "Biased cells read"], rows,
                   num={1, 2, 3})
    fig = ""
    if FIG.is_file():
        b64 = base64.b64encode(FIG.read_bytes()).decode()
        fig = (f'<div class="figure"><img src="data:image/png;base64,{b64}" alt="Per-residue displacement between the '
               'crystal states against the model, for EF-Tu, Src and p38α, and each protein state against its nearest '
               'training structure" style="width:100%;height:auto;display:block;border:1px solid var(--line);'
               'background:#fff"><p class="small muted">(a)–(c) Per residue after superposing the rigid core: the '
               'Cα displacement between two crystal states (black), between two of the model\'s states (orange) and the '
               'model\'s RMSF (blue, right axis), from i.i.d. samples. (d) Each protein state against its nearest training '
               'structure and its own crystal (median, 10–90%). Paper Fig. 12.</p></div>')
    return f"""{START}
<details class="sec sub" id="experiment" open data-start="open">
<summary><h3>Against experiment and the training set</h3><span class="hint">paper section 4.3</span></summary>
<div class="secbody">
  <p class="prose">Two questions about the basins above: how far the model's motions and weights agree with experiment,
  and whether the structures it gets right are ones it has already seen. Both are answered from the sampled ensembles
  themselves: every kept sample of every cell, weighted with the paper's estimator, joined to its coordinates and
  superposed on the rigid core of its target, so that rare states enter with the samples the biased cells hold of
  them.</p>
  {fig}
  <h3>The model's motions against the crystals</h3>
  <p class="prose small">Rank correlation, residue by residue, between the model's motion and the Cα displacement between
  two crystals, over the part that moves. The baseline is each residue's distance from the superposed core, which
  alone predicts much of any displacement in this frame; a residue-shuffled control gives |ρ| &lt; 0.07.</p>
  {motions}
  <h3>Memorised or new</h3>
  <p class="prose small">Each state against the structures released before Boltz-2's training cutoff (1 June 2023):
  protein states by Cα RMSD after the same core superposition, structure by structure (161 EF-Tu and 229 Src-family
  chains), ligand poses by the contacts that define them (76 MEK1 and 210 p38α entries). The conclusions hold with the
  target's own entry left out.</p>
  {memo}
  <h3>Measured free energies</h3>
  <p class="prose small">The measured equilibria that map onto the model's states show the model holding the
  crystal-like state 6–11 k<sub>B</sub>T more firmly than experiment; for the DFG flip of p38α only a kinetic bound exists, and the model is consistent with it. No measured population was found for the
  p38α DFG flip, the Tyr35 gate, Src's open and closed forms, or EF-Tu's open and closed forms, nor an affinity of 4-FPP
  for the lipid pocket; in 182 p38α crystal structures Tyr35 is never modelled in two conformations, and Phe169 only
  once in both DFG states (6ANL, inhibitor-bound, 50/50).</p>
  {thermo}
  <h3>Where the estimates are least secure</h3>
  <p class="prose small">Rare states, with the paper's estimator for every cell (epoch MBAR for OPES cells whose bias
  still moved after burn-in; the untempered rung of each ladder). Where the biased cells disagree with plain sampling by
  many k<sub>B</sub>T, plain sampling has the right weight and the biased cells have not converged on it.</p>
  {secure}
  <p class="prose small">Two states no CV of the matrix biased now have OPES MetaD cells of their own (5,000 rounds,
  behind the EF-Tu switch study): the active-like Src kinase, biased on the activation segment and αC separately, and
  DFG-out p38α without ligand, biased on Leu167–Phe169 against 1KV2 and 1A9U. Slurm jobs {jobtxt}.</p>
  <p class="small muted">Sources: outputs/analysis/experiment_check (scripts/progress_report/experiment_*.py), paper
  sections 4.3 and appendix F.</p>
</div>
</details>
{END}"""


def splice(page: str, block: str) -> str:
    if START in page:  # replace an earlier copy of the block
        a, b = page.index(START), page.index(END) + len(END)
        return page[:a] + block + page[b:]
    anchor = page.index('<details class="sec sub" id="twosite"')
    close = page.index("</details>", anchor)  # the two-pocket subsection holds no nested <details>
    at = close + len("</details>")
    page = page[:at] + "\n" + block + page[at:]
    card = "Chignolin, MAP2K1, p38α, Src, EF-Tu, and a ligand in two pockets.</p>"
    if card in page:
        page = page.replace(card, card[:-4] + " Each state is also set against crystal structures, measured free "
                            "energies and the training set.</p>", 1)
    return page


MATRIX_MARK = "/* matrix-own-targets */"
MATRIX_ANCHOR = """    group('Study 2 · ' + (S.of3p_label || 'OpenFold3 ConforNet') + ' · 119 walkers', OF3P);
    t.appendChild(tb);"""
MATRIX_PATCH = """    group('Study 2 · ' + (S.of3p_label || 'OpenFold3 ConforNet') + ' · 119 walkers', OF3P);
    """ + MATRIX_MARK + """
    // A run set whose targets are in neither list (EF-Tu switch, antibody studies) lists its own targets, so its
    // cells show as running, stopped or not started instead of an empty table.
    var known = BOLTZ.concat(OF3P, RNP);
    var own = (S.targets || []).filter(function (tg) { return known.indexOf(tg) < 0; });
    if (own.length) group(S.label, own);
    // Runs N' Poses: one Composite MetaD cell per complex, read from the run set's rnp_state.
    var rs = (D.rnp_state || {})[msel] || {};
    var rnpRows = RNP.filter(function (tg) { return rs[tg]; });
    if (rnpRows.length) {
      var rg = el('tr', { 'class': 'group' }); rg.appendChild(el('td', { colspan: '6' }, "Runs N' Poses · exact SuCOS score · Composite MetaD only")); tb.appendChild(rg);
      rnpRows.forEach(function (tg) {
        var tr = el('tr'); tr.appendChild(el('td', null, RNPNAME[tg] || tg));
        var c = rs[tg], u = (c.exists || c.state === 'queue') ? (STATE_UI[c.state] || STATE_UI.stopped) : ['none', 'not started'];
        METHODS.forEach(function (m) {
          var td = el('td'), box = el('div', { 'class': 'cellstate' });
          if (m === 'composite_metad') {
            box.appendChild(el('span', { 'class': 'pill ' + u[0] }, u[1]));
            if (c.round !== null && c.round !== undefined) box.appendChild(el('span', { 'class': 'num small' }, 'round ' + c.round));
            var bd = samplerBadge(c); if (bd) box.appendChild(bd);
          } else box.appendChild(el('span', { 'class': 'pill none' }, 'not in this study'));
          td.appendChild(box); tr.appendChild(td);
        });
        tb.appendChild(tr);
      });
    }
    t.appendChild(tb);"""


def patch_matrix(page: str) -> str:
    """The run-status table of the template draws only the Boltz-2 and ConforNet target lists, so run sets with other
    targets (EF-Tu switch, antibody) come out empty and the Runs N' Poses cells are never drawn. Until the template in
    the main checkout carries the same change, patch the built page."""
    if MATRIX_MARK in page or MATRIX_ANCHOR not in page:
        return page
    return page.replace(MATRIX_ANCHOR, MATRIX_PATCH, 1)


def strip_skeleton(page: str) -> str:
    """A page read back from the artifact service carries the publish skeleton (doctype, head, body); the publish
    adds it again, so keep only what lies inside <body>."""
    if page.lstrip().lower().startswith("<!doctype"):
        page = page[page.index("<body>") + len("<body>"):]
        tail = page.rfind("</body>")
        if tail >= 0:
            page = page[:tail]
    return page.lstrip("\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--page", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", nargs="*", default=["20441710", "20441713"])
    a = ap.parse_args()
    page = strip_skeleton(a.page.read_text())
    out = patch_matrix(splice(page, fragment(a.jobs)))
    print("run-status table patched" if MATRIX_MARK in out else "run-status table: anchor not found, left as built")
    a.out.write_text(out)
    print(f"wrote {a.out} ({len(out):,} bytes; page was {len(page):,})")


if __name__ == "__main__":
    main()
