#!/usr/bin/env python
"""Add the two-site section to the page template (idempotent) or to an already built page.

    python scripts/progress_report/twosite_patch.py                       # the template
    python scripts/progress_report/twosite_patch.py built.html out.html   # a built page, with outputs/analysis/twosite/page.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_name("template.html")

CSS = """.tsimgs { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; }
.tsimgs figure { margin: 0; display: flex; flex-direction: column; gap: 6px; }
.tsimgs img { width: 100%; height: auto; display: block; border: 1px solid var(--line); background: #fff; }
.tsbar { display: flex; height: 10px; min-width: 120px; border: 1px solid var(--line); background: var(--sunken); }
.tsbar i { display: block; height: 100%; }
"""

SECTION = """
<section id="twosite">
  <h2>Two pockets for one ligand: p38α with 4-FPP</h2>
  <p class="prose">A test of whether the model can place one ligand in two well-separated pockets. The crystal structure 2P5A shows 4-FPP at the ATP site of p38α and at the lipid pocket of its C-lobe, 33 Å apart. Each run below counts where the model puts the ligand: within 3 Å RMSD of the ATP-site crystal pose, within 3 Å of the lipid-pocket crystal pose, or anywhere else.</p>
  <div class="figure">
    <div class="scroll"><table id="tstable"></table></div>
    <div class="key" id="tskey"></div>
    <div class="tsimgs" id="tsimgs"></div>
    <div class="stack">
      <h3>The two placements under AMBER</h3>
      <div class="scroll"><table id="tsenergy"></table></div>
      <p class="small muted">Median and 10–90% range over saved structures of the unbiased runs. Protein ff14SB, ligands GAFF 2.11 with AM1-BCC charges, vacuum, hydrogens relaxed with every heavy atom fixed. The ligand's surroundings are the protein and, in the blocked run, SB203580 (33 Å away). A positive Lennard-Jones energy is a net clash.</p>
    </div>
  </div>
  <div class="prose stack" id="tsnotes"></div>
</section>
"""

JS = r"""
  // ---------------------------------------------------------------- two-site test
  (function () {
    var T = D.twosite;
    if (!T || !T.rows || !T.rows.length) { $('twosite').hidden = true; return; }
    var COL = ['var(--b1)', 'var(--b2)', 'var(--muted)'], NAME = ['ATP site', 'lipid pocket', 'elsewhere'];
    function pct(v) { return v === 0 ? '0%' : v === 1 ? '100%' : (100 * v).toFixed(v < 0.01 ? 2 : 1) + '%'; }
    var tb = $('tstable'), hr = el('tr');
    ['System', 'Sampling', 'Round', 'Samples', 'ATP site', 'Lipid pocket', 'Elsewhere', 'Split', 'Closest approach to the lipid-pocket pose'].forEach(function (x, k) { hr.appendChild(el('th', k > 1 && k !== 7 ? { 'class': 'n' } : null, x)); });
    var th = el('thead'); th.appendChild(hr); tb.appendChild(th);
    var body = el('tbody');
    T.rows.forEach(function (r) {
      var tr = el('tr'); tr.appendChild(el('td', null, r.system)); tr.appendChild(el('td', null, r.sampling));
      if (r.state) { var td = el('td', { colspan: '7', 'class': 'muted' }, r.state); tr.appendChild(td); body.appendChild(tr); return; }
      [String(r.round), String(r.n), pct(r.site1), pct(r.site2), pct(r.other)].forEach(function (x) { tr.appendChild(el('td', { 'class': 'n' }, x)); });
      var bar = el('div', { 'class': 'tsbar', role: 'img', 'aria-label': 'ATP site ' + pct(r.site1) + ', lipid pocket ' + pct(r.site2) + ', elsewhere ' + pct(r.other) });
      [r.site1, r.site2, r.other].forEach(function (v, k) { var i = el('i'); i.style.width = (100 * v) + '%'; i.style.background = COL[k]; i.title = NAME[k] + ': ' + pct(v); bar.appendChild(i); });
      var tdb = el('td'); tdb.appendChild(bar); tr.appendChild(tdb);
      tr.appendChild(el('td', { 'class': 'n' }, r.rmsd2_min + ' Å'));
      body.appendChild(tr);
    });
    tb.appendChild(body);
    NAME.forEach(function (n, k) { var sp = el('span'), sw = el('span', { 'class': 'swatch' }); sw.style.background = COL[k]; sp.appendChild(sw); sp.appendChild(document.createTextNode(n)); $('tskey').appendChild(sp); });
    $('tskey').appendChild(el('span', { 'class': 'muted' }, 'Biased rows show the raw split of the samples drawn under the bias, not the model\\'s probabilities.'));
    [['overview', 'Blue: 4-FPP alone, at the ATP site. Orange: 4-FPP when SB203580 (grey sticks) holds the ATP site, at the lipid pocket.'],
     ['site1_atp', 'ATP site: model pose in blue, crystal pose (2P5A) in thin black.'],
     ['site2_lipid', 'Lipid pocket: model pose in orange, crystal pose in thin black.']].forEach(function (x) {
      if (!T.img[x[0]]) return;
      var f = el('figure'); f.appendChild(el('img', { src: T.img[x[0]], alt: x[1], loading: 'lazy' })); f.appendChild(el('figcaption', { 'class': 'small muted' }, x[1])); $('tsimgs').appendChild(f);
    });
    var te = $('tsenergy');
    if (T.energy && T.energy.length) {
      var h2 = el('tr'); h2.appendChild(el('th', null, 'Measure')); T.energy_cols.forEach(function (c) { h2.appendChild(el('th', { 'class': 'n' }, c)); });
      var t2 = el('thead'); t2.appendChild(h2); te.appendChild(t2);
      var b2 = el('tbody');
      T.energy.forEach(function (r) {
        var tr = el('tr'); tr.appendChild(el('td', null, r.name));
        r.cells.forEach(function (c) { tr.appendChild(el('td', { 'class': 'n' }, c ? c[0] + '  (' + c[1] + ' to ' + c[2] + ')' : '–')); });
        b2.appendChild(tr);
      });
      te.appendChild(b2);
    }
    (T.notes || []).forEach(function (p) { $('tsnotes').appendChild(el('p', null, p)); });
  })();
"""


def patch(h: str) -> str:
    if 'id="twosite"' in h:
        return h
    for old, new in (
        (".legendbar {", CSS + ".legendbar {"),
        ('\n<section id="s1">', SECTION + '\n<section id="s1">'),
        ("  // ---------------------------------------------------------------- mek1 dF chart", JS + "\n  // ---------------------------------------------------------------- mek1 dF chart"),
    ):
        assert h.count(old) == 1, (old[:50], h.count(old))
        h = h.replace(old, new)
    return h


def main() -> None:
    if len(sys.argv) == 1:
        TEMPLATE.write_text(patch(TEMPLATE.read_text(encoding="utf-8")), encoding="utf-8")
        print("template has the two-site section")
        return
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    h = patch(src.read_text(encoding="utf-8"))
    m = re.search(r'(<script id="data" type="application/json">)(.*?)(</script>)', h, re.S)
    d = json.loads(m.group(2).replace("<\\/", "</"))
    d["twosite"] = json.loads((REPO / "outputs/analysis/twosite/page.json").read_text())
    blob = json.dumps(d, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    h = h[: m.start(2)] + blob + h[m.end(2):]
    i = h.find("<title>")  # the publish wrapper is added again on publish
    h = re.sub(r"</body>\s*</html>\s*$", "", h[i:] if i > 0 else h)
    dst.write_text(h, encoding="utf-8")
    print(f"wrote {dst} ({len(h)} bytes); rows {len(d['twosite']['rows'])}")


if __name__ == "__main__":
    main()
