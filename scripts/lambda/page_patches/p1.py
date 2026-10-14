"""Add the Lambda offload markers to the progress-page HTML (template or the live page)."""
import re, sys

def patch(s: str) -> str:
    if "id=\"lamtable\"" in s:
        return s
    def sub(old, new, count=1):
        nonlocal s
        assert s.count(old) >= 1, f"anchor missing: {old[:60]!r}"
        s = s.replace(old, new, count)
    sub(".pill.arch { color: var(--muted); border-style: dotted; }",
        ".pill.arch { color: var(--muted); border-style: dotted; }\n.pill.lam { color: var(--m-metad); font-weight: 500; }\n.pill.lamc { color: var(--m-metad); border-style: dashed; }")
    sub("  var STORIES = D.stories || {};",
        "  var LAM = {}; ((D.lambda || {}).cells || []).forEach(function (c) { if (c.set === 'af3') LAM[c.target + '/' + c.method] = c; });\n  var STORIES = D.stories || {};")
    sub("          var bd = samplerBadge(s.rec); if (bd) box.appendChild(bd);\n",
        "          var bd = samplerBadge(s.rec); if (bd) box.appendChild(bd);\n"
        "          var lc = msel === 'af3' ? LAM[tg + '/' + m] : null;\n"
        "          if (lc) box.appendChild(el('span', { 'class': 'pill ' + (lc.wave === 1 ? 'lam' : 'lamc'), title: lc.wave === 1 ? 'Planned for Lambda: ' + lc.host : 'Candidate for Lambda if the credit lasts' }, lc.wave === 1 ? '→ Lambda' : 'Lambda if budget'));\n")
    sub("['none', 'not started / planned / out of scope', 'no output directory']]",
        "['lam', '→ Lambda', 'never started, no checkpoint; planned for the first Lambda wave (a GPU is assigned)'], ['lamc', 'Lambda if budget', 'never started; moves to Lambda only if the credit allows'], ['none', 'not started / planned / out of scope', 'no output directory']]")
    sub('<section id="fes">', '''<section id="lambda">
  <h2>Offload to Lambda</h2>
  <p class="prose muted small" id="lamnote"></p>
  <div class="scroll"><table id="lamtable"></table></div>
</section>

<section id="fes">''')
    sub("  // ---------------------------------------------------------------- FES explorer\n", '''  // ---------------------------------------------------------------- Lambda offload
  (function () {
    var L = D.lambda || {}, cells = (L.cells || []).slice(), sec = $('lambda');
    if (!cells.length) { if (sec) sec.style.display = 'none'; return; }
    cells.sort(function (a, b) { return a.wave - b.wave || (a.id < b.id ? -1 : 1); });
    var w1 = cells.filter(function (c) { return c.wave === 1; }).length;
    $('lamnote').textContent = cells.length + ' cells have never started and have no checkpoint, so they can move to Lambda without losing work: ' + w1 + ' are assigned to GPUs for the first wave (' + (L.fleet || '') + '), the other ' + (cells.length - w1) + ' follow only if the $2000 credit lasts. Cells that already have checkpoints stay on Torch and resume there. GPU memory is the nvidia-smi reading of the running Torch cells of the same target; blank means not measured, so the cell is placed on an 80 GB card.';
    var t = $('lamtable'); t.textContent = '';
    var hr = el('tr'); ['Cell', 'Model', 'GPU memory', 'Wave', 'Host · GPU'].forEach(function (h, i) { hr.appendChild(el('th', i === 2 ? { 'class': 'n' } : null, h)); });
    var th = el('thead'); th.appendChild(hr); t.appendChild(th);
    var tb = el('tbody');
    cells.forEach(function (c) {
      var tr = el('tr'); tr.appendChild(el('td', null, c.target + ' · ' + (MNAME[c.method] || c.method)));
      tr.appendChild(el('td', null, c.model));
      tr.appendChild(el('td', { 'class': 'n' }, c.mem_gib ? c.mem_gib + ' GiB' : '–'));
      var td = el('td'); td.appendChild(el('span', { 'class': 'pill ' + (c.wave === 1 ? 'lam' : 'lamc') }, c.wave === 1 ? '→ Lambda' : 'if budget')); tr.appendChild(td);
      tr.appendChild(el('td', null, c.host || '–')); tb.appendChild(tr);
    });
    t.appendChild(tb);
  })();

  // ---------------------------------------------------------------- FES explorer
''')
    return s

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    open(dst, "w", encoding="utf-8").write(patch(open(src, encoding="utf-8").read()))
