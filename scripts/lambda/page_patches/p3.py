"""Third-level patch: a Hosts table (ssh logins, no keys) in the Lambda section."""
def patch3(s: str) -> str:
    if 'id="lamhosts"' in s:
        return s
    def sub(old, new):
        nonlocal s
        assert s.count(old) == 1, f"anchor count {s.count(old)}: {old[:70]!r}"
        s = s.replace(old, new)
    sub('  <div class="scroll"><table id="lamtable"></table></div>',
        '  <h3>Hosts</h3>\n  <p class="prose muted small" id="lamhostnote"></p>\n  <div class="scroll"><table id="lamhosts"></table></div>\n  <h3>Cells</h3>\n  <div class="scroll"><table id="lamtable"></table></div>')
    sub("    var t = $('lamtable'); t.textContent = '';",
        """    var HS = L.hosts || [];
    if (HS.length) {
      $('lamhostnote').textContent = 'Instances in us-east-1, user ubuntu, SSH key "' + (L.key || '') + '". The persistent filesystem ' + (L.fs || '') + ' is attached to every instance and the cells write their outputs there (outputs/<run set>/<target>/<method>). A new instance is set up with scripts/lambda/bootstrap_instance.sh; the host and cell map is lambda/hosts.json and lambda/plan_live.json in the score-tempering-v2 worktree.';
      var ht = $('lamhosts'); ht.textContent = '';
      var hh = el('tr'); ['Host', 'GPU', 'SSH login', 'Running now'].forEach(function (x) { hh.appendChild(el('th', null, x)); });
      var hth = el('thead'); hth.appendChild(hh); ht.appendChild(hth);
      var hb = el('tbody');
      HS.forEach(function (h) {
        var tr = el('tr'); tr.appendChild(el('td', null, h.label)); tr.appendChild(el('td', null, h.gpu));
        var cd = el('td'); cd.appendChild(el('code', null, h.ssh)); tr.appendChild(cd);
        tr.appendChild(el('td', null, h.cell || '–')); hb.appendChild(tr);
      });
      ht.appendChild(hb);
    }
    var t = $('lamtable'); t.textContent = '';""")
    return s
