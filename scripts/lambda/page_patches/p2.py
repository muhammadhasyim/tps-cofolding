"""Second-level patch: show which Lambda GPU each cell is running on (applies on top of lam_patch)."""
def patch2(s: str) -> str:
    if "Running now" in s:
        return s
    def sub(old, new):
        nonlocal s
        assert s.count(old) == 1, f"anchor count {s.count(old)}: {old[:70]!r}"
        s = s.replace(old, new)
    sub("          if (lc) box.appendChild(el('span', { 'class': 'pill ' + (lc.wave === 1 ? 'lam' : 'lamc'),",
        "          if (lc && lc.running) box.appendChild(el('span', { 'class': 'pill run', title: lc.running.gpu + ' on Lambda (' + lc.running.host + '), ' + lc.running.mem_used_gib + ' of ' + lc.running.mem_total_gib + ' GiB, ' + lc.running.util + '% utilisation' }, 'running on Lambda \\u00b7 ' + lc.running.gpu_short));\n"
        "          else if (lc) box.appendChild(el('span', { 'class': 'pill ' + (lc.wave === 1 ? 'lam' : 'lamc'),")
    sub("['Cell', 'Model', 'GPU memory', 'Wave', 'Host · GPU']", "['Cell', 'Model', 'GPU memory', 'Wave', 'Host · GPU', 'Running now']")
    sub("      tr.appendChild(el('td', null, c.host || '–')); tb.appendChild(tr);",
        "      tr.appendChild(el('td', null, c.host || '\\u2013'));\n"
        "      var rn = c.running, nowtd = el('td');\n"
        "      if (rn) { nowtd.appendChild(el('span', { 'class': 'pill run' }, rn.gpu)); nowtd.appendChild(el('span', { 'class': 'num small' }, ' ' + rn.host + ' \\u00b7 ' + rn.mem_used_gib + '/' + rn.mem_total_gib + ' GiB \\u00b7 ' + rn.util + '% \\u00b7 ' + (rn.round ? 'round ' + rn.round : 'seeding'))); }\n"
        "      else nowtd.textContent = '\\u2013';\n"
        "      tr.appendChild(nowtd); tb.appendChild(tr);")
    sub("    var w1 = cells.filter(function (c) { return c.wave === 1; }).length;",
        "    var w1 = cells.filter(function (c) { return c.wave === 1; }).length, nrun = cells.filter(function (c) { return c.running; }).length;")
    sub("' follow only if the $2000 credit lasts.",
        "' follow only if the $2000 credit lasts. Running on Lambda now: ' + nrun + (L.running_updated ? ' (as of ' + L.running_updated + ')' : '') + '.")
    return s
