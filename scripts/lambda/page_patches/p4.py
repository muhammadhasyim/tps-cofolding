"""Fourth patch: a cell running on Lambda shows only its Lambda pill (no 'queued' or 'not started' pill, no round line)."""
def patch4(s: str) -> str:
    if "lamrunning" in s:
        return s
    old = "          box.appendChild(el('span', { 'class': 'pill ' + s.cls }, label));\n          if (s.round !== null && s.round !== undefined) box.appendChild(el('span', { 'class': 'num small' }, 'round ' + s.round));\n"
    assert s.count(old) == 1, f"anchor count {s.count(old)}"
    new = ("          var lamrunning = msel === 'af3' && LAM[tg + '/' + m] && LAM[tg + '/' + m].running;\n"
           "          if (!lamrunning) {\n"
           "            box.appendChild(el('span', { 'class': 'pill ' + s.cls }, label));\n"
           "            if (s.round !== null && s.round !== undefined) box.appendChild(el('span', { 'class': 'num small' }, 'round ' + s.round));\n"
           "          }\n")
    return s.replace(old, new)
