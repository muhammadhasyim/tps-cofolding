#!/usr/bin/env python
"""Check the cited references of the paper against bibliographic records (23 Nov 2026).

The user: "scan for hallucinated references". For every key cited in the main text or the SI, the entry of
references.bib is compared with the record of its DOI at Crossref (or of its arXiv identifier at arXiv); an entry
without either is searched at Crossref by title. Reported per entry: whether a record exists, the similarity of the
titles, and whether the first author's family name and the year agree. Nothing but the bibliographic fields of the
references is sent out.

    python -I scripts/paper/check_references.py [--out FILE.json]
"""
import difflib
import glob
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2] / "third_party/boltz-tps-paper"
UA = {"User-Agent": "reference-checker/1.0 (bibliography verification)"}


def get(url: str, tries: int = 3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(1.5 * (i + 1))
    return err


def clean(s: str) -> str:
    s = re.sub(r"\\[a-zA-Z]+\s*|[{}$\\~^_]", " ", s or "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def field(entry: str, name: str) -> str:
    m = re.search(r"\b%s\s*=\s*" % name, entry, flags=re.I)
    if not m:
        return ""
    i = m.end()
    if entry[i] == "{":
        depth, j = 0, i
        while j < len(entry):
            depth += entry[j] == "{"
            depth -= entry[j] == "}"
            if depth == 0:
                break
            j += 1
        return entry[i + 1:j]
    m2 = re.match(r'"([^"]*)"|([^,\n]*)', entry[i:])
    return (m2.group(1) or m2.group(2) or "").strip()


def first_family(authors: str) -> str:
    a = authors.split(" and ")[0].strip()
    fam = a.split(",")[0] if "," in a else a.split()[-1] if a.split() else ""
    return clean(fam)


def main() -> None:
    bib = (PAPER / "references.bib").read_text()
    entries = {m.group(2): m.group(0) for m in re.finditer(r"@(\w+)\{([^,\s]+),.*?\n\}\s*\n", bib, flags=re.S)}
    cited = set()
    for f in glob.glob(str(PAPER / "*.tex")) + glob.glob(str(PAPER / "anc/*.tex")) + glob.glob(str(PAPER / "figures/*.tex")):
        s = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in open(f).read().splitlines())
        for g in re.findall(r"\\cite[a-z]*\{([^}]*)\}", s):
            cited |= {k.strip() for k in g.split(",")}
    rows = []
    for key in sorted(cited):
        e = entries[key]
        title, year, doi = field(e, "title"), field(e, "year"), field(e, "doi").strip()
        fam = first_family(field(e, "author"))
        arx = re.search(r"(\d{4}\.\d{4,5})", field(e, "eprint") + " " + field(e, "url") + " " + field(e, "journal") + " " + field(e, "note") + " " + doi)
        row = {"key": key, "title": title[:90], "year": year, "doi": doi, "source": "", "found": False, "title_sim": 0.0, "author_ok": None, "year_ok": None, "record_title": ""}
        rec_title, rec_fam, rec_year = "", "", ""
        if doi and "arxiv" not in doi.lower():
            raw = get("https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/"))
            row["source"] = "crossref-doi"
            if isinstance(raw, bytes):
                m = json.loads(raw)["message"]
                rec_title = (m.get("title") or [""])[0]
                rec_fam = clean((m.get("author") or [{}])[0].get("family", ""))
                parts = (m.get("issued") or {}).get("date-parts") or [[None]]
                rec_year = str(parts[0][0] or "")
                row["found"] = True
        elif arx:
            raw = get("http://export.arxiv.org/api/query?id_list=" + arx.group(1))
            row["source"] = "arxiv"
            if isinstance(raw, bytes):
                ns = {"a": "http://www.w3.org/2005/Atom"}
                ent = ET.fromstring(raw).find("a:entry", ns)
                if ent is not None and ent.find("a:title", ns) is not None and "Error" not in (ent.find("a:title", ns).text or ""):
                    rec_title = ent.find("a:title", ns).text or ""
                    au = ent.find("a:author/a:name", ns)
                    rec_fam = clean((au.text or "").split()[-1]) if au is not None else ""
                    rec_year = (ent.find("a:published", ns).text or "")[:4]
                    row["found"] = True
            time.sleep(3)
        else:
            q = urllib.parse.quote(f"{title} {fam}")
            raw = get(f"https://api.crossref.org/works?rows=3&query.bibliographic={q}")
            row["source"] = "crossref-search"
            if isinstance(raw, bytes):
                best = (0.0, None)
                for m in json.loads(raw)["message"]["items"]:
                    t = (m.get("title") or [""])[0]
                    sim = difflib.SequenceMatcher(None, clean(title), clean(t)).ratio()
                    if sim > best[0]:
                        best = (sim, m)
                if best[1] is not None:
                    m = best[1]
                    rec_title = (m.get("title") or [""])[0]
                    rec_fam = clean((m.get("author") or [{}])[0].get("family", ""))
                    parts = (m.get("issued") or {}).get("date-parts") or [[None]]
                    rec_year = str(parts[0][0] or "")
                    row["found"] = best[0] > 0.6
                    row["doi_found"] = m.get("DOI", "")
        row["record_title"] = rec_title[:90]
        row["title_sim"] = round(difflib.SequenceMatcher(None, clean(title), clean(rec_title)).ratio(), 2) if rec_title else 0.0
        if rec_fam:
            row["author_ok"] = fam == rec_fam or fam in rec_fam or rec_fam in fam
        if rec_year and year:
            row["year_ok"] = abs(int(rec_year) - int(re.sub(r"\D", "", year)[:4] or 0)) <= 1
        rows.append(row)
        time.sleep(0.25)
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    if out:
        out.write_text(json.dumps(rows, indent=1))
    flagged = [r for r in rows if not r["found"] or r["title_sim"] < 0.8 or r["author_ok"] is False or r["year_ok"] is False]
    print(f"{len(rows)} cited references; {len(rows) - len(flagged)} confirmed; {len(flagged)} to look at")
    for r in flagged:
        print(f"  {r['key']:28s} [{r['source']}] found={r['found']} title_sim={r['title_sim']} author_ok={r['author_ok']} year_ok={r['year_ok']}")
        print(f"      bib:    {r['title']} ({r['year']})")
        print(f"      record: {r['record_title']}")


if __name__ == "__main__":
    main()
