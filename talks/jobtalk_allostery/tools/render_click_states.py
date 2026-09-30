#!/usr/bin/env python3
"""Render every click state of the presented slides as reference PNGs.

Builds a derived copy of jobtalk_allostery.pptx whose slide list is one slide
per (presented slide, click state): shapes not yet entered (or already exited)
at that click are cut out, paragraphs revealed later keep their space but lose
their text, and the animation timeline is dropped. LibreOffice renders that
deck in one pass; pages are then written as

    reference/clicks/slide-NN-click-KK.png

The raw XML is edited as text (balanced-tag scanning) so every namespace
prefix PowerPoint relies on survives. Needs reference/spec/*.json from
tools/pptx_spec.py. The original pptx is never modified.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PPTX = ROOT.parents[1] / "jobtalk_allostery.pptx"
SPEC = ROOT / "reference" / "spec"
OUT = ROOT / "reference" / "clicks"
SOFFICE = Path("/scratch/mh7373/tools/libreoffice/squashfs-root/opt/libreoffice25.8/program/soffice")
PDFTOPPM = Path("/scratch/mh7373/.pixi/envs/texlive-core/bin/pdftoppm")
SHAPE_TAGS = ("p:sp", "p:pic", "p:grpSp", "p:cxnSp", "p:graphicFrame")


def _block_end(xml: str, start: int, tag: str) -> int:
    """Index just past the element ``<tag ...>`` opening at ``start`` (nesting-aware)."""
    pat = re.compile(rf"<(/?){re.escape(tag)}(?=[\s>/])[^>]*?(/?)>")
    depth = 0
    for m in pat.finditer(xml, start):
        closing, selfclose = m.group(1) == "/", m.group(2) == "/"
        if closing:
            depth -= 1
        elif not selfclose:
            depth += 1
        if depth == 0:
            return m.end()
    raise ValueError(f"unbalanced <{tag}> at {start}")


def shape_span(xml: str, spid: int) -> tuple[int, int]:
    """(start, end) of the shape element whose cNvPr id is ``spid``."""
    m = re.search(rf'<p:cNvPr id="{spid}"[\s/>]', xml)
    if m is None:
        raise KeyError(spid)
    opens = [(xml.rfind(f"<{t}>", 0, m.start()), t) for t in SHAPE_TAGS]
    opens += [(xml.rfind(f"<{t} ", 0, m.start()), t) for t in SHAPE_TAGS]
    start, tag = max(opens)
    end = _block_end(xml, start, tag)
    # A shape inside mc:AlternateContent/mc:Choice: drop the whole alternate.
    head = xml[:start].rstrip()
    if re.search(r"<mc:Choice[^>]*>$", head):
        ac = xml.rfind("<mc:AlternateContent", 0, start)
        return ac, _block_end(xml, ac, "mc:AlternateContent")
    return start, end


def blank_paragraph(shape_xml: str, index: int) -> str:
    """Keep paragraph ``index`` in place but make its text invisible (spaces)."""
    starts = [m.start() for m in re.finditer(r"<a:p(?=[\s>])", shape_xml)]
    if index >= len(starts):
        return shape_xml
    s = starts[index]
    e = _block_end(shape_xml, s, "a:p")
    para = re.sub(r"(<a:t>)([^<]*)(</a:t>)", lambda m: m.group(1) + " " * len(m.group(2)) + m.group(3), shape_xml[s:e])
    return shape_xml[:s] + para + shape_xml[e:]


def state_xml(xml: str, spec: dict, k: int) -> str:
    ranges = spec["visibility"]["ranges"]
    hide_shapes: list[int] = []
    blank: dict[int, list[int]] = {}
    for key, (first, last) in ranges.items():
        hidden = k < first or (last is not None and k > last)
        if not hidden:
            continue
        if ":p" in key:
            sid, p = key.split(":p")
            blank.setdefault(int(sid), []).append(int(p))
        else:
            hide_shapes.append(int(key))
    for sid, paras in blank.items():
        if sid in hide_shapes:
            continue
        s, e = shape_span(xml, sid)
        chunk = xml[s:e]
        for p in sorted(paras):
            chunk = blank_paragraph(chunk, p)
        xml = xml[:s] + chunk + xml[e:]
    for sid in hide_shapes:
        try:
            s, e = shape_span(xml, sid)
        except KeyError:
            continue  # already removed with an enclosing group
        xml = xml[:s] + xml[e:]
    xml = re.sub(r"<p:timing>.*?</p:timing>", "", xml, flags=re.S)
    return xml


def build_deck(states: list[tuple[int, int, str]], dst: Path) -> None:
    """Copy the pptx with the slide list replaced by the given state slides."""
    src = zipfile.ZipFile(PPTX)
    pres = src.read("ppt/presentation.xml").decode()
    prels = src.read("ppt/_rels/presentation.xml.rels").decode()
    ctypes = src.read("[Content_Types].xml").decode()
    sld_ids, rel_add, ct_add = [], [], []
    new_parts: dict[str, bytes] = {}
    for i, (n, k, part) in enumerate(states):
        name = f"slide{9000 + i}.xml"
        new_parts[f"ppt/slides/{name}"] = state_xml(src.read(part).decode(), json.loads((SPEC / f"slide-{n:02d}.json").read_text()), k).encode()
        d, base = part.rsplit("/", 1)
        new_parts[f"ppt/slides/_rels/{name}.rels"] = src.read(f"{d}/_rels/{base}.rels")
        rid = f"rIdState{i}"
        sld_ids.append(f'<p:sldId id="{3000 + i}" r:id="{rid}"/>')
        rel_add.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/{name}"/>'
        )
        ct_add.append(
            f'<Override PartName="/ppt/slides/{name}" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        )
    pres = re.sub(r"<p:sldIdLst>.*?</p:sldIdLst>", "<p:sldIdLst>" + "".join(sld_ids) + "</p:sldIdLst>", pres, flags=re.S)
    prels = prels.replace("</Relationships>", "".join(rel_add) + "</Relationships>")
    ctypes = ctypes.replace("</Types>", "".join(ct_add) + "</Types>")
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as out:
        for item in src.infolist():
            if item.filename == "ppt/presentation.xml":
                out.writestr(item, pres)
            elif item.filename == "ppt/_rels/presentation.xml.rels":
                out.writestr(item, prels)
            elif item.filename == "[Content_Types].xml":
                out.writestr(item, ctypes)
            else:
                out.writestr(item, src.read(item.filename))
        for name, data in new_parts.items():
            out.writestr(name, data)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slides", type=int, nargs="*")
    ap.add_argument("--dpi", type=int, default=80)
    args = ap.parse_args(argv)
    index = json.loads((SPEC / "index.json").read_text())["presented"]
    states: list[tuple[int, int, str]] = []
    for row in index:
        if args.slides and row["number"] not in args.slides:
            continue
        for k in range(row["n_clicks"] + 1):
            states.append((row["number"], k, row["part"]))
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        deck = Path(tmp) / "states.pptx"
        build_deck(states, deck)
        subprocess.run(
            [str(SOFFICE), "--headless", f"-env:UserInstallation=file://{tmp}/lo", "--convert-to", "pdf", "--outdir", tmp, str(deck)],
            check=True, capture_output=True,
        )
        subprocess.run([str(PDFTOPPM), "-r", str(args.dpi), "-png", str(Path(tmp) / "states.pdf"), str(Path(tmp) / "pg")], check=True)
        pages = sorted(Path(tmp).glob("pg-*.png"))
        if len(pages) != len(states):
            raise SystemExit(f"rendered {len(pages)} pages for {len(states)} states")
        for (n, k, _), page in zip(states, pages):
            shutil.move(page, OUT / f"slide-{n:02d}-click-{k:02d}.png")
    print(f"wrote {len(states)} click states to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
