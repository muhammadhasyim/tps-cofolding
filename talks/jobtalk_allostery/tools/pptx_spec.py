#!/usr/bin/env python3
"""Per-slide layout + reveal spec of jobtalk_allostery.pptx for the Beamer port.

For every *presented* slide (hidden slides are skipped) this writes
``reference/spec/slide-NN.json`` and one line-per-shape ``slide-NN.md``:

* every shape, flattened out of groups, with its box as fractions of the
  slide (x0, y0, x1, y1), z-order, kind (text / picture / shape / video),
  text paragraphs (point size, bullet level, bold/italic/superscript runs),
  fill colour and alpha, rounded-rectangle geometry;
* pictures exported to ``figures/pptx/sNN_<shape id>.<ext>`` with the crop
  set in PowerPoint (``a:srcRect``) applied and aspect preserved, so the
  Beamer frame can size them by one dimension only;
* the click script from ``p:timing``: for each click, the shapes (or
  paragraph ranges of a shape) that enter, exit or are emphasised, with
  "with previous" / "after previous" effects folded into their click.

Only the standard library and Pillow are used. The pptx is read, never written.

    python tools/pptx_spec.py            # all presented slides
    python tools/pptx_spec.py --slides 2 3
"""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PPTX = ROOT.parents[1] / "jobtalk_allostery.pptx"
SPEC_DIR = ROOT / "reference" / "spec"
FIG_DIR = ROOT / "figures" / "pptx"

NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "a14": "http://schemas.microsoft.com/office/drawing/2010/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "p14": "http://schemas.microsoft.com/office/powerpoint/2010/main",
}
R_EMBED = f"{{{NS['r']}}}embed"
R_LINK = f"{{{NS['r']}}}link"
R_ID = f"{{{NS['r']}}}id"


def q(tag: str) -> str:
    pre, name = tag.split(":")
    return f"{{{NS[pre]}}}{name}"


# ----------------------------------------------------------------- package
@dataclass
class Package:
    z: zipfile.ZipFile
    slide_w: int = 0
    slide_h: int = 0
    order: list[str] = field(default_factory=list)  # slide part names in presentation order
    hidden: set[str] = field(default_factory=set)

    @classmethod
    def open(cls, path: Path) -> "Package":
        z = zipfile.ZipFile(path)
        pkg = cls(z)
        pres = ET.fromstring(z.read("ppt/presentation.xml"))
        sz = pres.find("p:sldSz", NS)
        pkg.slide_w, pkg.slide_h = int(sz.get("cx")), int(sz.get("cy"))
        rels = pkg.rels("ppt/presentation.xml")
        for sid in pres.find("p:sldIdLst", NS):
            part = rels[sid.get(R_ID)]
            pkg.order.append(part)
            if ET.fromstring(z.read(part)).get("show") == "0":
                pkg.hidden.add(part)
        return pkg

    def rels(self, part: str) -> dict[str, str]:
        d, name = part.rsplit("/", 1)
        rp = f"{d}/_rels/{name}.rels"
        out: dict[str, str] = {}
        if rp not in self.z.namelist():
            return out
        for rel in ET.fromstring(self.z.read(rp)):
            tgt = rel.get("Target")
            if rel.get("TargetMode") == "External":
                out[rel.get("Id")] = tgt
                continue
            parts = (d + "/" + tgt).split("/")
            stack: list[str] = []
            for p in parts:
                if p == "..":
                    stack.pop()
                elif p and p != ".":
                    stack.append(p)
            out[rel.get("Id")] = "/".join(stack)
        return out


# ----------------------------------------------------------------- geometry
@dataclass
class Xf:
    """Child-to-slide affine map of a group (scale + offset per axis)."""

    sx: float = 1.0
    sy: float = 1.0
    ox: float = 0.0
    oy: float = 0.0

    def box(self, off: tuple[int, int], ext: tuple[int, int]) -> tuple[float, float, float, float]:
        x0 = self.ox + self.sx * off[0]
        y0 = self.oy + self.sy * off[1]
        return x0, y0, x0 + self.sx * ext[0], y0 + self.sy * ext[1]

    def compose(self, grp_xfrm: ET.Element) -> "Xf":
        off = grp_xfrm.find("a:off", NS)
        ext = grp_xfrm.find("a:ext", NS)
        choff = grp_xfrm.find("a:chOff", NS)
        chext = grp_xfrm.find("a:chExt", NS)
        ox, oy = int(off.get("x")), int(off.get("y"))
        cx, cy = int(ext.get("cx")), int(ext.get("cy"))
        chx, chy = int(choff.get("x")), int(choff.get("y"))
        chcx, chcy = max(1, int(chext.get("cx"))), max(1, int(chext.get("cy")))
        gsx, gsy = cx / chcx, cy / chcy
        # child point c -> group point: off + (c - chOff) * ext/chExt -> parent map
        return Xf(
            sx=self.sx * gsx,
            sy=self.sy * gsy,
            ox=self.ox + self.sx * (ox - chx * gsx),
            oy=self.oy + self.sy * (oy - chy * gsy),
        )


def _xfrm(el: ET.Element) -> ET.Element | None:
    for path in ("p:spPr/a:xfrm", "p:grpSpPr/a:xfrm", "p:xfrm"):
        x = el.find(path, NS)
        if x is not None:
            return x
    return None


def _off_ext(x: ET.Element) -> tuple[tuple[int, int], tuple[int, int]]:
    off, ext = x.find("a:off", NS), x.find("a:ext", NS)
    return (int(off.get("x")), int(off.get("y"))), (int(ext.get("cx")), int(ext.get("cy")))


# ----------------------------------------------------------------- text
def _color(el: ET.Element | None) -> dict[str, Any] | None:
    if el is None:
        return None
    for tag in ("a:srgbClr", "a:schemeClr", "a:prstClr"):
        c = el.find(tag, NS)
        if c is not None:
            out: dict[str, Any] = {"kind": tag.split(":")[1], "val": c.get("val")}
            a = c.find("a:alpha", NS)
            if a is not None:
                out["alpha"] = int(a.get("val")) / 100000
            for mod in ("lumMod", "lumOff", "tint", "shade"):
                m = c.find(f"a:{mod}", NS)
                if m is not None:
                    out[mod] = int(m.get("val")) / 100000
            return out
    return None


def _math_text(el: ET.Element) -> str:
    return "".join(t.text or "" for t in el.iter(q("m:t")))


def paragraphs(tx: ET.Element | None) -> list[dict[str, Any]]:
    if tx is None:
        return []
    out = []
    for p in tx.findall("a:p", NS):
        ppr = p.find("a:pPr", NS)
        para: dict[str, Any] = {"lvl": int(ppr.get("lvl", 0)) if ppr is not None else 0, "runs": []}
        if ppr is not None:
            if ppr.get("algn"):
                para["align"] = ppr.get("algn")
            if ppr.find("a:buNone", NS) is not None:
                para["bullet"] = None
            elif ppr.find("a:buChar", NS) is not None:
                para["bullet"] = ppr.find("a:buChar", NS).get("char")
            elif ppr.find("a:buAutoNum", NS) is not None:
                para["bullet"] = "auto:" + ppr.find("a:buAutoNum", NS).get("type", "")
        for child in p:
            tag = child.tag.split("}")[1]
            if tag in ("r", "fld"):
                rpr = child.find("a:rPr", NS)
                run: dict[str, Any] = {"t": (child.find("a:t", NS).text or "") if child.find("a:t", NS) is not None else ""}
                if rpr is not None:
                    if rpr.get("sz"):
                        run["sz"] = int(rpr.get("sz")) / 100
                    for flag in ("b", "i", "u"):
                        if rpr.get(flag) in ("1", "true", "sng"):
                            run[flag] = True
                    if rpr.get("baseline"):
                        run["baseline"] = int(rpr.get("baseline")) / 1000
                    col = _color(rpr.find("a:solidFill", NS))
                    if col:
                        run["color"] = col
                    latin = rpr.find("a:latin", NS)
                    if latin is not None and "Math" in (latin.get("typeface") or ""):
                        run["math_font"] = True
                para["runs"].append(run)
            elif tag == "br":
                para["runs"].append({"t": "\n"})
            elif tag == "AlternateContent":
                m = child.find(".//m:oMath", NS)
                if m is not None:
                    para["runs"].append({"t": _math_text(m), "omml": True})
        text = "".join(r["t"] for r in para["runs"])
        para["text"] = text
        sizes = [r["sz"] for r in para["runs"] if "sz" in r]
        if sizes:
            para["sz"] = max(sizes)
        out.append(para)
    return out


# ----------------------------------------------------------------- shapes
def walk(
    pkg: Package,
    part: str,
    tree: ET.Element,
    xf: Xf,
    group_path: list[int],
    rels: dict[str, str],
    shapes: list[dict[str, Any]],
) -> None:
    for el in tree:
        tag = el.tag.split("}")[1]
        if tag == "AlternateContent":
            choice = el.find("mc:Choice", NS)
            if choice is not None:
                walk(pkg, part, choice, xf, group_path, rels, shapes)
            continue
        if tag not in ("sp", "pic", "grpSp", "graphicFrame", "cxnSp"):
            continue
        cnv = el.find(".//p:cNvPr", NS)
        sid = int(cnv.get("id"))
        name = cnv.get("name", "")
        x = _xfrm(el)
        rec: dict[str, Any] = {"id": sid, "name": name, "kind": tag, "groups": list(group_path), "z": len(shapes)}
        if cnv.get("descr"):
            rec["descr"] = cnv.get("descr")[:200]
        ph = el.find(".//p:nvPr/p:ph", NS)
        if ph is not None:
            rec["placeholder"] = ph.get("type", "body")
        if x is not None:
            off, ext = _off_ext(x)
            x0, y0, x1, y1 = xf.box(off, ext)
            rec["box"] = [round(x0 / pkg.slide_w, 4), round(y0 / pkg.slide_h, 4),
                          round(x1 / pkg.slide_w, 4), round(y1 / pkg.slide_h, 4)]
            if x.get("rot"):
                rec["rot"] = int(x.get("rot")) / 60000
            if x.get("flipH") == "1":
                rec["flipH"] = True
        if tag == "grpSp":
            shapes.append(rec)
            gx = el.find("p:grpSpPr/a:xfrm", NS)
            walk(pkg, part, el, xf.compose(gx) if gx is not None else xf, group_path + [sid], rels, shapes)
            continue
        geom = el.find(".//a:prstGeom", NS)
        if geom is not None:
            rec["geom"] = geom.get("prst")
        sppr = el.find("p:spPr", NS)
        if sppr is not None:
            fill = _color(sppr.find("a:solidFill", NS))
            if fill:
                rec["fill"] = fill
            ln = sppr.find("a:ln", NS)
            if ln is not None and ln.find("a:noFill", NS) is None:
                lc = _color(ln.find("a:solidFill", NS))
                rec["line"] = {"w_pt": int(ln.get("w", 12700)) / 12700, **({"color": lc} if lc else {})}
            if sppr.find("a:effectLst/a:outerShdw", NS) is not None:
                rec["shadow"] = True
        if tag == "sp":
            paras = paragraphs(el.find("p:txBody", NS))
            if any(p["text"].strip() for p in paras):
                rec["paras"] = paras
        if tag == "pic":
            blip = el.find(".//a:blip", NS)
            if blip is not None and blip.get(R_EMBED):
                rec["media"] = rels.get(blip.get(R_EMBED))
                src = el.find(".//p:blipFill/a:srcRect", NS)
                if src is not None and any(src.get(k) for k in "ltrb"):
                    rec["crop"] = {k: int(src.get(k, 0)) / 100000 for k in "ltrb"}
                alpha = blip.find("a:alphaModFix", NS)
                if alpha is not None:
                    rec["alpha"] = int(alpha.get("amt")) / 100000
            vid = el.find(".//a:videoFile", NS)
            med = el.find(".//p14:media", NS)
            if vid is not None or med is not None:
                rec["kind"] = "video"
                rid = (med.get(R_EMBED) if med is not None else None) or vid.get(R_LINK)
                rec["video"] = rels.get(rid)
        if tag == "graphicFrame":
            rec["graphic"] = el.find(".//a:graphicData", NS).get("uri", "").rsplit("/", 1)[-1]
        shapes.append(rec)


# ----------------------------------------------------------------- timing
def _effects(ctn: ET.Element) -> list[dict[str, Any]]:
    """Leaf effects (presetClass set) under a click-group cTn, in order."""
    out = []
    for c in ctn.iter(q("p:cTn")):
        cls = c.get("presetClass")
        if not cls:
            continue
        tgt = c.find(".//p:spTgt", NS)
        if tgt is None:
            continue
        eff: dict[str, Any] = {
            "spid": int(tgt.get("spid")),
            "class": cls,
            "preset": int(c.get("presetID", 0)),
            "node": c.get("nodeType"),
        }
        rg = tgt.find("p:txEl/p:pRg", NS)
        if rg is not None:
            eff["paras"] = [int(rg.get("st")), int(rg.get("end"))]
        # exit effects that are really "fade to" emphasis are classed emph
        out.append(eff)
    return out


def click_script(slide: ET.Element) -> list[dict[str, Any]]:
    """One entry per click (click 0 = effects that run without a click)."""
    main = slide.find(".//p:cTn[@nodeType='mainSeq']", NS)
    if main is None:
        return []
    steps: list[dict[str, Any]] = []
    for grp in main.find("p:childTnLst", NS).findall("p:par", NS):
        effs = _effects(grp)
        if not effs:
            continue
        auto = effs[0]["node"] in ("afterEffect", "withEffect")
        if auto and not steps:
            steps.append({"click": 0, "effects": effs})
        elif auto:
            steps[-1]["effects"].extend(effs)  # chained onto the previous click
        else:
            steps.append({"click": (steps[-1]["click"] + 1) if steps else 1, "effects": effs})
    return steps


def visibility(shapes: list[dict[str, Any]], steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Shape id (or "id:p<i>" for a paragraph) -> [first visible click, last visible click|None]."""
    n_clicks = max((s["click"] for s in steps), default=0)
    vis: dict[str, list[Any]] = {}
    for s in steps:
        for e in s["effects"]:
            keys = [str(e["spid"])]
            if "paras" in e:
                keys = [f"{e['spid']}:p{i}" for i in range(e["paras"][0], e["paras"][1] + 1)]
            for k in keys:
                cur = vis.setdefault(k, [0, None])
                if e["class"] == "entr":
                    cur[0] = s["click"]
                elif e["class"] == "exit":
                    cur[1] = s["click"] - 1
    return {"n_clicks": n_clicks, "ranges": vis}


# ----------------------------------------------------------------- media
def export_picture(pkg: Package, slide_no: int, rec: dict[str, Any]) -> None:
    media = rec.get("media")
    if not media or media not in pkg.z.namelist():
        return
    ext = media.rsplit(".", 1)[-1].lower()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"s{slide_no:02d}_{rec['id']}"
    data = pkg.z.read(media)
    rec["media_ext"] = ext
    if ext in ("png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp"):
        from PIL import Image

        im = Image.open(io.BytesIO(data))
        rec["media_px"] = list(im.size)
        crop = rec.get("crop")
        if crop:
            w, h = im.size
            # negative srcRect values pad (letterbox) rather than crop
            box = (round(w * crop["l"]), round(h * crop["t"]), round(w * (1 - crop["r"])), round(h * (1 - crop["b"])))
            if min(box[0], box[1]) >= 0 and box[2] <= w and box[3] <= h:
                im = im.crop(box)
            else:
                canvas = Image.new("RGBA", (box[2] - box[0], box[3] - box[1]), (0, 0, 0, 0))
                canvas.paste(im.convert("RGBA"), (-box[0], -box[1]))
                im = canvas
        out_ext = "png" if ext in ("png", "gif", "tif", "tiff", "bmp") or im.mode in ("RGBA", "LA", "P") else "jpg"
        if ext == "gif":
            rec["animated_gif"] = True
        out = FIG_DIR / f"{stem}.{out_ext}"
        if out_ext == "jpg":
            im.convert("RGB").save(out, quality=95)
        else:
            im.save(out)
        rec["file"] = str(out.relative_to(ROOT / "figures"))
        rec["file_px"] = list(im.size)
    else:
        out = FIG_DIR / f"{stem}.{ext}"
        out.write_bytes(data)
        rec["file"] = str(out.relative_to(ROOT / "figures"))
        rec["needs_convert"] = True


def slide_spec(pkg: Package, part: str, number: int) -> dict[str, Any]:
    root = ET.fromstring(pkg.z.read(part))
    rels = pkg.rels(part)
    shapes: list[dict[str, Any]] = []
    walk(pkg, part, root.find("p:cSld/p:spTree", NS), Xf(), [], rels, shapes)
    for rec in shapes:
        if rec["kind"] in ("pic", "video"):
            export_picture(pkg, number, rec)
        if rec.get("video") and rec["video"] in pkg.z.namelist():
            FIG_DIR.mkdir(parents=True, exist_ok=True)
            out = FIG_DIR / f"s{number:02d}_{rec['id']}_video.{rec['video'].rsplit('.', 1)[-1]}"
            out.write_bytes(pkg.z.read(rec["video"]))
            rec["video_file"] = str(out.relative_to(ROOT / "figures"))
    steps = click_script(root)
    return {
        "number": number,
        "part": part,
        "slide_aspect": pkg.slide_w / pkg.slide_h,
        "shapes": shapes,
        "clicks": steps,
        "visibility": visibility(shapes, steps),
    }


def summary_md(spec: dict[str, Any]) -> str:
    vis = spec["visibility"]["ranges"]
    lines = [f"# slide {spec['number']} ({spec['part']})  clicks={spec['visibility']['n_clicks']}", ""]
    lines.append("id | kind | box x0 y0 x1 y1 | groups | visible | content")
    for s in spec["shapes"]:
        box = " ".join(f"{v:.3f}" for v in s.get("box", [])) or "-"
        v = vis.get(str(s["id"]))
        vr = f"{v[0]}..{'' if v[1] is None else v[1]}" if v else "always"
        content = ""
        if "paras" in s:
            parts = []
            for i, p in enumerate(s["paras"]):
                pv = vis.get(f"{s['id']}:p{i}")
                tag = f"[p{i} {pv[0]}..{'' if pv[1] is None else pv[1]}]" if pv else ""
                sz = f"{p.get('sz', '')}pt" if p.get("sz") else ""
                parts.append(f"{tag}{'  ' * p['lvl']}{p['text'][:90]!r} {sz}")
            content = " / ".join(parts)
        elif s.get("file"):
            content = f"img {s['file']} crop={s.get('crop')} px={s.get('file_px')}"
        elif s.get("video_file"):
            content = f"video {s['video_file']}"
        extra = []
        for k in ("geom", "fill", "line", "shadow", "alpha", "rot", "placeholder"):
            if k in s:
                extra.append(f"{k}={s[k]}")
        lines.append(f"{s['id']} | {s['kind']} | {box} | {s['groups']} | {vr} | {content} {' '.join(extra)}")
    lines.append("")
    lines.append("## clicks")
    for st in spec["clicks"]:
        effs = ", ".join(
            f"{e['class']}#{e['spid']}{'p' + str(e['paras']) if 'paras' in e else ''}({e['node']},{e['preset']})"
            for e in st["effects"]
        )
        lines.append(f"click {st['click']}: {effs}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slides", type=int, nargs="*", help="presented slide numbers (1-based, hidden skipped)")
    args = ap.parse_args(argv)
    pkg = Package.open(PPTX)
    presented = [p for p in pkg.order if p not in pkg.hidden]
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    index = []
    for n, part in enumerate(presented, 1):
        if args.slides and n not in args.slides:
            continue
        spec = slide_spec(pkg, part, n)
        (SPEC_DIR / f"slide-{n:02d}.json").write_text(json.dumps(spec, indent=1))
        (SPEC_DIR / f"slide-{n:02d}.md").write_text(summary_md(spec))
        index.append({"number": n, "part": part, "n_clicks": spec["visibility"]["n_clicks"]})
        print(f"slide {n:2d} {part:24s} clicks={spec['visibility']['n_clicks']:2d} shapes={len(spec['shapes'])}")
    if not args.slides:
        (SPEC_DIR / "index.json").write_text(json.dumps({"presented": index, "hidden": sorted(pkg.hidden)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
