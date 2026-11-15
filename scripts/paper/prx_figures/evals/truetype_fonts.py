#!/usr/bin/env python3
"""Re-embed CFF-flavoured fonts that a PDF declares as TrueType.

matplotlib (pdf.fonttype 42) embeds CMU Serif, an OpenType font with CFF outlines, as a FontFile2 under a
CIDFontType2 declaration. PDFium and Poppler cope, but pdf.js, the viewer of Overleaf and most browsers, maps the
glyphs wrongly, so legends and tick labels show as stray letters. This script converts each such font program to
TrueType (quadratic) outlines with the same glyph order, so the CIDToGIDMap and the content streams stay valid.

Usage: python truetype_fonts.py figures/fig_cell_tradeoff.pdf [more.pdf ...]
"""
import io, sys
from pathlib import Path
import pymupdf as pdf
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen


def cff_to_truetype(data):
    """TrueType bytes with the glyph order of the CFF-flavoured OpenType font `data`."""
    font = TTFont(io.BytesIO(data))
    order = font.getGlyphOrder(); glyphs = font.getGlyphSet()
    font['loca'] = newTable('loca'); font['glyf'] = glyf = newTable('glyf')
    glyf.glyphOrder = order; glyf.glyphs = {}
    for name in order:
        pen = TTGlyphPen(glyphs)
        glyphs[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyf[name] = pen.glyph()
    for tag in ('CFF ', 'VORG'):
        if tag in font: del font[tag]
    glyf.compile(font)
    # Left side bearings follow the new outlines.
    for name in order:
        g = glyf[name]; width, _ = font['hmtx'][name]
        font['hmtx'][name] = (width, getattr(g, 'xMin', 0))
    font['maxp'] = maxp = newTable('maxp')
    maxp.tableVersion = 0x00010000
    for key in ('maxZones',): setattr(maxp, key, 1)
    for key in ('maxTwilightPoints', 'maxStorage', 'maxFunctionDefs', 'maxInstructionDefs',
                'maxStackElements', 'maxSizeOfInstructions', 'maxComponentElements'):
        setattr(maxp, key, 0)
    if 'post' in font:
        post = font['post']; post.formatType = 3.0; post.extraNames = []; post.mapping = {}
    font.sfntVersion = '\x00\x01\x00\x00'
    out = io.BytesIO(); font.save(out)
    return out.getvalue()


def fix(path):
    """Convert every CFF FontFile2 in `path` in place; return the converted font names."""
    doc = pdf.open(path); fixed = []
    for x in range(1, doc.xref_length()):
        kind, ref = doc.xref_get_key(x, 'FontFile2')
        if kind != 'xref': continue
        stream = int(ref.split()[0]); data = doc.xref_stream(stream)
        if data[:4] != b'OTTO': continue
        ttf = cff_to_truetype(data)
        doc.update_stream(stream, ttf); doc.xref_set_key(stream, 'Length1', str(len(ttf)))
        fixed.append(doc.xref_get_key(x, 'FontName')[1])
    if fixed:
        tmp = Path(path).with_suffix('.tmp.pdf')
        doc.save(tmp, garbage=3, deflate=True); doc.close(); tmp.replace(path)
    else:
        doc.close()
    return fixed


if __name__ == '__main__':
    for p in sys.argv[1:]:
        print(p, fix(p))
