# Porting a slide from jobtalk_allostery.pptx to Beamer

The deck keeps the **Metropolis** theme (fonts, colours, bullets, frame title
bar) and **native LaTeX math**. What must match the PowerPoint is
(1) **where** every bullet block, figure and group box sits and how big it is,
with figures at their true aspect ratio, and (2) **the reveal order**: which
object appears, disappears or changes on which click.

`slides/slide-02.tex` (About Me) is the worked example; read it first.

## Inputs (numbered by *presented* slide; the pptx hides slides 4, 5, 10)

| file | what |
|---|---|
| `reference/spec/slide-NN.md` | every shape: id, kind, box `x0 y0 x1 y1` as page fractions, group ids, visible range (`first..last` click), text with pptx point size, image file; then the click script |
| `reference/spec/slide-NN.json` | same, full detail (runs with bold/italic/superscript, colours) |
| `reference/clicks/slide-NN-click-KK.png` | the PowerPoint render of every click state (KK = 0 is before any click) |
| `reference/full/s-NN.png` | final state of each presented slide |
| `figures/pptx/sNN_<id>.png/.jpg` | the shape's picture, PowerPoint crop already applied |
| `figures/pptx/sNN_<id>.pdf` | shapes that were EMF in the pptx: these are **LaTeX-rendered equations** (or, for `s10_7`, the TPS schematic). Re-typeset equations natively; use the PDF only to read off the exact math |
| `figures/pptx/sNN_<id>_video.mp4` | embedded videos (the picture `sNN_<id>.png` of the same shape is its poster frame) |

## Conventions

* One frame per presented slide in `slides/slide-NN.tex`:
  `\begin{frame}[t]{<pptx title text>} ... \end{frame}`. The pptx title shape
  becomes the Metropolis frame title; do not place it again.
* **Overlay n = PowerPoint click n-1.** A shape entering on click 3 is `<4->`;
  one visible from click 2 until it exits on click 5 is `<3-5>`. The number of
  pages must equal clicks + 1 (the build checks this).
* Placement macros (`theme/preamble.tex`), coordinates are page fractions
  straight from the spec box:
  * `\Pbox<ov>{x0}{y0}{x1}{y1}[l|c|r]{text}` — text/bullets in the pptx box.
  * `\Pimg<ov>{x0}{y0}{x1}{y1}[graphicx keys]{file}` — picture fitted inside the
    box, aspect kept (never stretched), centred.
  * `\Prect<ov>{x0}{y0}{x1}{y1}[tikz style]` — group box; default style
    `pptgroup` (rounded, Metropolis dark teal). `pptcallout` = white takeaway
    box with shadow.
  * `\Pdraw<ov>{tikz}` — TikZ with (0,0) top-left and (1,1) bottom-right of the
    page (arrows, L-shaped group outlines, bars, highlight boxes).
  * `\Pfade<ov>[opacity]` — white wash over the slide (the pptx fades a
    finished slide under a takeaway callout; see the pattern below).
  * `\pptpt{<pptx pt>}` — font size matching the pptx size at this page scale
    (use the sizes in the spec); `\Pref` for 10 pt footnote references;
    `\me` for the bold **Hasyim** in references.
* The Metropolis title bar ends at about y = 0.105. PowerPoint content that sits
  in y < 0.13 (right under the pptx title) moves just below 0.105; everything
  else keeps its pptx box. If the Metropolis font makes a text box overflow,
  shrink `\pptpt` slightly or widen the box within the free space, but keep the
  box's anchor and the layout.
* Text stays Metropolis-styled: bullets are `itemize` inside a `\Pbox`,
  bold/italic/colour runs as in the pptx. Paragraph-level reveals
  (`[p0 3..]` in the spec) become `\item<4->` (or `\onslide<4->` for plain
  paragraphs) inside the same box, so hidden lines keep their space as in
  PowerPoint.
* **Math is native LaTeX.** Anything that is an equation in the pptx
  (EMF-derived PDFs, small pictures of formulas, runs in a math font) is
  typeset with `$...$`/`\[...\]`, sized with `\pptpt`, at the same place.
  Keep plots, diagrams and molecular renders as images.
* References / footnotes: `\Pref` text at the pptx position, revealed on the
  click where the pptx reveals it (usually with the item that cites it).
* Exit effects: give the object a closed range (`<2-4>`). Emphasis effects
  (colour change, grow, dim) use `\alert<n>`, `\only`/`\alt`, or a `\Pdraw`
  highlight, whichever reproduces what the click state PNGs show.
* Takeaway-callout pattern (a slide that repeats the previous one faded, with a
  boxed message): repeat the placements unconditionally, then
  `\Pfade` and a `\Prect[pptcallout]` + `\Pbox[c]` with the message.
* Videos: `\includemedia[width=..,height=..,activate=pageopen/onclick,...]{\includegraphics[...]{poster}}{figures/pptx/sNN_<id>_video.mp4}`
  (media9, already loaded) at the pptx box. Animated GIFs: use the exported
  first frame (static).
* Do not edit `theme/preamble.tex`, `presentation.tex` or other slides' files.
  A helper only one slide needs goes in that slide's file.

## Loop

```bash
cd talks/jobtalk_allostery
/scratch/mh7373/tps-cofolding/.pixi/envs/default/bin/python tools/build.py --slides NN
```

Then read `build/compare-NN.png`: left = PowerPoint click state, right = the
Beamer page for the same step, one row per click. Iterate until every row
matches in placement, size, aspect and what is visible. For a closer look,
render one page: `/scratch/mh7373/.pixi/envs/texlive-core/bin/pdftoppm -r 150 -png -f K -l K build/slide-NN.pdf /tmp/.../x`.

## Notes on the port (2026-09-29)

* The pptx hides slides 4, 5 and 10; the deck is the 26 presented slides (155
  click states = 155 pages). `reference/spec/index.json` lists both.
* The pptx's EMF pictures are PowerPoint-for-Mac wrappers around the original
  PDF (in an EMF comment record). `tools/pptx_spec.py` exports the EMF; the
  PDFs were recovered from them into `figures/pptx/sNN_<id>.pdf`. All but
  `s10_7` (TPS schematic) are LaTeX-rendered equations and are retyped natively.
  LibreOffice cannot draw these EMFs, so the reference click PNGs show them
  blank — the Beamer pages show what PowerPoint shows.
* Videos (slides 6, 10): the poster frame links to the mp4 with `\href`.
  Present with pdfpc to play them in place; other viewers open the system player.
* Tools: `tools/pptx_spec.py` (spec + cropped figures), `tools/render_click_states.py`
  (reference PNGs via the LibreOffice AppImage in /scratch/mh7373/tools/libreoffice,
  CMU fonts in ~/.local/share/fonts), `tools/build.py` (tectonic build + compare).
* The previous port (per-section folders 02-… to 18-…, old figures) is no longer
  built; a full copy of the old tree is in `../_backup_jobtalk_allostery_20260929/`.
