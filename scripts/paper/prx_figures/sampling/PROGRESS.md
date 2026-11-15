# Progress & Audit Report: Figures 1, 2, and 3 (`fig_framework.pdf`, `fig_cell_sampling.pdf`, `fig_cell_tradeoff.pdf`)

## Summary & Deliverables

All text/text overlaps, near-touching labels (< 1.5 pt), text crossed by lines/curves/contours/errorbars, and clipped labels across Figures 1, 2, and 3 have been resolved and verified both with `scripts.paper.figure_audit` (`0 finding(s)` on every generated PDF) and by visual inspection of 230 dpi PyMuPDF PNG renders.

### Deliverable PDFs (`$WORK/out/`)
- `WORK=/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123`
- `$WORK/out/fig_framework.pdf` — `486.0 x 248.4 pt` (width preserved at `486.0 pt`)
- `$WORK/out/fig_cell_sampling.pdf` — `504.0 x 385.45 pt` (width preserved at `504.0 pt`)
- `$WORK/out/fig_cell_tradeoff.pdf` — `504.0 x 168.0 pt` (width preserved at `504.0 pt`)

### Modified Files (Strict Path Rules Respected)
- `/scratch/mh7373/tps-cofolding/scripts/paper/fig1_realdata.py`
- `$WORK/redraw_sampling.py`
- `$WORK/tradeoff_panel.py`
- `$WORK/toy_diffusion/trace_panels.py`
- `$WORK/toy_diffusion/replica_ladder_plot.py`
- `$WORK/toy_diffusion/tempering_panel.py`

---

## Detailed Clashes and Fixes

### 1. Figure 1 (`fig_framework.pdf` — `scripts/paper/fig1_realdata.py`)

| Panel | Clash / Issue | Fix in `scripts/paper/fig1_realdata.py` |
|---|---|---|
| **A** (`A shooting move`) | `shoot.npz` was archived to cold storage (`shoot.npz.hf-archive.json`), which would cause Panel A to be skipped if only checking `SHOOT_NPZ.exists()`. Also `savefig` lacked explicit `dpi=400`, making embedded PyMOL renders look coarse. | Added fallback in `draw_panel_a` to load `RENDERS / "renders.json"` + `RENDERS / "A_*.png"` and logged `ΔV` values (`-0.3`, `+12.7`) when `SHOOT_NPZ` is archived; set `fig.savefig(out / "fig_framework.pdf", dpi=400)`. |
| **B** (`Path sampling with OPES`, top) | `text/text: [0] <-> [MC round] gap=0.9pt` (`labelpad=-1` on x-axis label). | Increased `"MC round"` x-axis `labelpad` from `-1` to `1.5`. |
| **B** (`Path sampling with OPES`, bottom) | `text/line: [-\ln p+V_t]` and `[deposit V_t]` crossed by free-energy / biased curves (`fv + vv`); `text/text: [16] <-> [pocket RMSD (Å)] gap=0.4pt`. | Placed `"deposit\n$V_t$"` at `(x[i0] - 0.35, 9.5)` in the open compact basin with its upward arrow inside the white space (`y=3.5..18.5`, clear of all curves); placed `r"$-\ln p+V_t$"` above the top curve at `(fv + vv[show[-1]])[a2_] + 2.2` with `ylim=(0, 33)`; increased `"pocket RMSD (Å)"` `labelpad` from `-1` to `1.5`. |
| **C** (`Replica exchange`) | `text/text: [0.8] <-> [119 replicas] gap=1.3pt`; top legend labels `[- i.i.d.]`, `[- replica exch.]`, `[-- OPES only]` crossed the top horizontal axis spine (`gap=0.4pt`). | Moved `"119 replicas"` to `(0.42, 5.65)` with `ylim=(-0.9, 5.8)`; adjusted top legend y-offsets in `ax_h` from `[0.26, 0.26, 0.33]` to `[0.23, 0.23, 0.33]`. Terminology uses `"replica"`, never `"rung"`. |
| **D** (`The trade-off`) | `"Comp. MetaD"` sat on the y-axis label `"exploitation"`; `"OPES MetaD"` and `"OPES Explore"` were near-touching or touching the `r=0.78` trade-off arc. | Adjusted `spots` angles/radii/offsets to `{"iid": (1.45, 0.78, (3, 6)), "opes_metad": (0.85, 0.78, (-4, 1)), "composite_metad": (0.68, 0.70, (-4, -1)), "opes_explore": (0.44, 0.78, (-5, -1)), "composite_explore": (0.25, 0.72, (-5, -1))}` and set `"exploitation"` `labelpad=2.5`. |
| **E** (`Case studies`) | `"C-strand frays"` (Chignolin), `"amine turns 54°"` (MAP2K1–FZC), and `"domain I swings"` (EF-Tu) sat on top of the 2D FES contours; `"‡"` saddle marker was crossed by the minimum-energy path curve. | Expanded bottom `ylim` margin (`CASE_LIMITS["chignolin"] = ((4.0, 8.4), (-0.2, 9.0))`, `my_lo = (0.46 if t == "cryptic" else 0.36) * (max(ally) - min(ally))`) and placed all three motion labels at `y = 0.03` in clean white bands below the contour clouds; added a tight white `bbox` behind `"‡"` so the path line does not cross the glyph. |
| **F** (`Against experiment and training data`) | In `"distance to the training set"`, `"compact (GTP)"` touched the vertical error bar of `"open (GDP)"` (`gap=1.1pt`) and `"half-open (new)"` touched its horizontal error bar. In `"minor-state free energy"`, `"agreement"` was crossed by the `y=x` dashed line and `"Src SH2"` / `"p38α DFG"` touched markers. | Adjusted `short` offsets to `{"EF-Tu compact": ("compact\n(GTP)", DOM_REST, (5, 1.5)), "EF-Tu half-open": ("half-open\n(new)", ptp.ARROW, (-3, -11)), "EF-Tu open": ("open (GDP)", "#5b2a86", (4, -7))}`; moved `"agreement"` below the `y=x` line to `(6.9, 4.4)`; updated `Src SH2` offset to `(2, -9), "left"` and `p38α DFG` offset to `(3, -6), "left"`. |

---

### 2. Figure 2 (`fig_cell_sampling.pdf` — `$WORK/redraw_sampling.py` & `$WORK/toy_diffusion/*`)

| Panel | Clash / Issue | Fix in `$WORK/` |
|---|---|---|
| **B & C** (`Accepted paths` & `0 -> 131072`) | Top round legend `t  1089  1100  1108` (and its markers) overlapped the `"Accepted paths"` title (`gap=0.1pt`), and `0 -> 131072` overlapped `"Accepted paths"` (`overlap 1.2x6.0pt`). | In `$WORK/toy_diffusion/trace_panels.py`: reduced `axp`/`axv` height from `.32` to `.305`, set `pad=3.5` on `"Accepted paths"` and `V=0` / `0 -> 131072`, moved the `t 1089 1100 1108` legend up to `y = .972`, and right-aligned `0 -> 131072` (`loc='right', fontsize=6`). |
| **C** (`Terminal samples`) | `"82 barrier samples"` extended across the broken-axis gap between `axe` (`0..2047`) and `axl` (`98304..131071`). | In `$WORK/toy_diffusion/trace_panels.py` line 132: changed `axe.text(.03,.97,...,fontsize=6)` to `axe.text(.02,.97,...,fontsize=5.0)` so `"82 barrier samples"` fits cleanly inside the early-window axis `axe`. |
| **E** (`Base: OPES + exchange`) | When `draw_ladder` was called for `output_name == 'replica_row'` (`width=2.31`), unused ladder/assignment axes caused overlaps during `figure_audit`. | In `$WORK/toy_diffusion/replica_ladder_plot.py`: skipped creating the unused right-hand ladder/assignment axes when `output_name == 'replica_row'`, and adjusted narrow row width to `2.31` in `$WORK/redraw_sampling.py` so the composite row width stays `<= 504.0 pt`. |
| **F** (`Replica assignments`) | Column headings `\gamma_i` and `T_{\rm harm}/T_{\rm harm,0}` overlapped top y-tick labels `0.211` (`gap=1.1pt`) and `4.00` (`overlap 6.3x0.2pt`). | In `$WORK/toy_diffusion/replica_ladder_plot.py`: moved `\gamma_i` to `(-0.08, 1.07)` (`va='bottom'`) and `T_{\rm harm}/T_{\rm harm,0}` to `(1.16, 1.07)` (`ha='right', va='bottom'`), adjusted `draw_assignment_panel` rect to `(.17, .24, .6, .53)` with `titlepad=20` (and `titlepad=22` in `draw_ladder`). |
| **Supplement / Meta** (`fig_toy_temper_paths.pdf`) | In `tempering_panel.py`, `(-2.0, x_j)` and `(-5, \Delta x_j)` overlapped (`gap=0.3pt` / `0.9pt`). | In `$WORK/toy_diffusion/tempering_panel.py`: widened gap between `ax` (`[.10,.22,.43,.66]`) and `axd` (`[.63,.22,.33,.66]`), set `labelpad=2`, and aligned outer x-tick labels (`ha='left'` / `ha='right'`). |

---

### 3. Figure 3 (`fig_cell_tradeoff.pdf` — `$WORK/tradeoff_panel.py` & `$WORK/redraw_sampling.py`)

| Panel | Clash / Issue | Fix in `$WORK/tradeoff_panel.py` |
|---|---|---|
| **A** (`exploration`) | `\propto (\ln N)^{d_s/2}` touched the green i.i.d. curve/IQR band and crossed the vertical dashed budget line at `N = 10^3`. | Added `draw_statistics_strip(out_pdf)` in `$WORK/tradeoff_panel.py` (called by `statistics_relettered()` in `$WORK/redraw_sampling.py`) and placed `r"$\boldsymbol{\propto(\ln N)^{d_s/2}}$"` at `(780.0, 0.088)` (`ha="right", va="top"`), cleanly below the green i.i.d. band and left of the `N = 10^3` dashed line. |
| **B** (`exploitation`) | `\propto N^{-1/2}` sat close to the lower IQR shading and dashed scaling guide. | Placed `r"$\boldsymbol{\propto N^{-1/2}}$"` at `(8.0, 0.022)` (`ha="left", va="top"`) in the open lower-left region well below all curves and IQR bands. |
| **C** (`trade-off`) | `"better"` and its arrow were crossed by contour lines (`QuadContourSet`) and by the horizontal dashed Pareto staircase segment (`text/line: [better] crossed by Line2D at (397,51) pt`). | Moved `"better"` annotation to `xy=(0.47, 0.96), xytext=(0.36, 0.84)` (`xycoords="axes fraction"`), placing both the label and its arrow in the open white bay between the green (i.i.d.) and purple (OPES MetaD) contour clouds and above the horizontal dashed Pareto front line. |

---

## Final `figure_audit` Output

### Figure 1 (`scripts/paper/fig1_realdata.py`)
```text
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_framework.pdf: 0 finding(s)
wrote /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_framework.pdf
```

### Figures 2 & 3 (`$WORK/redraw_sampling.py`)
```text
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_toy_algorithm_tps.pdf: 0 finding(s)
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_toy_algorithm_opes.pdf: 0 finding(s)
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_toy_algorithm_replica_comparison.pdf: 0 finding(s)
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_toy_replica_terminal.pdf: 0 finding(s)
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_toy_trace_tps.pdf: 0 finding(s)
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_toy_trace_opes.pdf: 0 finding(s)
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_toy_trajectory.pdf: 0 finding(s)
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_toy_replica_terminal_row.pdf: 0 finding(s)
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_toy_replica_assignments_row.pdf: 0 finding(s)
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/meta/fig_toy_temper_paths.pdf: 0 finding(s)
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_cell_sampling_statistics.pdf: 0 finding(s)
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123/out/fig_cell_sampling_tradeoff.pdf: 0 finding(s)
```

---

## Anything Left Unfixed and Why

- **Nothing left unfixed**: every single finding reported by `figure_audit` (0 findings remaining across all 13 PDFs) and every contour/curve/errorbar/spine overlap observed in the 230 dpi PyMuPDF PNG renders has been fixed.

---

## Exact Regeneration Commands

Run from `/scratch/mh7373/tps-cofolding`:

```bash
source /scratch/mh7373/texlive/env.sh
WORK=/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123

# 1. Regenerate and audit Figure 1 (writes $WORK/out/fig_framework.pdf)
PYTHONPATH=src:. nice -n 10 .pixi/envs/default/bin/python \
  -m scripts.paper.figure_audit scripts/paper/fig1_realdata.py \
  --out "$WORK/out"

# 2. Regenerate and audit Figures 2 and 3 (writes $WORK/out/fig_cell_sampling.pdf and $WORK/out/fig_cell_tradeoff.pdf)
PYTHONPATH="src:.:$WORK" nice -n 10 .pixi/envs/default/bin/python \
  -m scripts.paper.figure_audit "$WORK/redraw_sampling.py" \
  --data "$WORK/toy-example"

# 3. Render 230 dpi PNGs for visual inspection
PYTHONPATH=src:. nice -n 10 .pixi/envs/default/bin/python -c '
import fitz
from pathlib import Path
work = Path("/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/fig123")
for name in ["fig_framework", "fig_cell_sampling", "fig_cell_tradeoff"]:
    doc = fitz.open(work / "out" / f"{name}.pdf")
    doc[0].get_pixmap(dpi=230).save(work / "png" / f"fixed_{name}.png")
'
```
