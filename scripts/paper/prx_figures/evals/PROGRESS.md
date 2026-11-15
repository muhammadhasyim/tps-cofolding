# Progress & Final Report: Evaluation Figures (`fig_cell_eval_equilibrium.pdf` and `fig_cell_eval_rnp.pdf`)

## Deliverables
- `/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/evals/out/fig_cell_eval_equilibrium.pdf` (`486.0 x 147.6 pt`, `6.75 x 2.05 in`)
- `/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/evals/out/fig_cell_eval_rnp.pdf` (`486.0 x 364.0 pt`, `6.75 x 5.06 in`)
- 230 dpi PyMuPDF renders in `/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/evals/png/`:
  - `final_fig_cell_eval_equilibrium.png`
  - `final_fig_cell_eval_rnp.png`

---

## Each Clash / Issue and Its Fix

### 1. Equilibrium Statistics (`fig_cell_eval_equilibrium.pdf`)
Edited files: `scripts/paper/equilibrium_figure.py`, `scripts/paper/equilibrium_amaro.py`, `scripts/paper/equilibrium_ledger.py` (preserving prior uncommitted edits in `equilibrium_ledger.py`).

1. **Panel A legend crossing the `"target (theory, 3 Å mode)"` curve** (`text/line` on `[measured, MAP2K1–FZC]`, `[target (theory, 3 Å mode)]`, `[theory, 0.1 Å mode]`):
   - **Cause**: The 4-line legend inside Panel A (`loc="upper left"`) extended horizontally across the diagonal `"target (theory, 3 Å mode)"` curve.
   - **Fix**: In `scripts/paper/equilibrium_figure.py`, increased figure height slightly from `1.95 in` to `2.05 in` (panel height `1.42 in`), extended `ax_a.set_ylim(0.98, 1.25)` while keeping `yticks([1.00, 1.05, 1.10, 1.15, 1.20])`, and anchored the legend at `bbox_to_anchor=(0.02, 1.12)` with compact spacing (`fontsize=FS["legend"] - 0.3, handlelength=1.25, handletextpad=0.3, labelspacing=0.16`) so it sits cleanly above the diagonal curve and to the right of the left y-axis spine.
2. **Panel B `"AMARO training 320–450 K"` crossed by the dashed vertical training-range boundary lines** (`text/line: [AMARO training 320–450 K] crossed by Line2D at (220,49) pt`):
   - **Cause**: The `320–450 K` band was `27.5 pt` wide in display coordinates while the 3-line label `"AMARO\ntraining\n320–450 K"` at `FS["legend"]` (`7.0 pt`) was `~30 pt` wide, overhanging both `axvline(320)` and `axvline(450)`.
   - **Fix**: In `scripts/paper/equilibrium_amaro.py`, tightened `xlim` from `(105.0, 465.0)` to `(115.0, 462.0)` and reduced the in-band text size to `FS["legend"] - 0.8` (`6.2 pt`); in `scripts/paper/equilibrium_figure.py`, widened Panel B slightly from `1.06 in` to `1.12 in`. The label now fits completely inside the `320–450 K` shaded band with `> 2 pt` clearance from both dashed lines.
3. **Panel C legend `"experiment"` overlapping bold panel letter `"C"`** (`text/text overlap: [experiment] x [C] at (269,3) pt`):
   - **Cause**: After `"model: draws in the region"` was changed to the wider `"model: chance of the region"`, the 3-column legend anchored at `loc="lower right"` extended left over the panel letter `C`.
   - **Fix**: In `scripts/paper/equilibrium_ledger.py`, tightened `handletextpad=0.18` and `columnspacing=0.6` with `bbox_to_anchor=(1.01, 1.01)`, shifting the left edge of the legend well to the right of `C`.
4. **Panel C `"no second state"` crossed by the horizontal row guide line** (`text/line: [no second state] crossed by Line2D at (432,48) pt`):
   - **Cause**: `"no second state"` was drawn at `y` with `va="center"` directly on top of `ax.axhline(y)`.
   - **Fix**: Placed `"no second state"` above the guide line (`y + 0.16, va="bottom", ha="right"` at `x = 13.9`), consistent with the other purple state labels.
5. **Panel C state and region labels crowding/overlapping markers, arrows, and axis edges** (`"frayed hairpin"`, `"0.0025% leave the hairpin basin"`, `"DFG-out basin"`, `"closed switch"`):
   - **Cause**:
     - On `chignolin unfolded`, `right = v2 >= 11` placed `"frayed hairpin"` (`ha="right"` at `11.8`) directly over the ochre square (`10.6`) and arrow (`10.6 -> 11.7`), while `"0.0025% leave the hairpin basin"` (`ha="center"` at `10.6`) ran under the purple diamond (`12.1`) and overflowed the right edge of the axis (`14.2`).
     - On `p38α DFG-out`, the ochre square (`8.85`) and arrow (`8.85 -> 9.95`) collided directly with the purple diamond (`9.22`) at the same `y = 1`.
     - Labels at `y + 0.14` / `y - 0.17` were within `0.2–1.1 pt` of markers and arrowheads.
   - **Fix**: In `scripts/paper/equilibrium_ledger.py`:
     - Increased vertical clearance of labels (`y_own + 0.17` above and `y_reg - 0.19` below, with `H = 2.05 in`).
     - On crowded rows (`abs(v2 - v) < 1.5`, i.e., `p38α DFG-out`), vertically separated the region square+arrow (`y - 0.11`) and own-state diamond (`y + 0.11`), placing `"DFG-out basin"` to the upper right (`v2 + 0.45, y_own + 0.13, ha="left"`) and `"0.014% within 12 Å"` aligned under the ochre square/arrow (`v - 0.15, ha="left"`).
     - On `chignolin unfolded`, right-aligned `"0.0025% leave the hairpin basin"` at `v + 1.0 = 11.6` under the ochre square/arrow and right-aligned `"frayed hairpin"` at `14.1` over the purple diamond (`12.1`), with `xlim(-0.4, 14.4)`.
     - Centered `"closed switch"` over the `EF-Tu·GDP` purple diamond (`v2 = 6.39`) so it has generous horizontal and vertical separation from `"0.014% within 12 Å"` above it.
6. **TrueType font conversion**:
   - In `scripts/paper/equilibrium_figure.py`, called `truetype_fonts.fix(path)` after saving so embedded `CMU Serif` CFF `FontFile2` streams are converted to TrueType outlines.

---

### 2. Runs N' Poses Evaluation Rows (`fig_cell_eval_rnp.pdf`)
Edited files: `WORK/eval_rnp.py`, `WORK/rnp_inset_marks.py`.

1. **Column heading `"Free-energy surface"` -> `"Landscape"`**:
   - **Fix**: Changed the left column heading in `WORK/eval_rnp.py` from `'Free-energy surface'` to `'Landscape'`.
2. **Profile column y-labels `$-\ln p$` (upper) and `$E_{\rm LJ}$ (kcal/mol)` (lower) overlapping** (`text/text overlap: [$-\ln p$] x [$E_{\rm LJ}$ (kcal/mol)] at (164,42) pt`):
   - **Cause**: Single-line `$E_{\rm LJ}$ (kcal/mol)` was `~53 pt` tall beside a `30 pt` tall lower axis, extending `12 pt` above the lower axis into the upper `$-\ln p$` label.
   - **Fix**: Formatted the lower y-label as a two-line stack `r'\shortstack{$E_{\rm LJ}$\\[-1pt](kcal/mol)}'` (`fontsize=8`, `labelpad=8 if t == TARGETS[0] else 2`) and increased the vertical gap between the upper and lower profile axes to `10 pt` (`ROW = 114 pt`). Its vertical extent now matches the `30 pt` lower axis height with `> 12 pt` separation from `$-\ln p$` in all rows.
3. **Profile double-dagger markers (`\ddagger_{12}`, `\ddagger_{13}`) touching `$1\to2$` / `$1\to3$` and the profile curves** (`text/text overlap: [$\ddagger_{13}$] x [$1\to3$] at (239,150) pt`):
   - **Cause**: In `8C3U–T9C`, `\ddagger_{13}` sits at the global peak (`s = 41.2`), directly beneath the branch header `$1\to3$` (`s = 40.9`), and `va='center'` with `t_off = 0.35` let the bottom of `\ddagger_{12}` and `\ddagger_{13}` touch the black profile curves.
   - **Fix**: Anchored transition-state marks in `profiles()` with `va='bottom'` at `v_interp + 0.30` (`0.25` for `8CJG–UV3`), adjusted `prof.set_ylim`, and placed `$1\to2$` and `$1\to3$` at `np.nanmax(v) + 2.95` (`va='bottom'`), giving clear space both above the profile curve and below `$1\to2$` / `$1\to3$`.
4. **Landscape `8C3U–T9C` (`Row B`) state `1` and `\ddagger_{12}` too close** (`text/text too close: [1] x [$\ddagger_{12}$] at (109,181) pt`):
   - **Cause**: `S1` `(0.327, 24.47)` and `T1-2-0` `(0.317, 22.55)` were only `9.0 pt` apart center-to-center (`~0.5 pt` between boxes).
   - **Fix**: Nudged `S1` by `(+0.006, +0.55)` and `T1-2-0` by `(-0.006, -0.35)` along the string in `8C3U–T9C`, yielding `> 2.5 pt` clear separation while remaining on the string.
5. **Structure insets: right-edge clipping (`[Asn36]`, `[Gln508]`), `[Phe77]` x `[no path]` overlap, and residue labels / leader lines crossing rotation arcs (`26°`, `114°`, `89°`) and contact lines**:
   - **Cause**:
     - `IX + IW + 22 + IW = 300 + 84 + 22 + 84 = 490 pt > 486 pt`, pushing the right inset `4 pt` past the page boundary and clipping `[Asn36]` and `[Gln508]`.
     - Using `ax.annotate(name, xy=xy, xytext=..., arrowprops=...)` caused Matplotlib's `Annotation.get_window_extent()` to include the entire diagonal leader line in the text bounding box, and hardcoded `(0.02, 0.86)` / `(0.98, 0.15)` placed `Val505` on the left of `89°` while its anchor was on the right (so its leader line cut straight through `89°`), placed `Phe77` into `no path`, and placed `114°` onto `Met148`'s anchor/leader line.
   - **Fix**:
     - Adjusted inset geometry to `IX, IW, IH = 290, 82, 62` with `IGAP = 26`, so the second inset ends at `480 pt` (`6 pt` inside the `486 pt` page width) and the inter-inset arrow has a `26 pt` channel.
     - Separated each residue label into an `ax.text` artist and an explicit `ax.plot` leader segment stopping outside the text box (`RES_LAYOUT` in `WORK/eval_rnp.py`), placing `Val505` at top-right `(0.96, 0.88)` in `8CJG–UV3` State 2 (clear of `89°`) and positioning all residue labels in open space clear of protein sticks and contact lines.
     - Raised `"State ..."` and CIP (`"C10: R"`, `"C10: S"`, `"C02: R"`, `"C02: S"`) headers to `y - 7.5` so `"C10: R"` clears the top green stick in `8C3U–T9C` State 1.
     - In `WORK/rnp_inset_marks.py`, positioned the `114°` arc label at `t2 - 0.56 * dt` and radius `1.44 * r` so it sits cleanly between `line 0` and `Met148`.

---

## Final Checker Output (`scripts.paper.figure_audit`)

```text
{'n_cells': 19, 'hot_shell_range': [1.1148, 1.1285], 'hot_target': 1.1927, 'hot_soft': 1.1927, 'hot_stiff': 1.1071}
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/evals/out/fig_cell_eval_equilibrium.pdf: 0 finding(s)
/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/evals/out/fig_cell_eval_equilibrium.pdf
[figure_audit] /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/evals/out/fig_cell_eval_rnp.pdf: 0 finding(s)
wrote /tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/evals/out/fig_cell_eval_rnp.pdf
```

---

## Unfixed Items
- **None.** Both figures report `0 finding(s)` under `FIG_AUDIT_STRICT=1` and pass zoomed visual inspection at 230 dpi.

---

## Exact Regeneration Commands

From `/scratch/mh7373/tps-cofolding`:

```bash
WORK=/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/7d3975c7-48f0-4a4f-ac6f-409bf0aa4c6f/scratchpad/evals
source /scratch/mh7373/texlive/env.sh
FIG_AUDIT_STRICT=1 PYTHONPATH=src:.:$WORK nice -n 10 .pixi/envs/default/bin/python -m scripts.paper.figure_audit -m scripts.paper.equilibrium_figure --out $WORK/out
FIG_AUDIT_STRICT=1 PYTHONPATH=src:.:$WORK nice -n 10 .pixi/envs/default/bin/python -m scripts.paper.figure_audit $WORK/eval_rnp.py
```
