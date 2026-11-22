# perfect_viz

The ubiquitin ribbon render used for the four-step TPS schematic: flat green / gold / blue colour
regions, soft shading on the ribbons, and a thin ink outline, drawn by open-source PyMOL with
transparent PNG output.

    python render_tps_ubiquitin.py

Needs open-source PyMOL and either Pillow or PyMuPDF (the latter only for the final crop).
It writes `ubiquitin_current.png`, `ubiquitin_proposal_overlay.png`, `ubiquitin_proposal.png`
and `ubiquitin_provenance.json` next to the script.

## What it draws

- `1D3Z.pdb`: the ubiquitin NMR ensemble (RCSB 1D3Z, 10 models), kept so the script runs offline.
- Models 1 ("current") and 7 ("proposal"), fitted on the C-alpha atoms of residues 1-70, one camera
  for every image. Experimental conformers used as a schematic; they are not samples from a TPS or
  Boltz-2 run, and no coordinates are deformed or interpolated.
- Regions: residues 23-34 gold (the helix), 12-17 blue (a strand), the rest green. The colours
  mark structure, not TPS states.
- The look comes from these PyMOL settings: `ambient 0.55`, `direct 0.45`, `specular 0.12`,
  `ray_trace_mode 1` (outline), `ray_trace_gain 0.08`, `cartoon_fancy_helices 1`,
  `cartoon_smooth_loops 1`, `cartoon_discrete_colors 1`, `cartoon_loop_radius 0.23`,
  `cartoon_oval_length 1.1`, `cartoon_rect_length 1.5`, orthoscopic, no depth cue, no shadows.

## Origin

Copied from `muhammadhasyim/tps-cofolding-presentation` (`tools/render_tps_ubiquitin.py` and
`figures/intro/tps/1D3Z.pdb`). Changes: the output folder is this folder, and the crop falls back
to PyMuPDF when Pillow is missing. The re-render is visually identical to the original images.
