#!/usr/bin/env python3
"""Redraw Figure 2's toy panels from saved paths, and Figure 3 from the preserved Boltz-2 comparison.

Run with the toy environment. No simulation, statistics or event selection changes.
Figure 2 is drawn at its printed width (486 bp = 6.75 in) with every label at the caption's size or larger: A is
the pCN schematic (fig_pcn_move.tex) beside the terminal-state trajectory of B's TPS walker
(toy_diffusion/trajectory_panel.py); B and C share the second row; D (fig_temper_move.tex) stands beside E over F.
The two TikZ sources are read from --schematics. The comparison strip
originates from upstream cell_sampling.py at 1cc53cc; its baked D-F letters are
redacted and relettered A-C, and its trade-off panel is redrawn from its own markers
with limits that hold every cloud (tradeoff_panel.py). It is written as
figures/fig_cell_tradeoff.pdf, the figure that opens the Results.
"""
from pathlib import Path
import sys,json,hashlib,argparse,shutil,subprocess,tempfile
import numpy as np
import pymupdf as pdf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from matplotlib.backend_bases import RendererBase as _RB
_orig_dtap = _RB._draw_text_as_path
def _dtap(self, gc, x, y, s, prop, angle, ismath, mtext=None):
    return _orig_dtap(self, gc, x, y, s, prop, angle, ismath, mtext)
_RB._draw_text_as_path = _dtap
from matplotlib import _type1font
_subset = _type1font.Type1Font.subset
def _subset_keeping_code0(self, characters, name_prefix):
    characters = frozenset(characters)
    if 0 in characters and self.prop['Encoding'].get(0, '.notdef') != '.notdef':
        return self
    return _subset(self, characters, name_prefix)
_type1font.Type1Font.subset = _subset_keeping_code0
ROOT=Path(__file__).resolve().parent
PAPER_ROOT=Path('/scratch/mh7373/tps-cofolding/third_party/boltz-tps-paper')
sys.path.insert(0,str(ROOT/'toy_diffusion'))
sys.path.insert(0,str(ROOT))
sys.path.insert(1,str(ROOT.parent/'evals'))  # truetype_fonts
from plots import setup,save
from trace_panels import draw_trace_panels
from replica_ladder_plot import draw_ladder,draw_assignment_panel,draw_base_row
import trajectory_panel
import tempering_panel
import tradeoff_panel
import truetype_fonts
F=ROOT/'out';DATA=ROOT/'toy-example';META=ROOT/'meta';SCHEMATICS=ROOT/'schematics'

# Figure 2 is printed at \textwidth (6.75 in = 486 bp) and every panel is drawn at its printed size, so the sizes below
# are the printed sizes: no label is smaller than the \small caption (9 pt).
WIDTH=486
# Printed sizes (TeX pt; 1 pt = 0.996 bp): ticks 9.1, labels, annotations and the TikZ text 9.5, panel letters 10.5 bold; only sub- and
# superscripts are smaller. The figure is at most half the 9 in text height.
FONTS=dict(tick=9.1,xlabel=9.5,ylabel=9.5,ylabel_k=9.5,title=9.5,legend=9.5,small_title=9.5,bias_title=9.5,v_title=9.5,annot=9.5)
LETTER=10.5
# Three columns (x, width) and two rows: A | B | C over D | E | F. B and C share the y axis, so C has no y labels.
COLS=[(0,168),(170,162),(332,154)];ROW2=166
# Rectangles are (x, y, width, height) in points from each panel's top-left corner. Rounds of the long runs are shown
# in units of 1024 (window ends 0, 2 | 96, 128 and 0, 2 | 24, 32).
TRAJECTORY=dict(size=(168,70),fonts=FONTS,trajectory=(27,3,139,28),shoot=(27,34,139,9),yticks=[-2,2],titles=False,
                xticks=[1080,1100,1120],k_label_flat=True)
TRACE=dict(size=(162,160),fonts=FONTS,legend=(14,6,40),paths=(27,14,95,44),bias=(126,14,32,44),
           early=(27,86,49,48),late=(86,86,34,48),visits=(126,86,32,48),xlabel_y=156,headroom=3.,xunit=1024,
           round_label=r'Round $t/1024$',shared_y=('opes',),
           per_name={'opes':dict(size=(154,160),paths=(8,14,98,44),bias=(112,14,32,44),early=(8,86,54,48),
                                 late=(72,86,34,48),visits=(112,86,32,48))})
# E and F at the size of B and C: E in their format (paths and bias over the terminal samples, four marked rounds),
# F (replica assignments) over the full height of their axes.
BASE_ROW=dict(size=(162,160),fonts=FONTS,legend=(14,6,6),paths=(27,14,95,44),bias=(126,14,32,44),
              early=(27,86,49,48),late=(86,86,34,48),visits=(126,86,32,48),xlabel_y=156,headroom=3.,yticks=[-2,2],
              xunit=1024,titles=False,round_label=r'Round $t/1024$')
ASSIGNMENTS=dict(size=(154,160),fonts=FONTS,axes=(36,14,92,120),titlepad=5,titles=False,xunit=1024)
# Breathing room: every rectangle above is stretched KX wide and KY tall with the fonts unchanged, so printed at
# \textwidth every font shrinks by 1/KX (ticks 8.3 pt, labels 8.6 pt) and the figure prints KY/KX taller (about 5.2 in).
KX,KY=1.10,1.258
def _stretch(lay):
    out=dict(lay)
    for k,v in lay.items():
        if k in ('size',):out[k]=(v[0]*KX,v[1]*KY)
        elif k in ('trajectory','shoot','paths','bias','early','late','visits','axes'):
            out[k]=(v[0]*KX,v[1]*KY,v[2]*KX,v[3]*KY)
        elif k=='legend':out[k]=(v[0]*KX,v[1]*KY,v[2]*KX)
        elif k=='xlabel_y':out[k]=(v-22)*KY+22*KX  # the axes bottom (22 pt above) stretches; the label gap keeps its print size
        elif k=='per_name':out[k]={n:_stretch(d) for n,d in v.items()}
    return out
TRAJECTORY,TRACE,BASE_ROW,ASSIGNMENTS=(_stretch(l) for l in (TRAJECTORY,TRACE,BASE_ROW,ASSIGNMENTS))
COLS=[(x*KX,w*KX) for x,w in COLS];ROW2*=KY;WIDTH*=KX


def export(fig,name,figdir,out):
    if name=='replica':
        # Crop to the actual artists so enlarged labels stay complete.
        fig.canvas.draw();renderer=fig.canvas.get_renderer()
        groups={'terminal':fig.axes[:3],'assignments':fig.axes[-2:]}
        for suffix,axes in groups.items():
            boxes=[ax.get_tightbbox(renderer) for ax in axes]
            if suffix=='terminal':
                boxes += [t.get_window_extent(renderer) for t in fig.texts if 'round' in t.get_text()]
            box=Bbox.union(boxes).padded(2).transformed(fig.dpi_scale_trans.inverted())
            fig.savefig(figdir/f'fig_toy_replica_{suffix}.pdf',bbox_inches=box,dpi=600,pad_inches=0)
    save(fig,name,figdir,out)


def export_narrow(fig,name,figdir,out):
    # Figure 2 versions of B and C, at their printed size; the full-width files stay with the supplement.
    with plt.rc_context({'savefig.bbox':None}):
        fig.savefig(F/f'fig_toy_trace_{name}.pdf',dpi=600,metadata={'Creator':'Analytic-score diffusion example'})
    plt.close(fig)


def compile_schematic(sources=None):
    """Figure 2A (pCN move) and Figure 2D (score tempering) are TikZ drawings in the same oblique view, compiled from
    fig_pcn_move.tex and fig_temper_move.tex in `sources` (default: schematics/ beside this script) with LuaLaTeX or pdfLaTeX."""
    sources=Path(sources or ROOT/"schematics")
    engine=shutil.which('lualatex') or shutil.which('pdflatex')
    if not engine:
        raise RuntimeError('no LaTeX engine for the Figure 2 schematics; source /scratch/mh7373/texlive/env.sh')
    with tempfile.TemporaryDirectory() as tmp:
        for name in ['fig_pcn_move','fig_temper_move']:
            subprocess.run([engine,'-interaction=nonstopmode','-halt-on-error','-output-directory',tmp,
                            str(sources/(name+'.tex'))],check=True,capture_output=True)
            shutil.copy(Path(tmp)/(name+'.pdf'),F/(name+'.pdf'))


def statistics_relettered():
    """The Boltz-2 comparison with its baked D-F letters removed, its trade-off panel redrawn uncropped, and the
    letters' baselines."""
    stats=F/'fig_cell_sampling_statistics.pdf'
    pts_src=PAPER_ROOT/'figures/fig_cell_sampling_statistics.pdf'
    pts=tradeoff_panel.extract_points(pts_src if pts_src.is_file() else stats)
    tradeoff_panel.draw_statistics_strip(stats)
    s=pdf.open(stats);page=s[0];found=[]
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            for span in line['spans']:
                if span['text'].strip() in ('D','E','F') and 'Bold' in span['font']:
                    found.append((span['bbox'][0],span['origin'][1]))
                    # Inset the box so neighbouring tick labels survive the redaction.
                    page.add_redact_annot(pdf.Rect(span['bbox'])+(1,2,-1,-3))
    page.apply_redactions(images=pdf.PDF_REDACT_IMAGE_NONE,graphics=pdf.PDF_REDACT_LINE_ART_NONE)
    assert len(found)==3,found
    panel=F/'fig_cell_sampling_tradeoff.pdf'
    tradeoff=tradeoff_panel.draw(pts,panel,(page.rect.width,page.rect.height))
    tradeoff_panel.replace_panel(page,panel)
    return s,sorted(found),tradeoff


def main(data=DATA,figure_only=False,skip_figure3=False):
    META.mkdir(parents=True,exist_ok=True)
    setup()
    # Classic LaTeX text and math (Computer Modern) in every toy panel, as in the supplement's toy figures and
    # the TikZ schematics; text stays vector.
    plt.rcParams.update({'text.usetex':True,'font.family':'serif','font.serif':['Computer Modern Roman'],'pdf.fonttype':42})
    if not figure_only:
        c=json.loads((ROOT/'toy_diffusion/config.json').read_text())
        dest=data/c['display_comparison'];cfg=json.loads((dest/'config.json').read_text())
        cfg['trace_early_rounds']=c['trace_early_rounds']
        cfg['tps_opes_illustration']=json.loads((dest/'illustration.json').read_text())
        with np.load(dest/'opes.npz') as a:op={k:a[k] for k in ['sigma','bias_grid','shoot','accepted','alpha']}
        op['bias']=np.load(dest/'opes_bias.npy',mmap_mode='r')
        # Full-width panels shared with the supplement's algorithm figures.
        draw_trace_panels(cfg,dest,F,op,export,metadata_dir=META)
        draw_ladder(c,data,F,export,metadata_dir=META)
        series=draw_trace_panels(cfg,dest,F,op,export_narrow,metadata_dir=META,layout=TRACE)
        trajectory=trajectory_panel.draw(F/'fig_toy_trajectory.pdf',chain=data/'longer-comparison/tps',layout=TRAJECTORY)
        # E and F: the base-replica samples under OPES plus exchange and the replica assignments, stacked beside the
        # tempering schematic D.
        draw_base_row(c,data,F/'fig_toy_replica_terminal_row.pdf',BASE_ROW,metadata_dir=META)
        draw_assignment_panel(c,data,F/'fig_toy_replica_assignments_row.pdf',layout=ASSIGNMENTS)
        compile_schematic(SCHEMATICS)
    # Preserve the upstream E-G data, labels and one-typeface artwork exactly.
    source=F/'fig_cell_sampling.pdf';stats=F/'fig_cell_sampling_statistics.pdf'
    if not skip_figure3 and not stats.exists() and source.exists():
        with pdf.open(source) as old:
            d=pdf.open();p=d.new_page(width=504,height=168)
            p.show_pdf_page(p.rect,old,0,clip=pdf.Rect(0,424,504,592))
            d.save(stats,garbage=4,deflate=True);d.close()
    # The full CMU Serif Bold face of the statistics letters; the earlier composite
    # embedded only an A-C subset, so letters D-G need the complete font.
    bold = None
    if shutil.which('kpsewhich'):
        try:
            bold = subprocess.check_output(['kpsewhich','cmunbx.otf'],text=True).strip()
        except Exception:
            pass
    if not bold or not Path(bold).is_file():
        for cand in ['/home/mh7373/.local/share/fonts/cmu/cmunbx.otf', '/usr/share/fonts/opentype/cm-unicode/cmunbx.otf']:
            if Path(cand).is_file():
                bold = cand; break
    if not bold:
        bold = 'cmunbx.otf'
    # The tempering statistics quoted in Section 2.3 (well widths and barrier population of the paired and
    # independent tempered samples); the panel itself is kept with the metadata and not placed in the figure.
    tempering = tempering_panel.draw(META/'fig_toy_temper_paths.pdf',data=data) if not figure_only else None
    # Figure 2 at its printed width, 486 bp, every panel at its drawn size, in three columns (COLS):
    #   row 1  A (pCN schematic over the terminal-state trajectory of B's walker) | B (TPS) | C (TPS-OPES)
    #   row 2  D (score-tempering schematic) | E (base replica, OPES + exchange) | F (replica assignments)
    # Each letter sits at the top-left corner of its panel.
    sizes={}
    for name in ['fig_pcn_move','fig_toy_trajectory','fig_toy_trace_tps','fig_toy_trace_opes','fig_temper_move',
                 'fig_toy_replica_terminal_row','fig_toy_replica_assignments_row']:
        with pdf.open(F/(name+'.pdf')) as s:sizes[name]=(s[0].rect.width,s[0].rect.height)
    (x1,w1),(x2,w2),(x3,w3)=COLS
    A1=sizes['fig_pcn_move']
    placements=[('fig_pcn_move',(x1,0)),('fig_toy_trajectory',(x1,ROW2-3-sizes['fig_toy_trajectory'][1])),
                ('fig_toy_trace_tps',(x2,0)),('fig_toy_trace_opes',(x3,0)),
                ('fig_temper_move',(x1,ROW2)),('fig_toy_replica_terminal_row',(x2,ROW2)),
                ('fig_toy_replica_assignments_row',(x3,ROW2))]
    placements=[(n,(x,y,x+sizes[n][0],y+sizes[n][1])) for n,(x,y) in placements]
    for n,r in placements:
        col=[c for c in COLS if c[0]<=r[0]+.01][-1]
        assert r[2]<=col[0]+col[1]+.5 and r[1]>=-.01,(n,r,col)
    assert placements[0][1][3]<=placements[1][1][1]+.5,'A schematic overlaps the trajectory'
    assert max(r[3] for _,r in placements[:4])<=ROW2+.5,'row 1 runs into row 2'
    height=max(rect[3] for _,rect in placements)+.5
    d=pdf.open();p=d.new_page(width=WIDTH,height=height)
    p.insert_font(fontname='cmbx',fontfile=bold)
    letters=[('A',x1+.5,9),('B',x2+.5,10),('C',x3+.5,10),('D',x1+.5,ROW2+9),('E',x2+.5,ROW2+9.5),('F',x3+.5,ROW2+9.5)]
    for name,rect in placements:
        with pdf.open(F/(name+'.pdf')) as s:p.show_pdf_page(pdf.Rect(rect),s,0)
    # The letters go on top: the matplotlib panels have opaque backgrounds.
    for letter,x,y in letters:p.insert_text((x,y),letter,fontsize=LETTER,fontname='cmbx')
    d.subset_fonts();d.save(source,garbage=4,deflate=True);d.close()
    print(f'wrote {source}: {WIDTH} x {height:.1f} pt')
    if skip_figure3:
        manifest_and_report(data,figure_only,placements,series if not figure_only else None,
                            trajectory if not figure_only else None,tempering,None)
        return
    # Figure 3, the Boltz-2 comparison that opens the Results, stands apart from the toy example.
    s,letters,tradeoff=statistics_relettered();scale=504/s[0].rect.width
    d=pdf.open();p=d.new_page(width=504,height=s[0].rect.height*scale)
    p.insert_font(fontname='cmbx',fontfile=bold)
    p.show_pdf_page(p.rect,s,0);s.close()
    for letter,(x,base) in zip('ABC',letters):
        p.insert_text((x*scale,base*scale),letter,fontsize=11,fontname='cmbx')
    d.subset_fonts();d.save(F/'fig_cell_tradeoff.pdf',garbage=4,deflate=True);d.close()
    # pdf.js (Overleaf's viewer) garbles CMU Serif embedded as TrueType with CFF outlines; convert the outlines.
    for name in ['fig_cell_sampling_statistics','fig_cell_sampling_tradeoff','fig_cell_tradeoff']:truetype_fonts.fix(F/(name+'.pdf'))
    placements+=[('fig_cell_sampling_statistics',None),('fig_cell_sampling_tradeoff',None),('fig_cell_tradeoff',None)]
    manifest_and_report(data,figure_only,placements,series if not figure_only else None,
                        trajectory if not figure_only else None,tempering,tradeoff)


def manifest_and_report(data,figure_only,placements,series,trajectory,tempering,tradeoff):
    manifest_in=PAPER_ROOT/'submission/figure_sources.json'
    manifest=META/'figure_sources.json'
    src_m=manifest if manifest.is_file() else manifest_in
    m=json.loads(src_m.read_text()) if src_m.is_file() else {'source_sha256':{}}
    if not figure_only:
        m['toy_display_redraw']={'driver':'scripts/paper/prx_figures/sampling/redraw_sampling.py','statistics_source_commit':'1cc53cc',
            'source_sha256':{name+'.pdf':hashlib.sha256((F/(name+'.pdf')).read_bytes()).hexdigest() for name,_ in placements},
            'display_rule':series['display_sampling'],'selected_rounds':series['rounds'],
            'early_barrier_counts':{k:series[k]['early_barrier_count'] for k in ['tps','opes']},'trajectory_panel':trajectory,
            'tempering_panel':tempering,'tradeoff_panel':tradeoff}
        for name in ['fig_toy_algorithm_tps.pdf','fig_toy_algorithm_opes.pdf','fig_toy_algorithm_replica.pdf']:
            m['source_sha256'][name]=hashlib.sha256((F/name).read_bytes()).hexdigest()
    else:
        if 'source_sha256' in m:
            for name, _ in placements:
                p_file = F / (name + '.pdf')
                if p_file.exists():
                    m['source_sha256'][name + '.pdf'] = hashlib.sha256(p_file.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(m,indent=1)+'\n')
    print(json.dumps(m.get('toy_display_redraw',{}),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA,help='Restored toy-example directory')
    parser.add_argument('--figure-only',action='store_true',help='Keep the supplement panels; redraw only Figures 2 and 3')
    parser.add_argument('--out',type=Path,default=None,help='Output directory (default: out/ beside this script); metadata go to OUT/meta')
    parser.add_argument('--schematics',type=Path,default=ROOT/'schematics',
                        help='Directory holding fig_pcn_move.tex and fig_temper_move.tex (default: schematics/ beside this script)')
    parser.add_argument('--skip-figure3',action='store_true',help='Do not redraw Figure 3 (fig_cell_tradeoff.pdf)')
    args=parser.parse_args()
    if args.out is not None:
        F=args.out.resolve();META=F/'meta'
    F.mkdir(parents=True,exist_ok=True)
    SCHEMATICS=args.schematics
    main(args.data.resolve(),args.figure_only,args.skip_figure3)
