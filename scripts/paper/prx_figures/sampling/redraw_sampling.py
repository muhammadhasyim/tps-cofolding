#!/usr/bin/env python3
"""Redraw Figure 2's toy panels from saved paths, and Figure 3 from the preserved Boltz-2 comparison.

Run with the toy environment. No simulation, statistics or event selection changes.
Figure 2A is the pCN schematic (figures/fig_pcn_move.tex) over the terminal-state
trajectory of B's TPS walker (scripts/toy_diffusion/trajectory_panel.py). The comparison strip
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
from plots import setup,save
from trace_panels import draw_trace_panels
from replica_ladder_plot import draw_ladder,draw_assignment_panel
import trajectory_panel
import tempering_panel
import tradeoff_panel
import truetype_fonts
F=ROOT/'out';DATA=ROOT/'toy-example';META=ROOT/'meta'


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
    # Row-one versions of B and C; the full-width files stay with the supplement.
    fig.savefig(F/f'fig_toy_trace_{name}.pdf',dpi=600,metadata={'Creator':'Analytic-score diffusion example'})
    plt.close(fig)


def export_terminal_row(fig,name,figdir,out):
    # Row-two E: the base-replica samples and visits of a narrow ladder figure; its other panels are discarded.
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    boxes=[ax.get_tightbbox(renderer) for ax in fig.axes[:3]]
    boxes+=[t.get_window_extent(renderer) for t in fig.texts if 'round' in t.get_text()]
    box=Bbox.union(boxes).padded(2).transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(F/'fig_toy_replica_terminal_row.pdf',bbox_inches=box,dpi=600,pad_inches=0);plt.close(fig)


def spine(path):
    """x and top y, from the panel's top-left corner, of its leftmost vertical axis spine (a vertical line over 40 pt)."""
    with pdf.open(path) as s:
        lines=[it[1:3] for d in s[0].get_drawings() for it in d['items'] if it[0]=='l']
    return min((a.x,min(a.y,b.y)) for a,b in lines if abs(a.x-b.x)<.3 and abs(a.y-b.y)>40)


def compile_schematic():
    # Figure 2A (pCN move) and Figure 2D (score tempering) are TikZ drawings in the same oblique view.
    if not shutil.which('lualatex'):
        for name in ['fig_pcn_move','fig_temper_move']:
            if not (F/(name+'.pdf')).is_file() and (PAPER_ROOT/'figures'/(name+'.pdf')).is_file():
                shutil.copy(PAPER_ROOT/'figures'/(name+'.pdf'), F/(name+'.pdf'))
        return
    with tempfile.TemporaryDirectory() as tmp:
        for name in ['fig_pcn_move','fig_temper_move']:
            subprocess.run(['lualatex','-interaction=nonstopmode','-halt-on-error','-output-directory',tmp,
                            str(F/(name+'.tex'))],check=True,capture_output=True)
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


def main(data=DATA,figure_only=False):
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
        series=draw_trace_panels(cfg,dest,F,op,export_narrow,metadata_dir=META,width=2.31)
        trajectory=trajectory_panel.draw(F/'fig_toy_trajectory.pdf')
        # E and F: the base-replica samples and the assignments, redrawn beside the tempering schematic with axes as tall
        # as the terminal-sample axes of B and C (0.29 of a 3.28 in figure); E shares the trace panels' width, and the
        # round label of draw_ladder then sits at B's distance below the axes.
        axes_height=.29*3.28
        draw_ladder(c,data,F,export_terminal_row,output_name='replica_row',width=2.31,height=axes_height/.165)
        draw_assignment_panel(c,data,F/'fig_toy_replica_assignments_row.pdf',size=(2.5,axes_height/.58))
        compile_schematic()
    # Preserve the upstream E-G data, labels and one-typeface artwork exactly.
    source=F/'fig_cell_sampling.pdf';stats=F/'fig_cell_sampling_statistics.pdf'
    if not stats.exists():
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
    tempering = tempering_panel.draw(META/'fig_toy_temper_paths.pdf') if not figure_only else None
    # Figure 2: row 1 A (move over trajectory) | B (TPS) | C (TPS-OPES); row 2 D (score tempering) | E, F (exchange).
    # B to F are placed at their drawn size. E and F stand in the columns of B and C with the left edges of their axes
    # under those of B and C, and E's axes level with F's, whose title sits higher to leave room for the ladder's
    # column headings. The canvas of D (figures/fig_temper_move.tex, \dscale) is drawn to the height of F.
    top,y2=14,246
    B,C,E,Fa=(spine(F/(name+'.pdf')) for name in ['fig_toy_trace_tps','fig_toy_trace_opes','fig_toy_replica_terminal_row','fig_toy_replica_assignments_row'])
    placements=[('fig_pcn_move',(0,top,164,top+103.6)),('fig_toy_trajectory',(0,top+105,164,top+226))]
    for name,x,y in [('fig_toy_trace_tps',168,top+2),('fig_toy_trace_opes',337,top+2),('fig_temper_move',12,y2+14),
                     ('fig_toy_replica_terminal_row',168+B[0]-E[0],y2+14+Fa[1]-E[1]),('fig_toy_replica_assignments_row',337+C[0]-Fa[0],y2+14)]:
        with pdf.open(F/(name+'.pdf')) as s:r=s[0].rect
        placements.append((name,(x,y,x+r.width,y+r.height)))
    assert max(rect[2] for _,rect in placements)<=504.5,[(n,r[2]) for n,r in placements]
    height=max(rect[3] for _,rect in placements)+4
    d=pdf.open();p=d.new_page(width=504,height=height)
    p.insert_font(fontname='cmbx',fontfile=bold)
    for letter,x,y in [('A',4,top-3),('B',170,top-3),('C',339,top-3),('D',4,y2+11),('E',170,y2+11),('F',339,y2+11)]:p.insert_text((x,y),letter,fontsize=11,fontname='cmbx')
    for name,rect in placements:
        with pdf.open(F/(name+'.pdf')) as s:p.show_pdf_page(pdf.Rect(rect),s,0)
    d.subset_fonts();d.save(source,garbage=4,deflate=True);d.close()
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
    manifest_in=PAPER_ROOT/'submission/figure_sources.json'
    manifest=META/'figure_sources.json'
    src_m=manifest if manifest.is_file() else manifest_in
    m=json.loads(src_m.read_text()) if src_m.is_file() else {'source_sha256':{}}
    if not figure_only:
        m['toy_display_redraw']={'driver':'scripts/cell_systems/redraw_sampling.py','statistics_source_commit':'1cc53cc',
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
    print(json.dumps(m['toy_display_redraw'],indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA,help='Restored toy-example directory')
    parser.add_argument('--figure-only',action='store_true',help='Keep the supplement panels; redraw only Figures 2 and 3')
    args=parser.parse_args();main(args.data,args.figure_only)
