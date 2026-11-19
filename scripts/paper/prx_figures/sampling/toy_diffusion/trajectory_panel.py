"""Figure 2A (bottom): the terminal state of one unbiased TPS walker over successive Monte Carlo rounds.

The walker and rounds are those of Figure 2B (walker 1 of the longer comparison, V = 0), so the three marked
rounds are B's bracketing observations. Below the trajectory, each round's shooting point k/L is shown against
the split of the score, sigma^2 = a^2 - v: shooting before it can change basin, shooting after it stays near the
current terminal state. No simulation is run; the saved chain is read as stored.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from palette import TPS

ROOT = Path(__file__).resolve().parents[1]
UPPER, LOWER = '#d9730d', '#1d4e89'  # terminal states x_L > 0 and x_L < 0
CHAIN = ROOT/'toy-example/longer-comparison/tps'
WINDOW = (1064, 1129)  # half-open; holds the rounds marked in Figure 2B
MARKED = {1089: 's', 1100: 'D', 1108: 'v'}


def draw(out, width=2.28, height=1.68, walker=1, chain=CHAIN, layout=None):
    """With layout (points from the top-left corner and print font sizes) the panel is drawn at its size in the
    Figure 2 composite; without it, the earlier compact geometry."""
    r = np.load(chain/'records.npz')
    c = json.loads((chain/'config.json').read_text())
    a, v = c['a'], c['variance']
    L = len(r['sigma'])-1
    split = int(np.nonzero(r['sigma']**2 < a*a-v)[0][0])
    t = np.arange(*WINDOW)
    x = r['terminal'][t, walker]; k = r['shoot'][t]
    assert r['accepted'][t, walker].all()  # V = 0 accepts every valid proposal
    if layout is None:
        fs = dict(tick=6, ylabel=8, ylabel_k=7, title=8, xlabel=7)
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes([.17, .44, .79, .46])
        axk = fig.add_axes([.17, .22, .79, .16], sharex=ax)
        dot, ms = 5, 3.8
    else:
        fs = layout['fonts']; Wp, Hp = layout['size']
        R = lambda x0, y0, w0, h0: [x0/Wp, 1-(y0+h0)/Hp, w0/Wp, h0/Hp]
        fig = plt.figure(figsize=(Wp/72, Hp/72))
        ax = fig.add_axes(R(*layout['trajectory']))
        axk = fig.add_axes(R(*layout['shoot']), sharex=ax)
        dot, ms = 8, 4.8
    ax.axhspan(-.4, .4, facecolor='none', hatch='////', edgecolor='.85', lw=0, zorder=0)
    ax.plot(t, x, color='.6', lw=.5, zorder=1)
    ax.scatter(t, x, s=dot, c=np.where(x > 0, UPPER, LOWER), lw=0, zorder=2)
    for tm, m in MARKED.items():
        ax.plot(tm, r['terminal'][tm, walker], marker=m, ms=ms, mfc='white', mec=TPS, mew=.6 if layout is None else .7, zorder=3)
    ax.set(ylim=(-4, 4), yticks=[-2, 0, 2] if layout is None else layout.get('yticks', [-2, 0, 2]))
    ax.set_ylabel(r'$x_L$', fontsize=fs['ylabel'], labelpad=1)
    ax.tick_params(labelsize=fs['tick'], pad=2, length=2, labelbottom=False)
    if layout is None or layout.get('titles', True):
        ax.set_title('Terminal-state trajectory', loc='left', fontsize=fs['title'], pad=3)
    early = k < split
    axk.vlines(t, 0, k/L, colors=np.where(early, TPS, '.75'), lw=.7 if layout is None else .9)
    axk.axhline(split/L, color=TPS, lw=.5, ls=(0, (2, 1.5)))
    axk.set(ylim=(0, 1), yticks=[0, 1], xlim=(t[0]-1, t[-1]+1))
    if layout is not None and layout.get('xticks'):
        axk.set_xticks(layout['xticks'])
    if layout is not None and layout.get('k_label_flat'):
        # A strip too short for a rotated label or tick labels: k/L reads horizontally beside it.
        axk.tick_params(axis='y', labelleft=False)
        axk.set_ylabel(r'$k/L$', fontsize=fs['ylabel_k'], rotation=0, ha='right', va='center', labelpad=3)
    else:
        axk.set_ylabel(r'$k/L$', fontsize=fs['ylabel_k'], labelpad=1)
    axk.tick_params(labelsize=fs['tick'], pad=2, length=2)
    axk.set_xlabel(r'Monte Carlo round $t$', fontsize=fs['xlabel'], labelpad=2)
    with plt.rc_context({'savefig.bbox': None} if layout is not None else {}):
        fig.savefig(out, dpi=600, metadata={'Creator': 'Analytic-score diffusion example'})
    plt.close(fig)
    change = np.r_[False, np.sign(x[1:]) != np.sign(x[:-1])]
    whole = r['terminal'][:, walker]
    switch = np.r_[False, np.sign(whole[1:]) != np.sign(whole[:-1])]
    return {'chain': str(chain.relative_to(ROOT)) if chain.is_relative_to(ROOT) else 'toy-example/'+'/'.join(chain.parts[-2:]), 'walker': walker, 'rounds_half_open': list(WINDOW),
            'split_step': split, 'split_progress': split/L, 'basin_changes_in_window': int(change.sum()),
            'basin_changes_with_shoot_before_split': float((r['shoot'][switch] < split).mean()),
            'shoot_before_split': float((r['shoot'] < split).mean())}


if __name__ == '__main__':
    from plots import setup
    setup()   # classic LaTeX text and math, as in every toy panel
    print(json.dumps(draw(ROOT/'figures/fig_toy_trajectory.pdf'), indent=1))
