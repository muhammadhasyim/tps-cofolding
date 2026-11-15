#!/usr/bin/env python3
"""Figure 2D (right): score tempering broadens the sampled paths without any TPS move.

Left axes: the 32 paired paths of build/toy-example/paired.npz, generated from the same standardized Gaussian
draws by the base sampler (gamma = 1) and by the hottest replica (gamma = 0.8), over the analytic noised-data
landscape. Right axes: terminal densities of 65,536 independent draws of each sampler (independent.npz), so the
broadening shown is a property of the tempered generator itself. No simulation is run; the arrays are the ones
the supplement's score-tempering figure uses.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from plots import reference_landscape, density_estimate
from palette import TPS, BLUE_RAMP

HOT = BLUE_RAMP[2]
ROOT = Path(__file__).resolve().parents[1]


def draw(out, data=ROOT/'toy-example', width=200/72, height=104/72, n_shown=12):
    c = json.loads((ROOT/'toy_diffusion/config.json').read_text())
    paired = np.load(data/'paired.npz'); ind = np.load(data/'independent.npz')
    gammas = c['gammas']; ib, ih = gammas.index(1.0), int(np.argmin(gammas))
    sigma = paired['sigma']; L = len(sigma)-1; xx = np.arange(L+1)/L
    base, hot = paired['paths'][ib], paired['paths'][ih]
    flipped = np.flatnonzero(np.sign(base[:, -1]) != np.sign(hot[:, -1]))
    # The pair that changes well leads; the first pairs of the saved order fill the rest of the display.
    shown = [int(n) for n in flipped] + [n for n in range(len(base)) if n not in flipped]
    shown = shown[:n_shown]
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([.105, .215, .58, .66]); axd = fig.add_axes([.755, .215, .225, .66], sharey=ax)
    reference_landscape(ax, sigma, 4., compact=True)
    for paths, color, z in [(base, TPS, 3), (hot, HOT, 4)]:
        for n in shown:
            emph = n in flipped
            ax.plot(xx, paths[n], color=color, lw=.9 if emph else .45, alpha=.95 if emph else .4, zorder=z+emph,
                    rasterized=not emph)
    ax.set(xlim=(.45, 1.015), ylim=(-4, 4)); ax.set_xticks([.5, .7, 1.]); ax.set_yticks([-2, 0, 2])
    ax.get_xticklabels()[-1].set_ha('right')
    for y in (-2, 2): ax.axhline(y, color='.88', lw=.5, ls=':')
    ax.tick_params(labelsize=6, length=2, pad=1.5)
    ax.set_xlabel(r'Denoising progress $j/L$', fontsize=6.5, labelpad=1)
    ax.set_ylabel(r'$x_j$', fontsize=7, labelpad=1)
    ax.set_title(r'Same $\xi$: $\gamma=1$ (gray), $\gamma=%g$ (blue)' % gammas[ih], loc='left', fontsize=6.0, pad=2.5)
    grid = np.linspace(-4, 4, 321)
    for x, color, label in [(ind['base'], TPS, r'$\gamma=1$'), (ind['hot'], HOT, r'$\gamma=%g$' % gammas[ih])]:
        axd.plot(density_estimate(x, grid), grid, color=color, lw=.8, label=label)
    axd.set_xlim(0, None); axd.set_xticks([0, .4]); axd.tick_params(labelleft=False, left=False, labelsize=6, length=2, pad=1.5)
    axd.get_xticklabels()[0].set_ha('left')
    axd.spines['left'].set_visible(False)
    axd.set_xlabel(r'$\widehat p(x_L)$', fontsize=6.5, labelpad=1)
    axd.set_title('Independent', loc='right', fontsize=6.0, pad=2.5)
    for y in (-2, 2): axd.axhline(y, color='.88', lw=.5, ls=':')
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(out, dpi=600, metadata={'Creator': 'Analytic-score diffusion example'})
    plt.close(fig)
    b, h = ind['base'], ind['hot']
    return dict(gammas=[gammas[ib], gammas[ih]], paired_paths=int(base.shape[0]), shown_pairs=shown, flipped_pairs=flipped.tolist(),
                well_sd=[float(b[b > 0].std()), float(h[h > 0].std())],
                barrier_fraction=[float((np.abs(b) < .4).mean()), float((np.abs(h) < .4).mean())],
                tail_fraction=[float((np.abs(b) > 3).mean()), float((np.abs(h) > 3).mean())])


if __name__ == '__main__':
    import sys
    from plots import setup
    setup()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'figures/fig_toy_temper_paths.pdf'
    print(json.dumps(draw(out), indent=1))
