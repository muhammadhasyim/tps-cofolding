"""The rotation mark of a Runs N' Poses inset: an arc around the ligand with the true angle, as in the case figures."""
import math
import numpy as np
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as MPath
ARROW = '#8a5a12'


def draw_arcs(ax, d, iw, halo, fontsize):
    for a in d.get('arcs', []):
        c = np.array(a['center'])
        u, v = np.array(a['from']) - c, np.array(a['to']) - c
        t1, t2 = math.atan2(u[1], u[0]), math.atan2(v[1], v[0])
        dt = (t2 - t1 + math.pi) % (2 * math.pi) - math.pi
        dt = math.copysign(max(abs(dt), math.radians(40)), dt)
        r = .2 * iw
        ts = np.linspace(t2 - dt, t2, 40)
        pts = np.stack([c[0] + r * np.cos(ts), c[1] + r * np.sin(ts)], 1)
        ax.add_patch(FancyArrowPatch(path=MPath(pts), arrowstyle='-|>', lw=1.1, color=ARROW, mutation_scale=7, zorder=6))
        big = a['label'].startswith('114')
        mid = t2 - (.56 if big else .5) * dt
        rad = 1.44 if big else 1.32
        ax.text(c[0] + rad * r * math.cos(mid), c[1] + rad * r * math.sin(mid), rf"${a['label'][:-1]}^\circ$", ha='center',
                va='center', fontsize=fontsize, color=ARROW, zorder=7, path_effects=halo)
