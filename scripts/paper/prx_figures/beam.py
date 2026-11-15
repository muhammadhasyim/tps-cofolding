"""Beam search over the anchors of all Results figures: keep the B best partial layouts (most figures within their
text, then earliest pages) figure by figure."""
import os, re, sys
sys.path.insert(0, '/scratch/mh7373/tps-cofolding/scripts/paper')
import place_figures as PF
PF.O = os.environ['PLACE_DIR']
src, B = sys.argv[1], int(os.environ.get('BEAM', '3'))
blocks0 = PF.parse(open(src).read())
nT = sum(b[0] == 'T' for b in blocks0)
cache = {}
def build(bl):
    key = PF.render(bl, labels=False)
    if key not in cache: cache[key] = PF.build(bl)
    return cache[key]
beam = [(0, 0, blocks0)]  # (fails, page sum, blocks)
done = []
for i, (name, start, end) in enumerate(PF.SPANS):
    cand = []
    for fails, psum, bl in beam:
        lo = PF.fig_k(bl, PF.SPANS[i - 1][0]) if i else 1
        hi = min(nT, PF.tindex(bl, start) + 6)
        for k in range(lo, hi + 1):
            nb = PF.move(bl, name, k); par, figs = build(nb)
            a, e = PF.span(nb, par, start, end)
            # all figures so far
            f_all = 0
            for n2, s2, e2 in PF.SPANS[:i + 1]:
                a2, ee2 = PF.span(nb, par, s2, e2); f_all += not (a2 <= figs[n2] <= ee2)
            cand.append((f_all, figs[name], k, nb))
    cand.sort(key=lambda c: (c[0], c[1], c[2]))
    seen, beam = set(), []
    for f_all, p, k, nb in cand:
        key = (f_all, p)
        if key in seen: continue
        seen.add(key); beam.append((f_all, p, nb))
        if len(beam) == B: break
    print(name, [(b[0], b[1]) for b in beam], f'builds {len(cache)}', flush=True)
best = beam[0]
open(src + '.beam', 'w').write(PF.render(best[2], labels=False))
par, figs = build(best[2])
for n, s, e in PF.SPANS:
    a, ee = PF.span(best[2], par, s, e); print(f'{n:28s} fig p{figs[n]} text p{a}-{ee} {"OK" if a <= figs[n] <= ee else "NO"}')
