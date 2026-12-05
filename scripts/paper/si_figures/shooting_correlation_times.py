import sys, json, math, numpy as np
from pathlib import Path
REPO = Path("/scratch/mh7373/tps-cofolding")
TOY = REPO / "scripts/paper/prx_figures/sampling/toy_diffusion"
sys.path.insert(0, str(TOY))
import core
c = json.loads((TOY / "config.json").read_text())
s, t, nu = core.schedule(c)
L = len(nu); noisy = np.flatnonzero(nu > 0); nn = len(noisy); rho = c["pcn_correlation"]
print("L", L, "noisy", nn, noisy[0], noisy[-1], "rho", rho)
# --- double well: predicted noise memory, uniform pi over noisy steps (k in 0..nn-1)
pi_le = (np.arange(nn) + 1) / nn
tau = 1 / ((1 - rho) * pi_le)
print("tau first/median/last", tau[0], np.median(tau), tau[-1], "mean", tau.mean(), "harmonic 5*H", 5 * np.sum(1 / np.arange(1, nn + 1)) )
# --- measured chain (as panel D, longer, more walkers)
rng = np.random.default_rng(11)
Wk, R = 64, 16384
x0 = rng.normal(0, s[0], Wk)
p, e, d = core.generate(x0, rng.normal(size=(Wk, L)), s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
term = np.empty((R, Wk)); E = np.empty((R, Wk, 4)); js = [noisy[0], noisy[nn // 4], noisy[nn // 2], noisy[-1]]
print("e shape", e.shape, "tracked steps", js)
for r in range(R):
    kk = int(rng.integers(nn))
    p, e, d = core.propose(p, e, d, rng.normal(size=(Wk, L)), kk, rho, s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
    term[r] = p[:, -1]; E[r] = e[:, js]
def acf(x, lags):
    x = x - x.mean(); v = (x * x).mean()
    return np.array([1.0] + [np.mean(x[l:] * x[:-l]) / v for l in lags[1:]])
lags = np.arange(0, 400)
h = np.sign(term)
A_h = acf(h, lags); A_x = acf(term, lags)
phop = np.mean(np.diff(h, axis=0) != 0)
print("p_hop measured", phop, "two-state lambda", 1 - 2 * phop)
print("acf well lag1,2,5,10,20,50,100", A_h[[1, 2, 5, 10, 20, 50, 100]].round(3))
print("two-state pred          ", ((1 - 2 * phop) ** np.array([1, 2, 5, 10, 20, 50, 100])).round(3))
print("acf x_L                 ", A_x[[1, 2, 5, 10, 20, 50, 100]].round(3))
def iat(A):
    # Sokal window
    tau = 1.0
    for M in range(1, len(A)):
        tau = 1 + 2 * A[1:M + 1].sum()
        if M >= 6 * tau: break
    return tau, M
print("IAT well", iat(A_h), "IAT x_L", iat(A_x))
# 1/e time
def efold(A): return int(np.argmax(A < math.exp(-1)))
print("e-fold well", efold(A_h), "x_L", efold(A_x))
# batch-means ESS check for upper share
for j, jj in enumerate(js):
    a = acf(E[:, :, j], np.arange(0, 3000) if j == 0 else lags)
    k = int(np.searchsorted(noisy, jj))
    print("noise step", jj, "pred tau", 1 / ((1 - rho) * (k + 1) / nn), "measured e-fold", efold(a), "acf@pred", None)
# prediction of well acf from f? average of noise memory
# --- co-folding schedule
Lb, sd, smax, smin, vr, schi = 200, 16.0, 160.0, 1e-4, 7.0, 1.0
k = np.arange(Lb)
sig = sd * (smax ** (1 / vr) + k / (Lb - 1) * (smin ** (1 / vr) - smax ** (1 / vr))) ** vr
sig_next = np.append(sig[1:], 0.0)
noisy_b = np.flatnonzero(sig_next > schi)
print("boltz sigma0", sig[0], "last", sig[-1], "noisy steps", len(noisy_b), "last noisy", noisy_b[-1], "sigma at last noisy", sig[noisy_b[-1]])
ln = np.log(sig)
# lognormal snapped to nearest ln sigma: bin edges are midpoints in ln sigma
from math import erf, sqrt
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
mid = (ln[:-1] + ln[1:]) / 2  # decreasing
mu, sdv = math.log(sd) - 1.2, 1.5
upper = np.concatenate([[np.inf], mid]); lower = np.concatenate([mid, [-np.inf]])
mass = np.array([Phi((u - mu) / sdv) - Phi((l - mu) / sdv) for u, l in zip(upper, lower)])
tail = mass[noisy_b[-1] + 1:].sum()
pi = mass[:noisy_b[-1] + 1] / (1 - tail)
print("tail mass (redraw share)", tail, "median sigma*", math.exp(mu))
cum = np.cumsum(pi)
for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95):
    j = int(np.searchsorted(cum, q)); print(f"pi_le reaches {q} at k={j} sigma={sig[j]:.2f}")
for j in (0, 10, 20, 40, 60, 80, 100, 120, noisy_b[-1]):
    print(f"k={j} sigma={sig[j]:.2f} pi_le={cum[j]:.4f} tau_0.8={1/(0.2*cum[j]):.1f}")
print("mean suffix length (denoiser evals per move)", np.sum(pi * (Lb - np.arange(len(pi)))), "mode k", int(np.argmax(pi)), sig[int(np.argmax(pi))])
# uniform in sigma for comparison
edges = np.concatenate([[sig[0]], (sig[:-1] + sig[1:]) / 2])
w = np.abs(np.diff(np.concatenate([[sig[0] + (sig[0]-sig[1])/2], (sig[:-1] + sig[1:]) / 2, [0]])))
wu = w[:noisy_b[-1] + 1] / w[:noisy_b[-1] + 1].sum(); cu = np.cumsum(wu)
print("uniform in sigma: pi_le at k=5,10,20,40", cu[[5, 10, 20, 40]].round(4), "mean suffix", np.sum(wu * (Lb - np.arange(len(wu)))))
print("uniform in k: mean suffix", np.mean(Lb - np.arange(len(pi))))
print("steps per decade of sigma among noisy", len(noisy_b) / math.log10(sig[0] / sig[noisy_b[-1]]))
