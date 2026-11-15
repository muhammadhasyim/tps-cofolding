"""One-dimensional Algorithm 18, seed-space proposals, and OPES deposits."""
from dataclasses import dataclass
import numpy as np
from numba import njit
from scipy.special import ndtr


def schedule(c, steps=None, sigma_max=None):
    n = steps or c['steps']
    top = sigma_max or c['sigma_max']
    s = np.r_[np.linspace(top**(1/c['schedule_power']),
                         c['sigma_min']**(1/c['schedule_power']), n)**c['schedule_power'], 0.]
    t = s[:-1]*(1+c['churn']*(s[1:] > c['churn_cutoff']))
    nu = c['noise_scale']**2*(t*t-s[:-1]**2)
    return s, t, nu


def log_density(x, sigma=0., a=2., v=.5):
    q = v+np.asarray(sigma)**2
    return np.logaddexp(-(np.asarray(x)-a)**2/(2*q),
                        -(np.asarray(x)+a)**2/(2*q))-np.log(2)-.5*np.log(2*np.pi*q)


def analytic_score(x, sigma, a=2., v=.5):
    q = v+np.asarray(sigma)**2
    return (-np.asarray(x)+a*np.tanh(a*np.asarray(x)/q))/q


@njit(cache=True)
def generate(x0, z, s, t, nu, eta, m, a=2., v=.5):
    n, steps = z.shape
    paths = np.empty((n, steps+1)); paths[:, 0] = x0
    eps = np.zeros((n, steps)); directions = np.zeros((n, steps))
    for r in range(n):
        prev = 0.
        for j in range(steps):
            d = nu[j]*prev
            e = m*d+np.sqrt(nu[j])*z[r,j]
            y = paths[r,j]+e
            q = v+t[j]*t[j]
            u = (-y+a*np.tanh(a*y/q))/q
            paths[r,j+1] = y+eta*(t[j]-s[j+1])*t[j]*u
            eps[r,j] = e; directions[r,j] = d
            prev = u
    return paths, eps, directions


@njit(cache=True)
def propose(paths, eps, directions, z, k, rho, s, t, nu, eta, m, a=2., v=.5):
    """pCN in the replica's standardized innovations, retaining the prefix."""
    out = paths.copy(); eout = eps.copy(); dout = directions.copy()
    for r in range(len(paths)):
        prev = 0.
        if k > 0:
            y = paths[r,k-1]+eps[r,k-1]
            q = v+t[k-1]*t[k-1]
            prev = (-y+a*np.tanh(a*y/q))/q
        for j in range(k, len(t)):
            d = nu[j]*prev
            e = 0.
            if nu[j] > 0:
                oldxi = (eps[r,j]-m*directions[r,j])/np.sqrt(nu[j])
                xi = rho*oldxi+np.sqrt(1-rho*rho)*z[r,j]
                e = m*d+np.sqrt(nu[j])*xi
            y = out[r,j]+e
            q = v+t[j]*t[j]
            u = (-y+a*np.tanh(a*y/q))/q
            out[r,j+1] = y+eta*(t[j]-s[j+1])*t[j]*u
            eout[r,j] = e; dout[r,j] = d; prev = u
    return out, eout, dout


def statistics(eps, directions, nu):
    active = nu > 0
    E = np.sum(eps[...,active]**2/nu[active], axis=-1)
    L = np.sum(eps[...,active]*directions[...,active]/nu[active], axis=-1)
    Q = np.sum(directions[...,active]**2/nu[active], axis=-1)
    return np.stack((E,L,Q), axis=-1)


def log_weight(stats, gamma):
    m = gamma-1.
    return -m*stats[...,1]+.5*m*m*stats[...,2]


def exchange_log_ratio(si, sj, gi, gj, bi_i=0., bi_j=0., bj_i=0., bj_j=0.):
    # log [mu_i(Omega_j) mu_j(Omega_i) / mu_i(Omega_i) mu_j(Omega_j)]
    return (log_weight(si,gi)+log_weight(sj,gj)-log_weight(sj,gi)-log_weight(si,gj)
            -bi_j-bj_i+bi_i+bj_j)


@dataclass
class Bank:
    c: dict

    def __post_init__(self):
        self.grid = np.linspace(self.c['grid_min'],self.c['grid_max'],self.c['grid_points'])
        self.centers = np.array([]); self.widths = np.array([]); self.heights = np.array([])
        self.total_weight = 0.; self.count = 0; self.mean = 0.; self.m2 = 0.
        self.lo = np.inf; self.hi = -np.inf
        self.V = np.zeros_like(self.grid); self.P = np.zeros_like(self.grid); self.Z = 1.
        gamma = float(self.c['opes_gamma'])  # JSON uses the string 'inf' for the flat-target limit.
        if np.isnan(gamma) or gamma <= 1:
            raise ValueError('OPES gamma must exceed one or be infinity')
        self.kappa = 1-1/gamma
        self.floor = np.exp(-self.c['opes_barrier']/self.kappa)
        self.events = []

    def bias(self, x):
        # Outside the grid use the limiting floor, not constant endpoint extrapolation.
        return np.interp(x,self.grid,self.V,left=-self.c['opes_barrier'],right=-self.c['opes_barrier'])

    def snapshot(self):
        return dict(centers=self.centers.copy(), widths=self.widths.copy(), heights=self.heights.copy(),
                    total_weight=self.total_weight, Z=self.Z, V=self.V.copy(), P=self.P.copy())

    def rebuild(self):
        if not len(self.centers): return
        kernels = np.exp(-.5*((self.grid[:,None]-self.centers)/self.widths)**2)/(np.sqrt(2*np.pi)*self.widths)
        self.P = kernels@self.heights/max(self.total_weight,1e-300)
        # Integrate each Gaussian over the explored interval exactly.
        z = np.sum(self.heights*(ndtr((self.hi-self.centers)/self.widths)-
                                 ndtr((self.lo-self.centers)/self.widths)))/max(self.total_weight,1e-300)
        self.Z = max(self.c['z_floor'],z)
        self.V = self.kappa*np.log(self.P/self.Z+self.floor)

    def deposit(self, samples, prebias, round_index):
        for r,(x,b) in enumerate(zip(samples,prebias)):
            before = self.snapshot()
            self.count += 1
            d=x-self.mean; self.mean += d/self.count; self.m2 += d*(x-self.mean)
            sd = np.sqrt(self.m2/max(1,self.count-1))
            bw = max(self.c['bandwidth_floor'],1.06*sd*self.count**(-.2))
            # Avoid a vanishing explored interval on the first deposit.
            self.lo = min(self.lo, x-bw); self.hi = max(self.hi, x+bw)
            raw = float(np.exp(b)); self.total_weight += raw
            j = -1
            if len(self.centers):
                dist = np.abs((x-self.centers)/self.widths)
                if dist.min() < self.c['merge_threshold']: j = int(dist.argmin())
            centers, widths, heights = self.centers.copy(),self.widths.copy(),self.heights.copy()
            def trial(h):
                self.centers,self.widths,self.heights = centers.copy(),widths.copy(),heights.copy()
                if j < 0:
                    self.centers=np.r_[self.centers,x]; self.widths=np.r_[self.widths,bw]; self.heights=np.r_[self.heights,h]
                else:
                    oldh=heights[j]; newh=oldh+h
                    mu=(oldh*centers[j]+h*x)/newh
                    var=(oldh*(widths[j]**2+(centers[j]-mu)**2)+h*(bw*bw+(x-mu)**2))/newh
                    self.centers[j]=mu;self.widths[j]=np.sqrt(var);self.heights[j]=newh
                self.rebuild()
            trial(raw)
            # Bound the positive bias increment of an individual deposit by one.
            h=raw
            if len(centers) and np.max(self.V-before['V']) > 1.+1e-10:
                low,high=0.,raw
                for _ in range(30):
                    h=(low+high)/2; trial(h)
                    if np.max(self.V-before['V']) > 1.: high=h
                    else: low=h
                h=low;trial(h)
            if (j >= 0 and not any(ev['merge_index'] >= 0 for ev in self.events) and self.count>24) or (self.count==16):
                self.events.append(dict(round=int(round_index),walker=r,x=float(x),bandwidth=bw,
                                        weight=raw,height=h,merge_index=j,before=before,after=self.snapshot()))
        return self.snapshot()
