"""Which build_sa correlation kernel best describes ERA5? The evidence for its default.

    python3 scripts/provenance/compare_sa_kernels.py          # numpy only, ~15 s, offline

Uses only the training checkpoints that build_era5_climatology.py leaves in
~/.cache/IRSounderLBL/era5_climatology/segment_*.npz. No kernel arm is fitted
to a regime unless labelled so, hence no held-out data is needed.

score = nll/n = (tr(Sa^-1 S) + logdet Sa)/n, S = sample covariance about its own mean.
Lower is better. `excess` subtracts the floor (Sa = S), so it is KL divergence x 2/n.
build_sa has no cross-field terms, so each field is scored separately.
"""
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import build_era5_climatology as gen  # noqa: E402

STATE = gen.DEFAULT_STATE_DIR
LEV = np.array([1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 700, 650, 600, 550,
                500, 450, 400, 350, 300, 250, 225, 200, 175, 150, 125, 100, 70, 50, 30, 20,
                10, 7, 5, 3, 2, 1], float)
FLOOR = {c: p for c, p, _ in gen.SURFACE_CLASSES}
KERN = {
    "matern52": lambda r: (1 + 5**.5*r + 5*r*r/3)*np.exp(-5**.5*r),
    "matern32": lambda r: (1 + 3**.5*r)*np.exp(-3**.5*r),
    "exponential": lambda r: np.exp(-r),
}
FIELDS = ("T", "lnH2O", "lnO3")
SIG0 = dict(T=2.0, lnH2O=0.5, lnO3=0.5)
LGRID = np.round(np.geomspace(0.15, 8, 33), 3)
JIT = (0.0, 1e-6, 1e-4, 1e-3, 1e-2, 3e-2)

def score(Sa, S):
    try:
        L = np.linalg.cholesky(Sa)
    except np.linalg.LinAlgError:
        return np.inf
    X = np.linalg.solve(L, np.linalg.solve(L, S).T)
    return (np.trace(X) + 2*np.log(np.diag(L)).sum())/len(S)

def prior(x, sig, kern, L, jit):
    C = KERN[kern](np.abs(x[:, None]-x[None, :])/L)
    C[np.diag_indices_from(C)] *= 1 + jit
    return C*np.outer(sig, sig)

def load():
    acc = {}
    for path in sorted(glob.glob(os.path.join(STATE, "segment_*.npz"))):
        with np.load(path) as z:
            for key in gen.REGIMES:
                n = len(LEV[LEV <= FLOOR[key[2]]])
                a = gen.Accumulator.from_arrays(z, gen.regime_name(key), 3*n+1, n)
                acc[key].merge(a) if key in acc else acc.__setitem__(key, a)
    shipped = {re.search(r"clim_(.*)\.csv", f).group(1)
               for f in glob.glob(os.path.join(REPO, "data/climatology/*.csv"))}
    return {k: a for k, a in acc.items() if gen.regime_name(k) in shipped}

def main():
    acc = load()
    print(len(acc), "regimes")
    for thin in (1, 2):
        print(f"\n######## every {thin} level(s)")
        R = {}
        for key, a in acc.items():
            m = a.s1/a.n
            cov = (a.s2 - a.n*np.outer(m, m))/(a.n-1); cov = (cov+cov.T)/2
            p = LEV[LEV <= FLOOR[key[2]]]; n = len(p); x = np.log(p)[::thin]
            for i, f in enumerate(FIELDS):
                s = slice(i*n, (i+1)*n)
                S = cov[s, s][::thin, ::thin]
                R[key, f] = (x, S, np.sqrt(np.diag(S)), score(S, S))
        low = [k for k in acc if k[2] == "low"]
        for f in FIELDS:
            print(f"\n== {f}: median excess nll/n over {len(acc)} regimes "
                  f"(low class only in brackets)")
            def arm(kern, L, jit, sig):
                return {k: score(prior(R[k, f][0], np.full(len(R[k, f][0]), SIG0[f]) if sig == "flat"
                                       else R[k, f][2], kern, L, jit), R[k, f][1]) - R[k, f][3]
                        for k in acc}
            med = lambda e, ks=None: np.median([e[k] for k in (ks or e)])
            for sig in ("flat", "clim"):
                for jit in (0.0, 1e-6):
                    es = {kn: arm(kn, 1.0, jit, sig) for kn in KERN}
                    best = [min(KERN, key=lambda q: es[q][k]) for k in acc]
                    print(f"  L=1 sig={sig:4} jit={jit:<6g} " + "  ".join(
                        f"{kn} {med(es[kn]):9.3f} [{med(es[kn], low):9.3f}] wins {best.count(kn):2d}"
                        for kn in KERN))
            print("  one L and jitter for all regimes, chosen by median (clim sigma):")
            for kn in KERN:
                for jits in ((0.0,), JIT):
                    c = [(med(arm(kn, L, j, "clim")), L, j) for L in LGRID for j in jits]
                    b = min(c); e = arm(kn, b[1], b[2], "clim")
                    v = list(e.values())
                    cnd = np.linalg.cond(prior(R[low[0], f][0], np.ones(len(R[low[0], f][0])), kn, b[1], b[2]))
                    print(f"    {kn:12} jit {'free' if len(jits)>1 else '0   '} -> L={b[1]:<6g} jit={b[2]:<6g} "
                          f"excess {b[0]:7.3f} (IQR {np.percentile(v,25):.3f}-{np.percentile(v,75):.3f}) cond {cnd:.1e}")
if __name__ == "__main__":
    main()
