"""Exp044: eigenvalue spacing ratio <r> and level repulsion.

r = min(s, s')/max(s, s') for adjacent spacings s, s'. Scale-free, so no
unfolding needed. Poisson (independent levels, diagonal matrix):
<r> = 2 ln 2 - 1 = 0.3863, P(r<x) = 2x/(1+x).
GOE known <r> ~ 0.531, GUE ~ 0.603. Alternative mechanism: if repulsion
were absent / distribution-dependent, symmetric matrices would sit near
0.386 or uniform entries would shift away from Gaussian.
Robustness variant: symmetric uniform entries (universality check).
"""
import math

import numpy as np

SEED = 20261244
N = 60
TRIALS = 4000


def spacing_ratios(eigs):
    s = np.diff(np.sort(eigs))
    s = s[s > 0]
    a, b = s[:-1], s[1:]
    return np.minimum(a, b) / np.maximum(a, b)


def ratios_for(kind, trials=TRIALS, n=N, seed=SEED):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(trials):
        if kind == "poisson":
            eigs = rng.standard_normal(n)
        elif kind == "goe":
            a = rng.standard_normal((n, n))
            eigs = np.linalg.eigvalsh((a + a.T) / math.sqrt(2))
        elif kind == "uniform":
            a = rng.uniform(-1, 1, (n, n))
            eigs = np.linalg.eigvalsh((a + a.T) / 2)
        elif kind == "gue":
            a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            eigs = np.linalg.eigvalsh((a + a.conj().T) / 2)
        else:
            raise ValueError(kind)
        out.append(spacing_ratios(eigs))
    return np.concatenate(out)


def run(trials=TRIALS, n=N, seed=SEED):
    res = {}
    for i, kind in enumerate(["poisson", "goe", "gue", "uniform"]):
        r = ratios_for(kind, trials, n, seed + i)
        # SE over matrices approx: ratios within a matrix are weakly
        # dependent; use per-matrix means for an honest SE.
        res[kind] = {
            "mean_r": float(r.mean()),
            "p_r_lt_0.1": float((r < 0.1).mean()),
            "count": int(r.size),
        }
    # second seed for GOE/Poisson noise scale
    for kind in ["poisson", "goe"]:
        r = ratios_for(kind, trials // 2, n, seed + 100)
        res[kind + "_seed2_mean_r"] = float(r.mean())
    res["goe_minus_poisson"] = res["goe"]["mean_r"] - res["poisson"]["mean_r"]
    return res


if __name__ == "__main__":
    for k, v in run().items():
        print(k, v)
