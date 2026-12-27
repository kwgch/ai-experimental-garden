"""Exp243: mean-field MST on complete graph with iid edge weights.

Theory: U[0,1] total weight -> zeta(3)=1.20206 (Frieze).
Alternative mechanisms: sum of per-node min edges /2 (~0.5) determines total;
weight mean determines total (Exp(1) would double); sd stays O(1).
Robustness: F(w)~w^alpha near 0 => total ~ n^(1-1/alpha).
Prim's algorithm O(n^2) with numpy; degrees from parent array.
"""
import math
import statistics
import sys

import numpy as np


def prim(W):
    """W symmetric n x n, zero diag. Return (total, max_edge, degrees, min_sum)."""
    n = W.shape[0]
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    dist = W[0].copy()
    parent = np.zeros(n, dtype=int)
    total = 0.0
    max_edge = 0.0
    degrees = np.zeros(n, dtype=int)
    for _ in range(n - 1):
        d = np.where(in_tree, np.inf, dist)
        v = int(np.argmin(d))
        w = float(dist[v])
        total += w
        max_edge = max(max_edge, w)
        degrees[v] += 1
        degrees[parent[v]] += 1
        in_tree[v] = True
        better = W[v] < dist
        parent = np.where(better, v, parent)
        dist = np.where(better, W[v], dist)
    # per-node min incident edge (exclude diag via inf)
    Wm = W.copy()
    np.fill_diagonal(Wm, np.inf)
    min_sum = float(Wm.min(axis=1).sum())
    return total, max_edge, degrees, min_sum


def make_W(n, rng, kind):
    if kind == "uniform":
        A = rng.random((n, n))
    elif kind == "exp":
        A = rng.exponential(size=(n, n))
    elif kind == "sqrtU":
        A = np.sqrt(rng.random((n, n)))
    elif kind == "U2":
        A = rng.random((n, n)) ** 2
    else:
        raise ValueError(kind)
    W = np.triu(A, 1)
    W = W + W.T
    return W


def condition(n, trials, seed, kind="uniform"):
    rng = np.random.default_rng(seed)
    totals, maxes, leaf_frac, max_deg, ratios = [], [], [], [], []
    for _ in range(trials):
        W = make_W(n, rng, kind)
        total, max_edge, degrees, min_sum = prim(W)
        totals.append(total)
        maxes.append(n * max_edge)
        leaf_frac.append(float((degrees == 1).mean()))
        max_deg.append(int(degrees.max()))
        ratios.append(total / (min_sum / 2))
    def stats(xs):
        m = statistics.fmean(xs)
        sd = statistics.pstdev(xs)
        return m, sd, sd / math.sqrt(len(xs)), statistics.median(xs)
    tm, tsd, tse, tmed = stats(totals)
    mm, msd, mse, mmed = stats(maxes)
    lm, lsd, lse, _ = stats(leaf_frac)
    dm, dsd, dse, _ = stats(max_deg)
    rm, rsd, rse, _ = stats(ratios)
    print(f"n={n} kind={kind} trials={trials} seed={seed} "
          f"total_mean={tm:.5f} total_sd={tsd:.5f} total_se={tse:.5f} total_median={tmed:.5f} "
          f"n_maxedge_mean={mm:.4f} se={mse:.4f} median={mmed:.4f} sd={msd:.4f} "
          f"leaf_frac={lm:.4f} se={lse:.4f} max_deg_mean={dm:.3f} se={dse:.3f} "
          f"ratio_minbound={rm:.4f} se={rse:.4f}", flush=True)
    return dict(total_mean=tm, total_sd=tsd, total_se=tse)


def main():
    if "--smoke" in sys.argv:
        condition(100, 20, seed=1)
        condition(100, 20, seed=2, kind="sqrtU")
        return
    condition(1000, 400, seed=20261227)
    condition(1000, 200, seed=777)          # alt seed
    condition(250, 800, seed=20261227)
    condition(1000, 300, seed=20261227, kind="exp")
    condition(1000, 200, seed=20261227, kind="sqrtU")
    condition(250, 400, seed=20261227, kind="sqrtU")
    condition(1000, 300, seed=20261227, kind="U2")


if __name__ == "__main__":
    main()
