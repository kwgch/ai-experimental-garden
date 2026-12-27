"""Exp238 (follow-up, Uncertainty237): bipartite matching excess
D - max(I_L, I_R) scaling in n at fixed x, p=(ln n + x)/n.
Sparse edge sampling without replacement via unique codes."""
import math
import sys
from collections import deque

import numpy as np


def max_matching_ref(adj, n):
    """Greedy initial matching + Kuhn augmentations for unmatched left.
    Sparse graph with O(1) deficit: far faster than layered HK in Python."""
    pair_v = [-1] * n
    pair_u = [-1] * n
    order = sorted(range(n), key=lambda u: len(adj[u]))
    for u in order:
        for v in adj[u]:
            if pair_v[v] < 0:
                pair_v[v] = u
                pair_u[u] = v
                break
    seen = [0] * n
    stamp = [0]

    def try_augment(u):
        for v in adj[u]:
            if seen[v] == stamp[0]:
                continue
            seen[v] = stamp[0]
            if pair_v[v] < 0 or try_augment(pair_v[v]):
                pair_v[v] = u
                pair_u[u] = v
                return True
        return False

    sys.setrecursionlimit(100000)
    matching = sum(1 for u in range(n) if pair_u[u] >= 0)
    for u in order:
        if pair_u[u] < 0:
            stamp[0] += 1
            if try_augment(u):
                matching += 1
    return matching


def max_matching_fast(left, right, n):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    g = csr_matrix((np.ones(len(left), dtype=np.int8), (left, right)),
                   shape=(n, n))
    match = maximum_bipartite_matching(g, perm_type="column")
    return int(np.sum(match >= 0))



def sample_adj(n, x, rng):
    """G(n,n,p) with p=(ln n+x)/n: edge count ~ Binomial(n^2,p) via
    normal-free Poisson approx is avoided; use binomial then unique pairs."""
    p = (math.log(n) + x) / n
    m = int(rng.binomial(n * n, p))
    codes = np.unique(rng.integers(0, n * n, size=m, dtype=np.int64))
    while len(codes) < m:
        extra = rng.integers(0, n * n, size=2 * (m - len(codes)) + 16,
                              dtype=np.int64)
        codes = np.unique(np.concatenate([codes, extra]))
    rng.shuffle(codes)  # unique() sorts; truncating unshuffled biases left side
    codes = codes[:m]
    left = (codes // n).astype(int)
    right = (codes % n).astype(int)
    deg_l = np.bincount(left, minlength=n)
    deg_r = np.bincount(right, minlength=n)
    i_l = int(np.sum(deg_l == 0))
    i_r = int(np.sum(deg_r == 0))
    return i_l, i_r, left, right


def run(n, x, trials, rng):
    perfect = 0
    deficits = np.empty(trials)
    excess = np.empty(trials)
    for t in range(trials):
        i_l, i_r, left, right = sample_adj(n, x, rng)
        d = n - max_matching_fast(left, right, n)
        deficits[t] = d
        excess[t] = d - max(i_l, i_r)
        perfect += (d == 0)
    pr = perfect / trials
    se_p = math.sqrt(pr * (1 - pr) / trials)
    se_e = excess.std(ddof=1) / math.sqrt(trials)
    theory = (math.log(n) ** 2) * math.exp(-2 * x) / (2 * n)
    print(f"n={n} x={x:+d} trials={trials} perfect={pr:.5f} SE={se_p:.5f} "
          f"deficit_mean={deficits.mean():.4f} deficit_median={np.median(deficits):.0f} "
          f"excess_mean={excess.mean():.5f} excess_SE={se_e:.5f} "
          f"excess_theory={theory:.5f} P(excess>0)={np.mean(excess > 0):.4f}")
    return excess.mean()


def main():
    smoke = "--smoke" in sys.argv
    rng = np.random.default_rng(20261227)
    scale = 0.02 if smoke else 1.0

    def T(v):
        return max(40, int(v * scale))

    for n, trials in ((200, 8000), (800, 3000), (3200, 800)):
        for x in (-1, 0, 1):
            run(n, x, T(trials), rng)
    run(800, 2, T(3000), rng)
    rng2 = np.random.default_rng(777)
    run(3200, 0, T(800), rng2)


if __name__ == "__main__":
    main()
