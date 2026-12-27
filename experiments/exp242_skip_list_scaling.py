"""Exp242 (follow-up, Uncertainty241): skip-list cost offset vs n.

Exp239 found mean/ln n below theory coef (1/p)/ln(1/p), more so for
small p. Hypothesis: mean = coef*ln n + const(p) + o(1), so the offset
mean - coef*ln n stabilizes and the p=1/2 vs p=1/4 mean gap (~2.06 at
n=100k) persists even though coefficients are equal. Cost definition
inherited from exp239: forward moves + drops from max level.
"""
import bisect
import math
import sys

import numpy as np


def search_costs(levels, targets):
    maxlev = int(levels.max())
    lists = [np.flatnonzero(levels >= lev).tolist() for lev in range(maxlev + 1)]
    totals = []
    for t in targets:
        t = int(t)
        pos = -1
        fwd = 0
        for lev in range(maxlev, -1, -1):
            lst = lists[lev]
            hi = bisect.bisect_left(lst, t)
            lo = bisect.bisect_right(lst, pos)
            if hi > lo:
                fwd += hi - lo
                pos = lst[hi - 1]
        totals.append(fwd + maxlev)
    return np.array(totals, float), maxlev


def condition(n, p, nlists, searches, seed=20261227):
    rng = np.random.default_rng(seed)
    list_means, maxlevs = [], []
    for _ in range(nlists):
        levels = rng.geometric(1.0 - p, size=n) - 1
        targets = rng.integers(0, n, size=searches)
        tot, ml = search_costs(levels, targets)
        list_means.append(float(tot.mean()))
        maxlevs.append(ml)
    lm = np.array(list_means)
    coef = (1.0 / p) / math.log(1.0 / p)
    mean = float(lm.mean())
    return dict(n=n, p=p, mean=mean,
                se=float(lm.std(ddof=1) / math.sqrt(len(lm))),
                coef_emp=mean / math.log(n), coef_theory=coef,
                offset=mean - coef * math.log(n),
                maxlev=float(np.mean(maxlevs)))


def show(r):
    print(f"n={r['n']} p={r['p']:.4f} mean={r['mean']:.3f} se={r['se']:.3f} "
          f"coef_emp={r['coef_emp']:.3f} coef_theory={r['coef_theory']:.3f} "
          f"offset={r['offset']:.3f} maxlev={r['maxlev']:.2f}", flush=True)
    return r


def main():
    if "--smoke" in sys.argv:
        show(condition(4096, 0.5, nlists=3, searches=200, seed=1))
        return
    if "--precision" in sys.argv:
        # post-hoc precision check (disclosed): list-mean SE in the main
        # run was 0.3-0.55, too coarse for offset intervals; more lists.
        for n in (2 ** 18, 2 ** 20):
            for p in (0.5, 0.25):
                show(condition(n, p, nlists=60, searches=500, seed=424242))
        return
    results = {}
    for k in (10, 12, 14, 16, 18, 20):
        n = 2 ** k
        nlists = 20 if k <= 16 else 10
        searches = 2000 if k <= 16 else 1000
        for p in (0.5, 0.25):
            results[(n, p)] = show(condition(n, p, nlists, searches))
    show(condition(2 ** 20, 0.5, nlists=10, searches=1000, seed=777))
    show(condition(2 ** 20, 0.1, nlists=10, searches=1000))
    # phase robustness: n = 3*2^17 (log2 n fractional part log2 1.5)
    show(condition(3 * 2 ** 17, 0.5, nlists=10, searches=1000))
    a, b = results[(2 ** 20, 0.5)], results[(2 ** 20, 0.25)]
    print(f"summary n=2^20 ratio_p25_p50={b['mean']/a['mean']:.4f} "
          f"offset_diff={b['offset']-a['offset']:.3f} "
          f"increment_p50_2^10_to_2^20={a['mean']-results[(2**10,0.5)]['mean']:.3f}")


if __name__ == "__main__":
    main()
