"""Exp239: skip list search cost vs promotion probability p.
Theory: total cost ~ ((1/p)/ln(1/p)) ln n; coefficient equal at p=1/2,1/4,
minimized at p=1/e. Levels geometric: P(level>=k)=p^k."""
import bisect
import math
import sys

import numpy as np


def make_levels(n, p, rng):
    return rng.geometric(1.0 - p, size=n) - 1


def search_costs(levels, targets):
    """Forward moves + level drops, searching for each target index."""
    maxlev = int(levels.max())
    lists = [np.flatnonzero(levels >= lev).tolist() for lev in range(maxlev + 1)]
    totals, fwds = [], []
    for t in targets:
        t = int(t)
        pos = -1
        fwd = 0
        for lev in range(maxlev, -1, -1):
            lst = lists[lev]
            hi = bisect.bisect_left(lst, t)       # first index >= t
            lo = bisect.bisect_right(lst, pos)    # first index > pos
            if hi > lo:
                fwd += hi - lo
                pos = lst[hi - 1]
        totals.append(fwd + maxlev)  # drops from maxlev to 0
        fwds.append(fwd)
    return np.array(totals, float), np.array(fwds, float), maxlev


def condition(n, p, nlists=20, searches=2000, seed=20261227):
    rng = np.random.default_rng(seed)
    tot_all, fwd_all, maxlevs, ptrs = [], [], [], []
    list_means = []
    for _ in range(nlists):
        levels = make_levels(n, p, rng)
        targets = rng.integers(0, n, size=searches)
        tot, fwd, ml = search_costs(levels, targets)
        tot_all.append(tot); fwd_all.append(fwd)
        maxlevs.append(ml); ptrs.append(float(np.mean(levels + 1)))
        list_means.append(float(tot.mean()))
    tot = np.concatenate(tot_all); fwd = np.concatenate(fwd_all)
    lm = np.array(list_means)
    return dict(n=n, p=p, mean=float(tot.mean()),
                se=float(lm.std(ddof=1) / math.sqrt(len(lm))),
                median=float(np.median(tot)), sd=float(tot.std()),
                fwd=float(fwd.mean()), maxlev=float(np.mean(maxlevs)),
                maxlev_sd=float(np.std(maxlevs, ddof=1)),
                ptr=float(np.mean(ptrs)))


def main():
    smoke = "--smoke" in sys.argv
    if smoke:
        r = condition(2000, 0.5, nlists=3, searches=200, seed=1)
        print("smoke", r); return
    base = None
    for p in [0.5, 0.25, 1 / math.e, 0.1]:
        r = condition(100000, p)
        if base is None:
            base = r["mean"]
        print(f"n=100000 p={p:.4f} mean={r['mean']:.3f} se={r['se']:.3f} "
              f"median={r['median']:.1f} sd={r['sd']:.3f} fwd={r['fwd']:.3f} "
              f"maxlev={r['maxlev']:.3f} maxlev_sd={r['maxlev_sd']:.3f} "
              f"ptr={r['ptr']:.4f} ratio_vs_p50={r['mean']/base:.4f} "
              f"coef={r['mean']/math.log(100000):.3f} theory_coef={(1/p)/math.log(1/p):.3f}")
    r = condition(100000, 0.5, seed=777)
    print(f"altseed p=0.5 mean={r['mean']:.3f} se={r['se']:.3f}")
    r = condition(1000, 0.5)
    print(f"robust n=1000 p=0.5 mean={r['mean']:.3f} se={r['se']:.3f} "
          f"ratio_vs_n100k={r['mean']/base:.4f} maxlev={r['maxlev']:.3f}")


if __name__ == "__main__":
    main()
