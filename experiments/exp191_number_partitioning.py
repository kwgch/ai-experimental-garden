#!/usr/bin/env python3
"""exp191: optimal number-partitioning discrepancy is exponentially small.

For x_i iid Uniform(0,1), D = min_eps |sum eps_i x_i| over 2^n sign
vectors (2^(n-1) pairs).  The expected number of pairs with |S| < t is
t * 2^n * f(0), where f is the density at 0 of sum eps_i x_i with random
signs: eps_i x_i ~ Uniform(-1,1), variance 1/3 each, so
f(0) ~ sqrt(3/(2 pi n)) and the Poisson rate gives
  E[D] ~ sqrt(2 pi n/3) 2^-n,   Y := D/(sqrt(n) 2^-n), E[Y] ~ 1.447,
median Y ~ ln2 * 1.447 = 1.003, sd/mean ~ 1 (exponential shape).
The constant depends on E[x^2], not Var(x): eps*x has variance E[x^2].
  Exp(1):            E[x^2]=2    -> E[Y] = sqrt(4 pi) = 3.545
  1+U(-1/2,1/2):     E[x^2]=13/12 -> E[Y] = 2.609 (same Var as U(0,1))
Alternative mechanisms: (a) D at the typical signed-sum scale
sqrt(n/12) or the greedy scale 1/n -- Y would be astronomically larger;
(b) Var(x) determines the constant -- then the shifted uniform would
match U(0,1) at 1.447.
Robustness: discrete x in {1..100}/100 -- the lattice spacing 0.01 dwarfs
the continuous scale (~1e-8 at n=28), so D is 0 or 0.01 by total parity.
Comparator: Karmarkar-Karp differencing, polynomial scale only.
Centre check: position count is 2^(n-1) sign pairs; D's mean, median, sd
and tail are reported separately (exponential shape: mean >> median
ratio ln2, sd = mean).
"""
import argparse
import heapq
import math
import statistics as st

import numpy as np

THEORY_Y = math.sqrt(2.0 * math.pi / 3.0)  # 1.4472


def subset_sums(x):
    sums = np.zeros(1, dtype=np.float64)
    for v in x:
        sums = np.concatenate([sums, sums + float(v)])
    return sums


def optimal_discrepancy(x):
    """min |total - 2s| over subset sums s, meet-in-the-middle."""
    x = np.asarray(x, dtype=np.float64)
    half = len(x) // 2
    a = subset_sums(x[:half])
    b = np.sort(subset_sums(x[half:]))
    target = x.sum() / 2.0 - a
    idx = np.searchsorted(b, target)
    best = np.inf
    for cand in (idx - 1, idx):
        ok = (cand >= 0) & (cand < len(b))
        if ok.any():
            d = np.abs(x.sum() - 2.0 * (a[ok] + b[cand[ok]]))
            best = min(best, float(d.min()))
    return best


def brute_discrepancy(x):
    x = list(x)
    best = math.inf
    for mask in range(1 << len(x)):
        s = sum(v for i, v in enumerate(x) if mask >> i & 1)
        best = min(best, abs(sum(x) - 2.0 * s))
    return best


def kk_discrepancy(x):
    """Karmarkar-Karp differencing: repeatedly replace two largest by diff."""
    heap = [-float(v) for v in x]
    heapq.heapify(heap)
    while len(heap) > 1:
        a = -heapq.heappop(heap)
        b = -heapq.heappop(heap)
        heapq.heappush(heap, -(a - b))
    return -heap[0] if heap else 0.0


def draw(kind, n, rng):
    if kind == "uniform":
        return rng.random(n)
    if kind == "exp":
        return rng.exponential(1.0, n)
    if kind == "shifted":
        return 1.0 + rng.uniform(-0.5, 0.5, n)
    if kind == "discrete":
        return rng.integers(1, 101, n).astype(np.float64) / 100.0
    raise ValueError(kind)


def run(kind, n, trials, rng, kk=False):
    ds = np.empty(trials)
    kks = np.empty(trials) if kk else None
    for t in range(trials):
        x = draw(kind, n, rng)
        ds[t] = optimal_discrepancy(x)
        if kk:
            kks[t] = kk_discrepancy(x)
    scale = math.sqrt(n) * 2.0 ** (-n)
    y = ds / scale
    out = {
        "kind": kind, "n": n, "trials": trials,
        "mean_D": float(ds.mean()), "median_D": float(np.median(ds)),
        "mean_Y": float(y.mean()), "median_Y": float(np.median(y)),
        "sd_Y": float(y.std(ddof=1)),
        "se_mean_Y": float(y.std(ddof=1) / math.sqrt(trials)),
        "p_Y_gt_4.34": float((y > 4.34).mean()),
        "p_D_zero": float((ds == 0.0).mean()),
    }
    if kk:
        out["kk_median_D"] = float(np.median(kks))
        out["kk_mean_D"] = float(kks.mean())
        out["kk_over_opt_median_ratio"] = float(
            np.median(kks) / max(np.median(ds), 1e-300))
    return out


def fmt(r):
    return " ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in r.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    s = 0.05 if args.smoke else 1.0
    rng = np.random.default_rng(191)
    print(f"theory_Y={THEORY_Y:.6f} theory_median_Y={math.log(2)*THEORY_Y:.6f}")
    for kind, n, trials, kk in [
        ("uniform", 20, int(4000 * s) + 10, False),
        ("uniform", 28, int(2000 * s) + 10, False),
        ("uniform", 36, int(400 * s) + 5, True),
        ("exp", 28, int(1500 * s) + 10, False),
        ("shifted", 28, int(1500 * s) + 10, False),
        ("discrete", 28, int(1000 * s) + 10, False),
    ]:
        print(fmt(run(kind, n, trials, rng, kk=kk)), flush=True)
    rng2 = np.random.default_rng(191191)
    print("altseed", fmt(run("uniform", 28, int(1000 * s) + 10, rng2)),
          flush=True)


if __name__ == "__main__":
    main()
