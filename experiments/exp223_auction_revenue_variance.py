"""exp223: auction formats - revenue equivalence in mean, not in variance.

Symmetric IPV, values iid. Equilibrium bids:
  uniform[0,1], n bidders: FP b=(n-1)/n v, SP truthful, AP b=(n-1)/n v^n.
  V=U^2 (F(v)=sqrt(v)), n=5: FP b=2v/3, SP truthful.
Alternative: format changes mean revenue / variances comparable.
Centre check: bidder count n, order statistics, mean/median/sd split.
"""
import sys

import numpy as np


def stats(x):
    return float(x.mean()), float(np.median(x)), float(x.std(ddof=1))


def run_uniform(n, trials, rng):
    v = rng.random((trials, n))
    srt = np.sort(v, axis=1)
    vmax, v2 = srt[:, -1], srt[:, -2]
    c = (n - 1) / n
    fp_rev = c * vmax
    sp_rev = v2
    ap_bids = c * v ** n
    ap_rev = ap_bids.sum(axis=1)
    winner_bid_ap = c * vmax ** n
    return {
        "fp_rev": fp_rev, "sp_rev": sp_rev, "ap_rev": ap_rev,
        "fp_surplus": vmax - fp_rev, "sp_surplus": vmax - v2,
        "ap_loser_pay": ap_rev - winner_bid_ap, "ap_winner_bid": winner_bid_ap,
        "naive_fp_rev": vmax,
    }


def run_power(trials, rng):
    # V = U^2, n=5, FP bid 2v/3
    v = rng.random((trials, 5)) ** 2
    srt = np.sort(v, axis=1)
    return {"fp_rev": (2 / 3) * srt[:, -1], "sp_rev": srt[:, -2]}


def report(label, d):
    print(label)
    for k, x in d.items():
        m, med, sd = stats(x)
        se = sd / np.sqrt(len(x))
        print(f"  {k}: mean={m:.5f} (SE {se:.5f}) median={med:.5f} sd={sd:.5f}")


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    trials = int(200000 * scale)
    rng = np.random.default_rng(223001)
    d5 = run_uniform(5, trials, rng)
    report(f"n=5 uniform trials={trials}", d5)
    print(f"  sd ratios AP/FP={d5['ap_rev'].std()/d5['fp_rev'].std():.4f} "
          f"SP/FP={d5['sp_rev'].std()/d5['fp_rev'].std():.4f} "
          f"surplus sd SP/FP={d5['sp_surplus'].std()/d5['fp_surplus'].std():.4f}")
    # second seed for headline means
    d5b = run_uniform(5, trials, np.random.default_rng(223002))
    print("  seed2 means fp/sp/ap:",
          *[f"{d5b[k].mean():.5f}" for k in ("fp_rev", "sp_rev", "ap_rev")])
    for n in (2, 10):
        d = run_uniform(n, trials, np.random.default_rng(223100 + n))
        report(f"n={n} uniform", {k: d[k] for k in ("fp_rev", "sp_rev", "ap_rev")})
    dp = run_power(trials, np.random.default_rng(223200))
    report("n=5 V=U^2", dp)


if __name__ == "__main__":
    main()
