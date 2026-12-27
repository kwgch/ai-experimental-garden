"""exp226 (follow-up, Uncertainty225): auction revenue sd scaling in n.

Uniform[0,1] IPV, n bidders. Equilibrium revenue:
  FP = ((n-1)/n) V_(n), SP = V_(n-1), AP = sum_i ((n-1)/n) v_i^n.
Theory:
  AP bids iid => Var(AP) = n[((n-1)/n)^2/(2n+1) - ((n-1)/(n(n+1)))^2]
    -> 1/2, sd -> 1/sqrt(2) = 0.7071.
  FP sd = ((n-1)/n) sqrt(n/((n+1)^2 (n+2))) ~ 1/n.
  SP/FP sd ratio = sqrt(2n/(n-1)) -> sqrt(2).
  Mean revenue all formats = (n-1)/(n+1) (revenue equivalence).
Alternative: sd ratio saturates at a constant as n grows.
Robustness: risk attitude u(x)=x^alpha, FP bid coeff (n-1)/(n-1+alpha);
  alpha<1 (risk averse) breaks revenue equivalence upward, alpha>1 down.
Centre check: bidder count n, order statistics, mean/median/sd split.
"""
import sys

import numpy as np


def theory_ap_sd(n):
    c = (n - 1) / n
    var = n * (c ** 2 / (2 * n + 1) - ((n - 1) / (n * (n + 1))) ** 2)
    return float(np.sqrt(var))


def theory_fp_sd(n):
    return float(((n - 1) / n) * np.sqrt(n / ((n + 1) ** 2 * (n + 2))))


def fp_coeff(n, alpha=1.0):
    return (n - 1) / (n - 1 + alpha)


def run_uniform(n, trials, rng, chunk=20000):
    fp = np.empty(trials)
    sp = np.empty(trials)
    ap = np.empty(trials)
    c = (n - 1) / n
    done = 0
    while done < trials:
        m = min(chunk, trials - done)
        v = rng.random((m, n))
        top2 = np.partition(v, n - 2, axis=1)[:, -2:]
        vmax = top2.max(axis=1)
        v2 = top2.min(axis=1)
        fp[done:done + m] = c * vmax
        sp[done:done + m] = v2
        ap[done:done + m] = c * np.sum(v ** n, axis=1)
        done += m
    return {"fp": fp, "sp": sp, "ap": ap}


def run_risk_alpha(n, alpha, trials, rng):
    v = rng.random((trials, n))
    top2 = np.partition(v, n - 2, axis=1)[:, -2:]
    return {"fp": fp_coeff(n, alpha) * top2.max(axis=1),
            "sp": top2.min(axis=1)}


def report(label, d):
    print(label)
    for k, x in d.items():
        se = x.std(ddof=1) / np.sqrt(len(x))
        print(f"  {k}: mean={x.mean():.5f} (SE {se:.5f}) "
              f"median={np.median(x):.5f} sd={x.std(ddof=1):.5f}")
    if "ap" in d:
        print(f"  sd ratios AP/FP={d['ap'].std() / d['fp'].std():.3f} "
              f"SP/FP={d['sp'].std() / d['fp'].std():.4f}")


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    trials = int(200000 * scale)
    for n in (20, 50, 100):
        d = run_uniform(n, trials, np.random.default_rng(226000 + n))
        report(f"n={n} trials={trials} theory AP sd={theory_ap_sd(n):.4f} "
               f"FP sd={theory_fp_sd(n):.5f} ratio={theory_ap_sd(n) / theory_fp_sd(n):.2f} "
               f"mean={(n - 1) / (n + 1):.4f}", d)
        if n == 50:
            d2 = run_uniform(n, trials, np.random.default_rng(226500))
            print(f"  seed2 AP/FP sd ratio={d2['ap'].std() / d2['fp'].std():.3f} "
                  f"means fp/sp/ap:", *[f"{d2[k].mean():.5f}" for k in ("fp", "sp", "ap")])
    for alpha in (0.5, 2.0):
        d = run_risk_alpha(5, alpha, trials, np.random.default_rng(226900 + int(alpha * 10)))
        report(f"n=5 u(x)=x^{alpha} FP coeff={fp_coeff(5, alpha):.4f}", d)


if __name__ == "__main__":
    main()
