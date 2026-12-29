"""exp466 follow-up to exp465: when does hedging defeat itself?

No-cancel: work ratio = 1 + P(S>d) = 1.5 at d=median (both distributions).
Cancel delay c: loser runs c extra; Pareto work ratio 0.82 + c*0.5/1.89,
break-even c~0.67; c=1 -> 1.09.
Load feedback scaling 1/(1-rho): no-cancel break-even rho0 solves
(1-r)/(1-1.5r) = p99_ratio -> Pareto ~0.60, exp ~0.46.
With cancel (work ratio 0.82) feedback amplifies: rho0=0.8 Pareto net
p99 ratio ~6.7. Robustness: misspecified d across distributions.
Reuses exp465 sampler/PARAMS/quantile.
"""
import os, sys, random, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp465_hedged_requests import sampler, PARAMS, quantile

def work_ratios(name, n=400_000, seeds=(1, 2, 3)):
    med, p90, es = PARAMS[name]
    d = med
    res = {k: [] for k in ("cancel0", "c0.5", "c1", "c2", "nocancel")}
    for seed in seeds:
        rng = random.Random(5000 + seed)
        draw = sampler(name, rng)
        s1 = [draw() for _ in range(n)]
        s2 = [draw() for _ in range(n)]
        for k in res:
            tot = 0.0
            for a, b in zip(s1, s2):
                if a <= d:
                    tot += a
                elif k == "nocancel":
                    tot += a + b
                else:
                    h = min(a, d + b)
                    c = float(k[1:]) if k != "cancel0" else 0.0
                    tot += h + (h - d) + c
            res[k].append(tot / n / es)
    return {k: round(statistics.median(v), 3) for k, v in res.items()}

def breakeven_rho(p99_ratio, work_ratio):
    # (1-r)/(1-work_ratio*r) = p99_ratio  ->  r = (R-1)/(R*work_ratio-1)
    return (p99_ratio - 1) / (p99_ratio * work_ratio - 1)

def misspecified(actual, d, n=300_000, seeds=(1, 2, 3)):
    ratios, extras = [], []
    for seed in seeds:
        rng = random.Random(9000 + seed)
        draw = sampler(actual, rng)
        s1 = [draw() for _ in range(n)]
        s2 = [draw() for _ in range(n)]
        hedged = [a if a <= d else min(a, d + b) for a, b in zip(s1, s2)]
        ratios.append(quantile(sorted(s1), 0.99) / quantile(sorted(hedged), 0.99))
        extras.append(sum(1 for a in s1 if a > d) / n)
    return round(statistics.median(extras), 3), round(statistics.median(ratios), 3)

def main():
    for name in ("pareto1.5", "exp"):
        print(name, "work_ratios d=median", work_ratios(name), flush=True)
    # analytic p99 ratios from exp465 derivation
    for name, ratio in (("pareto1.5", 3.92), ("exp", 1.74)):
        print(name, "nocancel breakeven rho0", round(breakeven_rho(ratio, 1.5), 3), flush=True)
    # cancel amplification, Pareto rho0=0.8, work ratio 0.822
    net = 3.92 * (1 - 0.8 * 0.822) / (1 - 0.8)
    print("pareto cancel rho0=0.8 net p99 ratio", round(net, 3), flush=True)
    print("misspec d=exp_p90(2.303) on pareto1.5 extra,ratio",
          misspecified("pareto1.5", 2.303), flush=True)
    print("misspec d=pareto_p90(2.924) on exp extra,ratio",
          misspecified("exp", 2.924), flush=True)

if __name__ == "__main__":
    main()
