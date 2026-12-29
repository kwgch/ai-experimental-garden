"""exp465: hedged requests -- p99 gain vs tail heaviness, and total work.

Duplicate sent after delay d if first copy still running; loser cancelled.
Hedged survival for t>=d: surv(t)*surv(t-d) (independent copies).
Centers script-checked analytically before recording predictions:
  exp(mean1)      d=median p99 ratio 1.74, work ratio 1.00
  Pareto(a=1.5,median1) d=median ratio 3.92, d=p90 ratio 2.87 (extra .10),
                  work ratio 0.82 (E[work]=1.554, E[S]=1.89 analytic)
  lognormal(s=2)  d=median ratio 7.78
Alternative mechanism: identical-copy correlation rho collapses the gain
(rho=0.5 -> ratio 1.56, rho=0.9 -> 1.07 for Pareto).
Work ratio denominator uses analytic E[S]: for Pareto a=1.5 the sample
mean has infinite variance and would corrupt the ratio (mean vs median
check). Numerator E[work] has tail a*2=3, finite variance.
"""
import math, random, statistics

def sampler(name, rng):
    if name == "exp":
        return lambda: rng.expovariate(1.0)
    if name.startswith("pareto"):
        a = float(name[6:]); xm = 2 ** (-1.0 / a)
        return lambda: xm * rng.random() ** (-1.0 / a)
    if name.startswith("ln"):
        s = float(name[2:])
        return lambda: math.exp(s * rng.gauss(0.0, 1.0))
    raise ValueError(name)

# analytic median, p90, E[S]
PARAMS = {
    "exp":       (math.log(2), math.log(10), 1.0),
    "pareto1.5": (1.0, 2.924, 1.5 * 2 ** (-2/3) / 0.5),
    "pareto2.5": (1.0, 1.904, 2.5 * 2 ** (-0.4) / 1.5),
    "ln1":       (1.0, 3.602, math.exp(0.5)),
    "ln2":       (1.0, 12.976, math.exp(2.0)),
}

def quantile(sorted_xs, q):
    return sorted_xs[min(len(sorted_xs) - 1, int(q * len(sorted_xs)))]

def run(name, n=300_000, seeds=(1, 2, 3)):
    med, p90, es = PARAMS[name]
    out = {}
    for dname, d in (("median", med), ("p90", p90)):
        ratios, works, extras, p50chg = [], [], [], []
        for seed in seeds:
            rng = random.Random(hash((name, seed)) & 0xffffffff)
            draw = sampler(name, rng)
            s1 = [draw() for _ in range(n)]
            s2 = [draw() for _ in range(n)]
            hedged = [a if a <= d else min(a, d + b) for a, b in zip(s1, s2)]
            work = [h + (h - d if a > d else 0.0) for a, h in zip(s1, hedged)]
            ss, hh = sorted(s1), sorted(hedged)
            ratios.append(quantile(ss, 0.99) / quantile(hh, 0.99))
            works.append(statistics.fmean(work) / es)
            extras.append(sum(1 for a in s1 if a > d) / n)
            p50chg.append(abs(quantile(hh, 0.5) / quantile(ss, 0.5) - 1))
        out[dname] = dict(d=round(d, 3), p99_ratio=round(statistics.median(ratios), 3),
                          ratio_spread=[round(min(ratios), 3), round(max(ratios), 3)],
                          work_ratio=round(statistics.median(works), 3),
                          extra=round(statistics.median(extras), 3),
                          p50_change=round(max(p50chg), 4))
    return out

def correlated(rho, n=300_000, seeds=(1, 2, 3)):
    """Pareto1.5, d=median; with prob rho second copy is identical to first
    (started at d, so its remaining time is S-d, completion = S)."""
    ratios = []
    for seed in seeds:
        rng = random.Random(1000 + seed)
        draw = sampler("pareto1.5", rng)
        s1 = [draw() for _ in range(n)]
        hedged = []
        for a in s1:
            if a <= 1.0:
                hedged.append(a)
            elif rng.random() < rho:
                hedged.append(a)
            else:
                hedged.append(min(a, 1.0 + draw()))
        ratios.append(quantile(sorted(s1), 0.99) / quantile(sorted(hedged), 0.99))
    return round(statistics.median(ratios), 3)

def main():
    for name in PARAMS:
        print(name, run(name), flush=True)
    for rho in (0.5, 0.9):
        print("pareto1.5 identical-copy rho", rho, "p99_ratio", correlated(rho), flush=True)

if __name__ == "__main__":
    main()
