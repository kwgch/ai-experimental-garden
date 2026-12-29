#!/usr/bin/env python3
"""exp477 transfer A x B: inequality indices on lognormal vs Pareto.

A = measurement/definition decides conclusion (exp302, exp457);
B = summary separation / tail domination (exp365/368).
Bet: at matched Gini, top1% share separates ~2.5x toward Pareto while
Atkinson(eps=2) separates the other way toward lognormal, because
Atkinson is driven by the lower side. Analytic centers + sample check.
"""
import math
import random
import statistics

Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
Z99, Z90 = 2.3263478740408408, 1.2815515655446004


def ln_analytic(s):
    return dict(gini=2 * Phi(s / math.sqrt(2)) - 1,
                atk2=1 - math.exp(-s * s),
                top1=Phi(s - Z99),
                meanmed=math.exp(s * s / 2),
                p90p10=math.exp(2 * Z90 * s))


def pa_analytic(a):
    mean = a / (a - 1)
    ede2 = (a / (a + 1)) ** -1
    return dict(gini=1 / (2 * a - 1),
                atk2=1 - ede2 / mean,
                top1=0.01 ** ((a - 1) / a),
                meanmed=mean / 2 ** (1 / a),
                p90p10=9 ** (1 / a))


def indices(xs):
    """Sample Gini / Atkinson2 / top1% share / mean-median / p90p10."""
    xs = sorted(xs)
    n = len(xs)
    tot = sum(xs)
    cum = sum((i + 1) * x for i, x in enumerate(xs))
    gini = 2 * cum / (n * tot) - (n + 1) / n
    harm = n / sum(1.0 / x for x in xs)          # EDE for eps=2
    atk2 = 1 - harm / (tot / n)
    k = max(1, n // 100)
    top1 = sum(xs[-k:]) / tot
    med = xs[n // 2]
    return dict(gini=gini, atk2=atk2, top1=top1,
                meanmed=(tot / n) / med,
                p90p10=xs[int(0.9 * n)] / xs[int(0.1 * n)])


def sample_ln(rng, s, n):
    return [math.exp(s * rng.gauss(0, 1)) for _ in range(n)]


def sample_pa(rng, a, n):
    return [(1 - rng.random()) ** (-1 / a) for _ in range(n)]


def reps(fn, arg, n=50000, r=40, seed=477):
    rng = random.Random(seed)
    acc = []
    for _ in range(r):
        acc.append(indices(fn(rng, arg, n)))
    return {k: (statistics.mean(d[k] for d in acc),
                statistics.pstdev([d[k] for d in acc])) for k in acc[0]}


def main():
    print("== analytic ==")
    for s in (0.5, 1.0, 1.2, 1.5):
        print("LN", s, {k: round(v, 4) for k, v in ln_analytic(s).items()})
    for a in (3, 2, 1.6, 1.461, 1.2):
        print("PA", a, {k: round(v, 4) for k, v in pa_analytic(a).items()})
    ln1, pa = ln_analytic(1.0), pa_analytic(1.461)
    print(f"matched-Gini top1 ratio PA/LN = {pa['top1']/ln1['top1']:.3f} "
          f"atk2 diff LN-PA = {ln1['atk2']-pa['atk2']:.4f} "
          f"p90p10 ratio LN/PA = {ln1['p90p10']/pa['p90p10']:.3f}")
    ln12, pa16 = ln_analytic(1.2), pa_analytic(1.6)
    print(f"reversal pair gini LN {ln12['gini']:.4f} vs PA {pa16['gini']:.4f}; "
          f"top1 LN {ln12['top1']:.4f} vs PA {pa16['top1']:.4f}")

    print("== sample check n=50000, 40 reps (mean, sd) ==")
    for name, fn, arg in (("LN1.0", sample_ln, 1.0), ("PA1.461", sample_pa, 1.461),
                          ("LN1.5", sample_ln, 1.5), ("PA1.2", sample_pa, 1.2)):
        r = reps(fn, arg)
        print(name, {k: (round(m, 4), round(sd, 4)) for k, (m, sd) in r.items()})

    print("== robustness: interventions on large samples ==")
    rng = random.Random(478)
    n = 400000
    pa_xs = sample_pa(rng, 1.461, n)
    cap = sorted(pa_xs)[int(0.999 * n)]
    print("PA1.461 raw    ", {k: round(v, 4) for k, v in indices(pa_xs).items()})
    print("PA winsor99.9  ", {k: round(v, 4) for k, v in
                               indices([min(x, cap) for x in pa_xs]).items()})
    ln_xs = sample_ln(rng, 1.0, n)
    med = sorted(ln_xs)[n // 2]
    print("LN1.0 raw      ", {k: round(v, 4) for k, v in indices(ln_xs).items()})
    print("LN floor0.2med ", {k: round(v, 4) for k, v in
                               indices([max(x, 0.2 * med) for x in ln_xs]).items()})


if __name__ == "__main__":
    main()
