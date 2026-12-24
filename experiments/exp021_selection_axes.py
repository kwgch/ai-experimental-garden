"""Experiment 021: does selection induce negative correlation between
independent evaluation axes (Berkson-type), and does the tail of the
marginal distribution control its strength?

X, Y iid from each of: normal, uniform, exponential, lognormal(sigma=1),
Pareto(alpha=1.5). Select the top fraction by sum X+Y (50/10/1%),
by max(X,Y) (10%), and by X alone (10%, control). Report Spearman
(primary; Pareto has infinite variance so Pearson is not meaningful
there) and Pearson within the selected subset.

Analytic anchor for the normal case: S=X+Y and D=X-Y are independent,
Var(D)=2, and Pearson(X,Y | S in top q) =
(Var(S|sel)-2)/(Var(S|sel)+2).
"""
import math
import random
from statistics import NormalDist

DISTS = ["normal", "uniform", "exponential", "lognormal", "pareto1.5"]
N = 300_000
SEEDS = [20261224, 777]


def draw(dist, rng):
    if dist == "normal":
        return rng.gauss(0.0, 1.0)
    if dist == "uniform":
        return rng.random()
    if dist == "exponential":
        return rng.expovariate(1.0)
    if dist == "lognormal":
        return math.exp(rng.gauss(0.0, 1.0))
    if dist == "pareto1.5":
        return (1.0 - rng.random()) ** (-1.0 / 1.5)
    raise ValueError(dist)


def gen_pairs(dist, n, rng):
    return [(draw(dist, rng), draw(dist, rng)) for _ in range(n)]


def pearson(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy)


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(xs, ys):
    return pearson(ranks(xs), ranks(ys))


def select_top(pairs, key, frac):
    m = max(2, int(round(len(pairs) * frac)))
    idx = sorted(range(len(pairs)), key=lambda i: key(pairs[i]),
                 reverse=True)[:m]
    return [pairs[i][0] for i in idx], [pairs[i][1] for i in idx]


def analytic_normal_pearson(q):
    """Pearson(X,Y | X+Y in top q) for iid standard normal X,Y."""
    nd = NormalDist()
    a = nd.inv_cdf(1.0 - q)          # threshold for S/sqrt(2)
    lam = nd.pdf(a) / q              # inverse Mills ratio
    var_s = 2.0 * (1.0 + a * lam - lam * lam)
    return (var_s - 2.0) / (var_s + 2.0)


SELECTIONS = [
    ("sum_top50", lambda p: p[0] + p[1], 0.50),
    ("sum_top10", lambda p: p[0] + p[1], 0.10),
    ("sum_top1", lambda p: p[0] + p[1], 0.01),
    ("max_top10", lambda p: max(p), 0.10),
    ("x_top10", lambda p: p[0], 0.10),
]


def run_seed(seed):
    rng = random.Random(seed)
    out = {}
    for dist in DISTS:
        pairs = gen_pairs(dist, N, rng)
        for name, key, frac in SELECTIONS:
            xs, ys = select_top(pairs, key, frac)
            out[(dist, name)] = {
                "spearman": spearman(xs, ys),
                "pearson": None if dist == "pareto1.5" else pearson(xs, ys),
                "m": len(xs),
            }
    return out


def main():
    results = [run_seed(s) for s in SEEDS]
    print(f"N={N} pairs/dist, seeds={SEEDS}")
    print("analytic normal Pearson: " + ", ".join(
        f"top{int(q*100)}%={analytic_normal_pearson(q):.3f}"
        for q in (0.5, 0.1, 0.01)))
    for dist in DISTS:
        for name, _, _ in SELECTIONS:
            sp = [r[(dist, name)]["spearman"] for r in results]
            pe = [r[(dist, name)]["pearson"] for r in results]
            m = results[0][(dist, name)]["m"]
            pe_str = ("  pearson=  n/a " if pe[0] is None else
                      f"  pearson={sum(pe)/2:+.3f} (seeddiff {abs(pe[0]-pe[1]):.3f})")
            print(f"{dist:12s} {name:9s} m={m:6d} "
                  f"spearman={sum(sp)/2:+.3f} (seeds {sp[0]:+.3f}/{sp[1]:+.3f}, "
                  f"diff {abs(sp[0]-sp[1]):.3f}, approxSE {1/math.sqrt(m-3):.3f})"
                  f"{pe_str}")
    def avg(dist, name):
        return sum(r[(dist, name)]["spearman"] for r in results) / 2
    print(f"Q4 diff normal-pareto sum_top10 spearman = "
          f"{avg('normal','sum_top10') - avg('pareto1.5','sum_top10'):+.3f}")
    print(f"Q6 diff normal sum_top1 - sum_top50 spearman = "
          f"{avg('normal','sum_top1') - avg('normal','sum_top50'):+.3f}")


if __name__ == "__main__":
    main()
