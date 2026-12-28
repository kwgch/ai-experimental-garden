"""exp347: Steinhaus three-distance theorem.

Points {frac(k*alpha)} on circle: adjacent gaps take <=3 distinct values.
Compare golden / sqrt2-1 / e-2 (growing partial quotients), random points
(alternative mechanism), Fibonacci N, jitter robustness, rational alpha.
Deterministic except random/jitter (seeded). Headline: distinct count,
max/min ratio, mean (=1/N exactly) vs median gap.
"""
import math, random, statistics

def gaps(points):
    p = sorted(points)
    n = len(p)
    return [p[(i + 1) % n] - p[i] if i + 1 < n else p[0] + 1.0 - p[i]
            for i in range(n)]

def distinct(g, tol=1e-9):
    vals = []
    for x in sorted(g):
        if not vals or x - vals[-1][-1] > tol:
            vals.append([x])
        else:
            vals[-1].append(x)
    return [(statistics.fmean(v), len(v)) for v in vals]

def report(label, points):
    g = gaps(points); n = len(points)
    d = distinct(g)
    ratio = max(g) / min(g) if min(g) > 0 else float("inf")
    vals = [round(v * n, 4) for v, _ in d] if len(d) <= 6 else "..."
    counts = [c for _, c in d] if len(d) <= 6 else "..."
    print(f"{label}: N={n} distinct_tol={len(d)} distinct_exact={len(set(g))} "
          f"vals*N={vals} counts={counts} "
          f"max/min={ratio:.4f} mean*N={statistics.fmean(g)*n:.4f} "
          f"median*N={statistics.median(g)*n:.4f} min*N={min(g)*n:.4f} max*N={max(g)*n:.4f}")
    return g, d

def rotation(alpha, n):
    return [(k * alpha) % 1.0 for k in range(n)]

def main():
    golden = (math.sqrt(5) - 1) / 2
    for n in (100, 1000, 10000):
        report(f"golden N={n}", rotation(golden, n))
    report("sqrt2-1 N=10000", rotation(math.sqrt(2) - 1, 10000))
    report("e-2 N=10000", rotation(math.e - 2, 10000))
    # max gap ratio over log grid, golden vs e-2
    grid = [round(100 * (200 ** (i / 40))) for i in range(41)]
    for name, a in (("golden", golden), ("sqrt2-1", math.sqrt(2) - 1), ("e-2", math.e - 2)):
        ratios = []
        for n in grid:
            g = gaps(rotation(a, n)); ratios.append(max(g) / min(g))
        i = max(range(len(grid)), key=lambda j: ratios[j])
        print(f"grid max ratio {name}: {max(ratios):.4f} at N={grid[i]} "
              f"median ratio={statistics.median(ratios):.4f}")
    report("golden N=987 (Fib)", rotation(golden, 987))
    report("golden N=610 (Fib)", rotation(golden, 610))
    rng = random.Random(347)
    report("random N=10000", [rng.random() for _ in range(10000)])
    rng = random.Random(348)
    report("golden+jitter sd=0.2/N N=10000",
           [(x + rng.gauss(0, 0.2 / 10000)) % 1.0 for x in rotation(golden, 10000)])
    from fractions import Fraction
    pts = [float(Fraction(233 * k % 377, 377)) for k in range(1000)]
    print(f"rational 233/377 N=1000: distinct points={len(set(pts))}")
    report("rational 233/377 N=1000", pts)

if __name__ == "__main__":
    main()
