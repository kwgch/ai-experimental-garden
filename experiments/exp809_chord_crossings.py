#!/usr/bin/env python3
"""exp809: crossings in a random chord diagram.

2n points on a circle, random perfect matching (pairing). X = number of
crossing chord pairs. Exact mean C(n,2)/3; exact Var from indicator
covariances (shared-chord pairs cov 1/45, disjoint pairs cov 0).
Alternative mechanism: independent Bernoulli(1/3) per chord pair.
Robustness: n=10. Mean/median both reported.
"""
import math
import random
import statistics


def crossings_and_degrees(partner):
    """partner[i] = other endpoint of chord through position i (2n positions).
    Returns (crossings, degree list per chord, arc-min list per chord)."""
    m = len(partner)
    n = m // 2
    chords = [(i, partner[i]) for i in range(m) if i < partner[i]]
    deg = [0] * n
    x = 0
    for a in range(n):
        i1, j1 = chords[a]
        for b in range(a + 1, n):
            i2, j2 = chords[b]
            if (i1 < i2 < j1) != (i1 < j2 < j1):
                x += 1
                deg[a] += 1
                deg[b] += 1
    arcs = []
    for i, j in chords:
        k = j - i - 1
        arcs.append(min(k, m - 2 - k))
    return x, deg, arcs


def random_partner(rng, n):
    pts = list(range(2 * n))
    rng.shuffle(pts)
    partner = [0] * (2 * n)
    for t in range(n):
        a, b = pts[2 * t], pts[2 * t + 1]
        partner[a] = b
        partner[b] = a
    return partner


def exact_mean(n):
    return n * (n - 1) / 6


def exact_var(n):
    return math.comb(n, 2) * 2 / 9 + 2 * math.comb(n, 3) * 3 * (1 / 45)


def simulate(n, reps, seed):
    rng = random.Random(seed)
    xs, maxdeg, isolated, svals = [], [], [], []
    for _ in range(reps):
        x, deg, arcs = crossings_and_degrees(random_partner(rng, n))
        xs.append(x)
        maxdeg.append(max(deg))
        isolated.append(sum(1 for d in deg if d == 0))
        svals.append(sum(k * (2 * n - 2 - k) for k in arcs))
    return xs, maxdeg, isolated, svals


def main():
    n, reps = 20, 40000
    xs, maxdeg, isolated, _ = simulate(n, reps, seed=80920)
    mean = statistics.fmean(xs)
    sd = statistics.pstdev(xs)
    med = statistics.median(xs)
    skew = statistics.fmean([(x - mean) ** 3 for x in xs]) / sd ** 3
    print(f"n={n} reps={reps}")
    print(f"X mean={mean:.3f} (exact {exact_mean(n):.3f}, SE {sd/math.sqrt(reps):.3f})")
    print(f"X median={med} sd={sd:.3f} (exact {math.sqrt(exact_var(n)):.3f}) skew={skew:.3f}")
    print(f"max degree mean={statistics.fmean(maxdeg):.3f} median={statistics.median(maxdeg)}")
    print(f"P(X>=100)={sum(1 for x in xs if x >= 100)/reps:.5f}")
    print(f"isolated chords mean={statistics.fmean(isolated):.3f}")
    # alternative mechanism: independent Bernoulli(1/3) per chord pair
    rng = random.Random(80921)
    pairs = math.comb(n, 2)
    alt = [sum(1 for _ in range(pairs) if rng.random() < 1 / 3) for _ in range(20000)]
    alt_sd = statistics.pstdev(alt)
    print(f"alt independent: mean={statistics.fmean(alt):.3f} median={statistics.median(alt)} "
          f"sd={alt_sd:.3f} (exact {math.sqrt(pairs*2/9):.3f}) sd ratio={sd/alt_sd:.3f}")
    # robustness n=10
    xs10, _, _, _ = simulate(10, 40000, seed=80910)
    print(f"n=10: mean={statistics.fmean(xs10):.3f} median={statistics.median(xs10)} "
          f"sd={statistics.pstdev(xs10):.3f} (exact mean {exact_mean(10):.3f} sd {math.sqrt(exact_var(10)):.3f})")


if __name__ == "__main__":
    main()
