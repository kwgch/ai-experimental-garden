#!/usr/bin/env python3
"""exp810 (follow-up to exp809): sd scaling in n, P(X=0) at n=8 vs Catalan,
correlation of X with arc-length sum S, isolated-chord count at n=20/40."""
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp809_chord_crossings import crossings_and_degrees, exact_mean, exact_var, random_partner, simulate


def main():
    print("n sweep (sd scaling):")
    pts = []
    for n, reps in [(10, 40000), (20, 20000), (40, 8000), (80, 3000)]:
        xs, _, isolated, _ = simulate(n, reps, seed=81000 + n)
        sd = statistics.pstdev(xs)
        pts.append((n, sd))
        print(f"n={n} reps={reps} mean={statistics.fmean(xs):.2f} (exact {exact_mean(n):.2f}) "
              f"median={statistics.median(xs)} sd={sd:.3f} (exact {math.sqrt(exact_var(n)):.3f}) "
              f"CV={sd/statistics.fmean(xs):.4f} isolated mean={statistics.fmean(isolated):.3f}")
    slope = math.log(pts[-1][1] / pts[0][1]) / math.log(pts[-1][0] / pts[0][0])
    print(f"log-log sd slope n=10->80: {slope:.3f}")
    # P(X=0) at n=8
    xs8, _, _, _ = simulate(8, 200000, seed=81008)
    p0 = sum(1 for x in xs8 if x == 0) / len(xs8)
    print(f"n=8 P(X=0) sim={p0:.6f} exact Catalan8/15!!={1430/2027025:.6f} count={sum(1 for x in xs8 if x==0)}")
    # correlation X vs S at n=20
    rng = random.Random(81020)
    xs, ss = [], []
    for _ in range(20000):
        x, deg, arcs = crossings_and_degrees(random_partner(rng, 20))
        xs.append(x)
        ss.append(sum(k * (38 - k) for k in arcs))
    mx, ms = statistics.fmean(xs), statistics.fmean(ss)
    cov = statistics.fmean([(a - mx) * (b - ms) for a, b in zip(xs, ss)])
    corr = cov / (statistics.pstdev(xs) * statistics.pstdev(ss))
    print(f"n=20 corr(X,S)={corr:.3f} S mean={ms:.1f} sd={statistics.pstdev(ss):.1f}")


if __name__ == "__main__":
    main()
