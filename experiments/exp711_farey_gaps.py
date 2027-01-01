#!/usr/bin/env python3
"""Farey sequence gaps: floor, median vs mean, endpoint max vs Poisson points."""
import math, random, statistics

def farey(N):
    """Terms (a,b) of Farey sequence of order N via mediant recurrence."""
    a, b, c, d = 0, 1, 1, N
    out = [(a, b)]
    while c <= N:
        out.append((c, d))
        k = (N + b) // d
        a, b, c, d = c, d, k * c - a, k * d - b
    return out

def gap_stats(N):
    terms = farey(N)
    ts, denoms = [], []
    for (a, b), (c, d) in zip(terms, terms[1:]):
        assert b * c - a * d == 1  # adjacency invariant
        ts.append(N * N / (b * d))
        denoms.append(b)
    denoms.append(terms[-1][1])
    return terms, ts, denoms

def poisson_ratios(m, reps=200, seed=1):
    rng = random.Random(seed)
    maxr, minr = [], []
    for _ in range(reps):
        pts = sorted(rng.random() for _ in range(m))
        gaps = [pts[0]] + [y - x for x, y in zip(pts, pts[1:])] + [1 - pts[-1]]
        mean = statistics.mean(gaps)
        maxr.append(max(gaps) / mean)
        minr.append(min(gaps) / mean)
    return maxr, minr

def report(N):
    terms, ts, denoms = gap_stats(N)
    mean = statistics.mean(ts)
    print(f"N={N} count={len(terms)} t_mean={mean:.4f} t_median={statistics.median(ts):.4f} "
          f"t_min={min(ts):.4f} t_max={max(ts):.2f} max/mean={max(ts)/mean:.2f} "
          f"P(t>10)={sum(t>10 for t in ts)/len(ts):.4f} t_sd={statistics.pstdev(ts):.4f} "
          f"mean_denom/N={statistics.mean(denoms)/N:.4f} median_denom/N={statistics.median(denoms)/N:.4f}")
    return terms, ts

if __name__ == "__main__":
    terms, ts = report(200)
    report(100)
    report(400)
    maxr, minr = poisson_ratios(len(terms) - 2, reps=200, seed=1)
    def se(v): return statistics.pstdev(v) / math.sqrt(len(v))
    print(f"poisson m={len(terms)-2} max/mean mean={statistics.mean(maxr):.3f} (SE {se(maxr):.3f}) "
          f"median={statistics.median(maxr):.3f} min/mean mean={statistics.mean(minr):.6f} median={statistics.median(minr):.6f}")
