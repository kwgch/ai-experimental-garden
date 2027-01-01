#!/usr/bin/env python3
"""Farey follow-up: N convergence, denominator sums, gap correlation, location."""
import math, statistics
from exp711_farey_gaps import farey

def corr(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den

def analyze(N):
    terms = farey(N)
    ts, sums, left_d, pos = [], [], [], []
    for (a, b), (c, d) in zip(terms, terms[1:]):
        ts.append(N * N / (b * d)); sums.append((b + d) / N)
        left_d.append(b); pos.append(a / b)
    return terms, ts, sums, left_d, pos

if __name__ == "__main__":
    for N in (50, 100, 200, 400, 800):
        terms, ts, sums, left_d, pos = analyze(N)
        print(f"N={N} count={len(terms)} t_mean={statistics.mean(ts):.4f} t_median={statistics.median(ts):.4f} "
              f"t_min={min(ts):.4f} max/mean={max(ts)/statistics.mean(ts):.2f} sum_mean={statistics.mean(sums):.4f}")
    N = 400
    terms, ts, sums, left_d, pos = analyze(N)
    logt = [math.log(t) for t in ts]
    print(f"N={N} sum_mean={statistics.mean(sums):.4f} sum_median={statistics.median(sums):.4f} "
          f"P(sum<1.1)={sum(s<1.1 for s in sums)/len(sums):.4f} sum_min={min(sums):.4f} sum_max={max(sums):.4f}")
    print(f"corr(log t_i, log t_i+1)={corr(logt[:-1], logt[1:]):.4f} "
          f"corr(t_i,t_i+1)={corr(ts[:-1], ts[1:]):.4f} "
          f"corr(log t, log left_denom)={corr(logt, [math.log(b) for b in left_d]):.4f}")
    overall_med, overall_mean = statistics.median(ts), statistics.mean(ts)
    for lo, hi in ((0.4, 0.6), (0.0, 0.01), (0.0, 0.1), (0.45, 0.55), (0.9, 1.0)):
        sel = [t for t, p in zip(ts, pos) if lo <= p < hi]
        print(f"bin[{lo},{hi}) n={len(sel)} t_mean={statistics.mean(sel):.4f} ratio_mean={statistics.mean(sel)/overall_mean:.3f} "
              f"t_median={statistics.median(sel):.4f} ratio_median={statistics.median(sel)/overall_med:.3f}")
