#!/usr/bin/env python3
"""exp832 (follow-up of exp831): Recaman scaling N=1e4/1e5/1e6.

Per scale: second-half mean x, back fraction, distinct ratio,
coverage of [1,N], smallest missing positive, max gap in visited
set intersected with [0,N], duplicate rate in the last 10% of
steps, max x in second half.
"""
import statistics


def scale(n_terms):
    a = 0
    seen = {0}
    terms = [0]
    backs = 0
    dup_last = 0
    last_start = int(n_terms * 0.9)
    for n in range(1, n_terms + 1):
        cand = a - n
        if cand > 0 and cand not in seen:
            a = cand
            backs += 1
        else:
            a = a + n
        if n > last_start and a in seen:
            dup_last += 1
        seen.add(a)
        terms.append(a)
    half = n_terms // 2
    xs = [terms[n] / n for n in range(half + 1, n_terms + 1)]
    visited_le = sorted(v for v in seen if v <= n_terms)
    coverage = (len(visited_le) - 1) / n_terms  # exclude 0
    smallest_missing = next(v for v in range(1, n_terms + 2) if v not in seen)
    max_gap = max(b - a_ for a_, b in zip(visited_le, visited_le[1:]))
    return {
        "N": n_terms,
        "mean_x": statistics.mean(xs),
        "median_x": statistics.median(xs),
        "back_frac": backs / n_terms,
        "distinct_ratio": len(seen) / (n_terms + 1),
        "coverage_1_N": coverage,
        "smallest_missing": smallest_missing,
        "max_gap_le_N": max_gap,
        "dup_rate_last10": dup_last / (n_terms - last_start),
        "max_x_second_half": max(xs),
        "max_a_over_N": max(terms) / n_terms,
    }


def main():
    for n in (10_000, 100_000, 1_000_000):
        r = scale(n)
        print(" ".join(f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
