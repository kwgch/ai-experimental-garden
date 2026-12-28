#!/usr/bin/env python3
"""exp356: does CDF transformation / hybrid remove interpolation one-sidedness?

Same setup as exp353: n=50000 sorted keys, 5000 queries drawn from the key
distribution. Keys: exponential (main) and power3 (robustness, x=u^3 scaled).
Methods: plain interpolation, binary, true-CDF interpolation, sampled-CDF
(100 / 1000 sample points, piecewise linear) interpolation, alternating
interpolation/binary hybrid. Counts probes; mean/median/q90/max, seed diff.
Scale via env EXP356_SCALE (smoke).
"""
import bisect
import math
import os
import random
import statistics

SCALE = float(os.environ.get("EXP356_SCALE", "1"))


def interp_search(a, x, transform=None):
    """bisect_left-style interpolation search (same probe count as exp353)."""
    lo, hi = 0, len(a)
    probes = 0
    tx = transform(x) if transform is not None else x
    while lo < hi:
        probes += 1
        alo, ahi = a[lo], a[hi - 1]
        if transform is not None:
            alo, ahi = transform(alo), transform(ahi)
        if ahi <= alo:
            pos = lo
        else:
            frac = (tx - alo) / (ahi - alo)
            pos = max(lo, min(hi - 1, lo + int(frac * (hi - 1 - lo))))
        if a[pos] < x:
            lo = pos + 1
        else:
            hi = pos
    return lo, probes


def binary_search(a, x):
    lo, hi = 0, len(a)
    probes = 0
    while lo < hi:
        probes += 1
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo, probes


def hybrid_search(a, x):
    """Alternate one interpolation probe, one binary probe (bisect_left style)."""
    lo, hi = 0, len(a)
    probes = 0
    turn = 0
    while lo < hi:
        probes += 1
        if turn % 2 == 1:
            pos = (lo + hi) // 2
        else:
            alo, ahi = a[lo], a[hi - 1]
            if ahi <= alo:
                pos = lo
            else:
                frac = (x - alo) / (ahi - alo)
                pos = max(lo, min(hi - 1, lo + int(frac * (hi - 1 - lo))))
        turn += 1
        if a[pos] < x:
            lo = pos + 1
        else:
            hi = pos
    return lo, probes


def sampled_cdf_transform(sample_sorted):
    """Piecewise-linear CDF estimate from a sorted sample; maps value->rank frac."""
    m = len(sample_sorted)
    def transform(v):
        i = bisect.bisect_left(sample_sorted, v)
        if i == 0:
            return 0.0
        if i >= m:
            return 1.0
        lo_v, hi_v = sample_sorted[i - 1], sample_sorted[i]
        if hi_v == lo_v:
            return i / m
        return ((i - 1) + (v - lo_v) / (hi_v - lo_v)) / m
    return transform


def summarize(name, probes):
    s = sorted(probes)
    q90 = s[int(0.9 * (len(s) - 1))]
    print(f"{name} mean={statistics.fmean(probes):.3f} "
          f"median={statistics.median(probes):.1f} q90={q90} max={s[-1]}")


def run_distribution(dist, n, nq, seed):
    rng = random.Random(seed)
    if dist == "exp":
        keys = sorted(rng.expovariate(1.0) for _ in range(n))
        queries = [rng.expovariate(1.0) for _ in range(nq)]
        true_cdf = lambda v: 1.0 - math.exp(-v)
    elif dist == "power3":
        keys = [(i / n) ** 3 for i in range(n)]
        queries = [rng.random() for _ in range(nq)]
        true_cdf = lambda v: v ** (1.0 / 3.0) if v > 0 else 0.0
    else:
        raise ValueError(dist)
    print(f"dist={dist} n={n} queries={nq} seed={seed}")
    methods = {}
    methods["plain"] = [interp_search(keys, q)[1] for q in queries]
    methods["binary"] = [binary_search(keys, q)[1] for q in queries]
    methods["true_cdf"] = [interp_search(keys, q, true_cdf)[1] for q in queries]
    samples = {}
    for m in (100, 1000):
        sample = sorted(keys[rng.randrange(n)] for _ in range(m))
        samples[m] = sample
        tr = sampled_cdf_transform(sample)
        methods[f"sample_cdf{m}"] = [interp_search(keys, q, tr)[1] for q in queries]
    methods["hybrid"] = [hybrid_search(keys, q)[1] for q in queries]
    # Post-hoc diagnostic (exploratory, no prediction): sample-CDF saturation
    # outside the sample range. Queries above the sample max all map to 1.0.
    if dist == "exp":
        for m in (100, 1000):
            sample = samples[m]
            tr = sampled_cdf_transform(sample)
            above = [q for q in queries if q > sample[-1]]
            below = [q for q in queries if q < sample[0]]
            pa = [interp_search(keys, q, tr)[1] for q in above]
            pb = [interp_search(keys, q, tr)[1] for q in below]
            print(f"diag sample{m} max={sample[-1]:.3f} min={sample[0]:.4f} "
                  f"queries_above={len(above)} mean_probes_above="
                  f"{statistics.fmean(pa) if pa else 0:.1f} max_above={max(pa) if pa else 0} "
                  f"queries_below={len(below)} mean_probes_below="
                  f"{statistics.fmean(pb) if pb else 0:.1f}")
            # extrapolated variant: extend end slopes instead of saturating
            def tr_ext(v, sample=sample, m=m):
                if v > sample[-1]:
                    slope = (1.0 / m) / max(sample[-1] - sample[-2], 1e-12)
                    return 1.0 + slope * (v - sample[-1])
                if v < sample[0]:
                    slope = (1.0 / m) / max(sample[1] - sample[0], 1e-12)
                    return slope * (v - sample[0])
                return sampled_cdf_transform(sample)(v)
            pe = [interp_search(keys, q, tr_ext)[1] for q in queries]
            summarize(f"{dist} sample_cdf{m}_extrapolated(post-hoc)", pe)
    for name, probes in methods.items():
        summarize(f"{dist} {name}", probes)
    return methods


def main():
    n = max(1000, int(50000 * SCALE))
    nq = max(200, int(5000 * SCALE))
    run_distribution("exp", n, nq, 356001)
    run_distribution("exp", n, nq, 356002)
    run_distribution("power3", n, nq, 356003)


if __name__ == "__main__":
    main()
