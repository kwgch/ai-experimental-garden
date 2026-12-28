#!/usr/bin/env python3
"""exp358 (Uncertainty358): sampled-CDF saturation fixes for interpolation
search. Same setup as exp356: exponential keys n=50000, 5000 queries, 4 seeds.
Variants: plain sampled CDF (m=100/1000/10000), binary fallback for queries
outside the sample range, exponential-tail extrapolation outside the range
(rate from sample mean), alternating hybrid (alternative mechanism).
Robustness: power3 keys with the (misspecified) exponential tail.
Scale via EXP358_SCALE.
"""
import bisect
import math
import os
import random
import statistics

SCALE = float(os.environ.get("EXP358_SCALE", "1"))


def interp_search(a, x, transform=None):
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


def exp_tail_transform(sample_sorted):
    base = sampled_cdf_transform(sample_sorted)
    mean = statistics.fmean(sample_sorted)
    lo_s, hi_s = sample_sorted[0], sample_sorted[-1]
    def transform(v):
        if v < lo_s or v > hi_s:
            return 1.0 - math.exp(-v / mean) if v > 0 else 0.0
        return base(v)
    return transform


def summarize(name, probes):
    s = sorted(probes)
    print(f"{name} mean={statistics.fmean(probes):.3f} "
          f"median={statistics.median(probes):.1f} "
          f"q90={s[int(0.9 * (len(s) - 1))]} max={s[-1]}")
    return statistics.fmean(probes), s[-1]


def run(dist, n, nq, seed, agg):
    rng = random.Random(seed)
    if dist == "exp":
        keys = sorted(rng.expovariate(1.0) for _ in range(n))
        queries = [rng.expovariate(1.0) for _ in range(nq)]
    else:  # power3, deterministic keys as exp353/356
        keys = [(i / n) ** 3 for i in range(n)]
        queries = [rng.random() for _ in range(nq)]
    print(f"dist={dist} n={n} queries={nq} seed={seed}")
    samples = {}
    for m in (100, 1000, 10000):
        mm = max(10, int(m * SCALE)) if SCALE < 1 else m
        samples[m] = sorted(keys[rng.randrange(n)] for _ in range(mm))
    for m, sample in samples.items():
        outside = sum(1 for q in queries if q < sample[0] or q > sample[-1])
        frac = outside / nq
        print(f"{dist} m={m} outside_frac={frac:.4f} outside={outside}")
        agg.setdefault(f"outside{m}", []).append(frac)
        tr = sampled_cdf_transform(sample)
        mean, mx = summarize(f"{dist} plain_m{m}",
                             [interp_search(keys, q, tr)[1] for q in queries])
        agg.setdefault(f"plain{m}_mean", []).append(mean)
        agg.setdefault(f"plain{m}_max", []).append(mx)
        if m == 100:
            fb = [binary_search(keys, q)[1] if (q < sample[0] or q > sample[-1])
                  else interp_search(keys, q, tr)[1] for q in queries]
            mean, mx = summarize(f"{dist} fallback_m{m}", fb)
            agg.setdefault("fallback_mean", []).append(mean)
            agg.setdefault("fallback_max", []).append(mx)
            tr_tail = exp_tail_transform(sample)
            mean, mx = summarize(f"{dist} exptail_m{m}",
                                 [interp_search(keys, q, tr_tail)[1] for q in queries])
            agg.setdefault("exptail_mean", []).append(mean)
            agg.setdefault("exptail_max", []).append(mx)
    mean, mx = summarize(f"{dist} hybrid", [hybrid_search(keys, q)[1] for q in queries])
    agg.setdefault("hybrid_mean", []).append(mean)
    agg.setdefault("hybrid_max", []).append(mx)


def main():
    n = max(1000, int(50000 * SCALE))
    nq = max(200, int(5000 * SCALE))
    agg = {}
    for s in range(4):
        run("exp", n, nq, 358001 + s, agg)
    print("AGG exp 4seeds:")
    for k in sorted(agg):
        v = agg[k]
        print(f"  {k}: mean={statistics.fmean(v):.4f} min={min(v):.4f} max={max(v):.4f} values={[round(x,3) for x in v]}")
    if "plain100_mean" in agg:
        v = agg["plain100_mean"]
        print(f"  plain100_mean max/min={max(v)/min(v):.3f}")
    run("power3", n, nq, 358101, {})


if __name__ == "__main__":
    main()
