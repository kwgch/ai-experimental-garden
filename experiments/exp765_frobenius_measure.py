#!/usr/bin/env python3
"""exp765 transfer KxB: Frobenius coin number g=ab-a-b under linear vs log measure.

Exact enumeration of coprime ordered pairs 2<=a,b<=N, a!=b.
Motif K (measure asymmetry, from exp745 Benford) x B (summary separation,
mean/median from exp743 spacings): does 1/(ab) weighting blow up mean/median?
"""
import math
import statistics


def pairs(N):
    return [(a, b) for a in range(2, N + 1) for b in range(2, N + 1)
            if a != b and math.gcd(a, b) == 1]


def g_of(a, b):
    return a * b - a - b


def weighted_median(values_weights):
    vw = sorted(values_weights)
    total = sum(w for _, w in vw)
    cum = 0.0
    for v, w in vw:
        cum += w
        if cum >= 0.5 * total:
            return v
    return vw[-1][0]


def apery_count_le(a, b, limit):
    """Count representable n (nonneg combos of a,b) with n<=limit, via Apery set."""
    inv_b = pow(b, -1, a)
    count = 0
    for r in range(a):
        m = b * ((inv_b * r) % a)  # smallest representable == r (mod a)
        if m <= limit:
            count += (limit - m) // a + 1
    return count


def representable_fraction(a, b):
    g = g_of(a, b)
    return apery_count_le(a, b, g) / (g + 1)


def stats(N=200):
    ps = pairs(N)
    gs = [g_of(a, b) for a, b in ps]
    mean, med = statistics.mean(gs), statistics.median(gs)
    wvw = [(g_of(a, b), 1.0 / (a * b)) for a, b in ps]
    wtot = sum(w for _, w in wvw)
    wmean = sum(v * w for v, w in wvw) / wtot
    wmed = weighted_median(wvw)
    unordered = [(a, b) for a, b in ps if a < b]
    umean = statistics.mean(g_of(a, b) for a, b in unordered)
    fracs = [representable_fraction(a, b) for a, b in unordered]
    small = [g_of(a, b) for a, b in ps if min(a, b) <= 5]
    consec = [g_of(a, a + 1) for a in range(2, 200)]
    return {
        "n_pairs": len(ps), "mean": mean, "median": med, "ratio": mean / med,
        "p_gt_20000": sum(1 for g in gs if g > 20000) / len(gs),
        "wmean": wmean, "wmedian": wmed, "wratio": wmean / wmed,
        "unordered_mean": umean, "mean_diff_ordering": mean - umean,
        "frac_min": min(fracs), "frac_max": max(fracs),
        "small_share": len(small) / len(ps),
        "small_mean": statistics.mean(small),
        "small_contrib": (len(small) / len(ps)) * statistics.mean(small) / mean,
        "consec_mean": statistics.mean(consec),
        "consec_median": statistics.median(consec),
        "consec_ratio": statistics.mean(consec) / statistics.median(consec),
        "g_min": min(gs), "g_max": max(gs),
    }


if __name__ == "__main__":
    r = stats(200)
    for k, v in r.items():
        print(f"{k} {v:.6f}" if isinstance(v, float) else f"{k} {v}")
