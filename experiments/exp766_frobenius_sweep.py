#!/usr/bin/env python3
"""exp766 follow-up: N scaling, 3-coin Frobenius, prime pairs, fixed-a linearity."""
import heapq
import math
import statistics


def pairs(N):
    return [(a, b) for a in range(2, N + 1) for b in range(2, N + 1)
            if a != b and math.gcd(a, b) == 1]


def g_of(a, b):
    return a * b - a - b


def weighted_median(vw):
    vw = sorted(vw)
    total = sum(w for _, w in vw)
    cum = 0.0
    for v, w in vw:
        cum += w
        if cum >= 0.5 * total:
            return v
    return vw[-1][0]


def n_sweep(N):
    ps = pairs(N)
    gs = [g_of(a, b) for a, b in ps]
    mean, med = statistics.mean(gs), statistics.median(gs)
    wvw = [(g_of(a, b), 1.0 / (a * b)) for a, b in ps]
    wtot = sum(w for _, w in wvw)
    wmean = sum(v * w for v, w in wvw) / wtot
    wmed = weighted_median(wvw)
    return {"N": N, "mean_over_N2": mean / N**2, "median_over_N2": med / N**2,
            "ratio": mean / med,
            "p_gt_half_N2": sum(1 for g in gs if g > 0.5 * N**2) / len(gs),
            "wratio": wmean / wmed, "wmean": wmean, "wmedian": wmed}


def frobenius_general(coins):
    """Frobenius number + representable count in [0,g] via Dijkstra mod min coin."""
    a = min(coins)
    dist = [math.inf] * a
    dist[0] = 0
    pq = [(0, 0)]
    while pq:
        d, r = heapq.heappop(pq)
        if d > dist[r]:
            continue
        for c in coins:
            nr, nd = (r + c) % a, d + c
            if nd < dist[nr]:
                dist[nr] = nd
                heapq.heappush(pq, (nd, nr))
    g = max(dist) - a
    count = sum((g - dist[r]) // a + 1 for r in range(a) if dist[r] <= g)
    return g, count / (g + 1) if g >= 0 else 1.0


def triples(limit=30):
    gs, fracs = [], []
    for a in range(2, limit + 1):
        for b in range(a + 1, limit + 1):
            for c in range(b + 1, limit + 1):
                if math.gcd(math.gcd(a, b), c) != 1:
                    continue
                g, f = frobenius_general((a, b, c))
                gs.append(g)
                fracs.append(f)
    return {"n_triples": len(gs), "g_mean": statistics.mean(gs),
            "g_median": statistics.median(gs),
            "frac_mean": statistics.mean(fracs),
            "frac_median": statistics.median(fracs),
            "frac_gt_half_share": sum(1 for f in fracs if f > 0.5) / len(fracs),
            "frac_min": min(fracs), "frac_max": max(fracs)}


def primes_upto(N):
    sieve = [True] * (N + 1)
    sieve[0:2] = [False, False]
    for i in range(2, int(N**0.5) + 1):
        if sieve[i]:
            sieve[i*i::i] = [False] * len(sieve[i*i::i])
    return [i for i, ok in enumerate(sieve) if ok]


def prime_pairs(N=200):
    ps = primes_upto(N)
    gs = [g_of(a, b) for a in ps for b in ps if a != b]
    mean, med = statistics.mean(gs), statistics.median(gs)
    return {"n_primes": len(ps), "mean": mean, "median": med, "ratio": mean / med}


def fixed_a(N=200):
    out = {}
    for a in (2, 3, 10, 50, 100, 199):
        gs = [g_of(a, b) for b in range(2, N + 1) if b != a and math.gcd(a, b) == 1]
        out[a] = statistics.mean(gs)
    return out


if __name__ == "__main__":
    for N in (50, 100, 200, 400):
        r = n_sweep(N)
        print("Nsweep " + " ".join(f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in r.items()))
    r = triples(30)
    print("triples " + " ".join(f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}"
                                for k, v in r.items()))
    r = prime_pairs(200)
    print("primes " + " ".join(f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}"
                               for k, v in r.items()))
    fa = fixed_a(200)
    for a, v in fa.items():
        print(f"fixed_a a={a} mean_g={v:.4f}")
    print(f"fixed_a_ratio_199_2 {fa[199] / fa[2]:.4f}")
    print("known_6_9_20", frobenius_general((6, 9, 20)))
