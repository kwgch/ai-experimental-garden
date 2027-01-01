#!/usr/bin/env python3
"""exp762: Parrondo follow-up -- exact stationary analysis.

Mixing-ratio gamma sweep, eps threshold, residue-conditioned policies,
and exhaustive periodic patterns of length <= 6 via the phase x residue
Markov chain. Independent of exp761's simulation (exact linear algebra /
distribution iteration vs Monte Carlo).
"""
import itertools


def stationary(p):
    """Stationary distribution of residue chain: win -> i+1, lose -> i-1 (mod 3)."""
    pi = [1.0 / 3.0] * 3
    for _ in range(200000):
        nd = [0.0] * 3
        for i in range(3):
            nd[(i + 1) % 3] += pi[i] * p[i]
            nd[(i - 1) % 3] += pi[i] * (1.0 - p[i])
        if max(abs(nd[i] - pi[i]) for i in range(3)) < 1e-15:
            pi = nd
            break
        pi = nd
    return pi


def drift_of(p):
    pi = stationary(p)
    return sum(pi[i] * (2.0 * p[i] - 1.0) for i in range(3)), pi


def games(eps):
    return [0.5 - eps] * 3, [0.1 - eps, 0.75 - eps, 0.75 - eps]


def pattern_drift(pat, eps=0.005):
    A, B = games(eps)
    gs = {"A": A, "B": B}
    L = len(pat)
    n = 3 * L
    dist = [1.0 / n] * n
    for _ in range(200000):
        nd = [0.0] * n
        for ph in range(L):
            p = gs[pat[ph]]
            base = ph * 3
            nbase = ((ph + 1) % L) * 3
            for i in range(3):
                d = dist[base + i]
                nd[nbase + (i + 1) % 3] += d * p[i]
                nd[nbase + (i - 1) % 3] += d * (1.0 - p[i])
        if max(abs(nd[i] - dist[i]) for i in range(n)) < 1e-15:
            dist = nd
            break
        dist = nd
    drift = 0.0
    for ph in range(L):
        p = gs[pat[ph]]
        for i in range(3):
            drift += dist[ph * 3 + i] * (2.0 * p[i] - 1.0)
    return drift


def canonical(pat):
    return min(pat[i:] + pat[:i] for i in range(len(pat)))


def main():
    A, B = games(0.005)
    # gamma sweep
    best = (-1.0, None)
    crossings = []
    prev = None
    for gi in range(1001):
        g = gi / 1000.0
        p = [(1 - g) * A[i] + g * B[i] for i in range(3)]
        d, _ = drift_of(p)
        if d > best[0]:
            best = (d, g)
        if prev is not None and prev[1] * d < 0:
            crossings.append((prev[0], g))
        prev = (g, d)
    print(f"gamma_opt={best[1]:.3f} max_drift={best[0]:+.5f}")
    print(f"gamma_crossings={crossings}")
    for g in (0.0, 0.25, 0.5, 0.75, 1.0):
        p = [(1 - g) * A[i] + g * B[i] for i in range(3)]
        d, pi = drift_of(p)
        print(f"gamma={g:.2f} drift={d:+.5f} pi0={pi[0]:.4f}")
    # eps threshold for 50/50 mix
    lo, hi = 0.0, 0.05
    for _ in range(60):
        mid = (lo + hi) / 2
        a, b = games(mid)
        d, _ = drift_of([(a[i] + b[i]) / 2 for i in range(3)])
        if d > 0:
            lo = mid
        else:
            hi = mid
    print(f"eps_threshold={lo:.6f}")
    # policies
    for name, p in [("policy_A0_Belse", [0.495, 0.745, 0.745]),
                    ("anti_B0_Aelse", [0.095, 0.495, 0.495])]:
        d, pi = drift_of(p)
        print(f"{name}: drift={d:+.5f} pi={[round(x,4) for x in pi]}")
    # all periodic patterns length <= 6, canonical under rotation
    results = {}
    for L in range(1, 7):
        for bits in itertools.product("AB", repeat=L):
            pat = "".join(bits)
            can = canonical(pat)
            if can not in results:
                results[can] = pattern_drift(can)
    ranked = sorted(results.items(), key=lambda kv: -kv[1])
    print("top_patterns:", [(p, round(d, 5)) for p, d in ranked[:8]])
    print("bottom_patterns:", [(p, round(d, 5)) for p, d in ranked[-4:]])
    pos = sum(1 for d in results.values() if d > 0)
    print(f"patterns_total={len(results)} positive={pos}")


if __name__ == "__main__":
    main()
