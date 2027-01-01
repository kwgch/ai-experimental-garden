"""exp739: Dorfman pool testing. E(k)=1/k+1-(1-p)^k, correlation rescue."""
import math, random
from math import comb

def expected(p, k):
    return 1.0 / k + 1.0 - (1.0 - p) ** k

def optimal(p, kmax=300):
    return min((expected(p, k), k) for k in range(1, kmax + 1))

def p_all_negative_bb(p, k, rho):
    """Beta-binomial: marginal p, intra-pool correlation rho."""
    if rho == 0:
        return (1.0 - p) ** k
    s = (1.0 - rho) / rho
    a, b = p * s, (1.0 - p) * s
    out = 1.0
    for i in range(k):
        out *= (b + i) / (s + i)
    return out

def expected_bb(p, k, rho):
    return 1.0 / k + 1.0 - p_all_negative_bb(p, k, rho)

def batch_stats(p=0.01, k=11, pools=100):
    q = 1.0 - (1.0 - p) ** k
    dist = [(pools + k * x, comb(pools, x) * q**x * (1 - q) ** (pools - x))
            for x in range(pools + 1)]
    mean = sum(t * pr for t, pr in dist)
    var = sum(pr * (t - mean) ** 2 for t, pr in dist)
    cdf, median = 0.0, None
    for t, pr in dist:
        cdf += pr
        if median is None and cdf >= 0.5:
            median = t
    p_gt250 = sum(pr for t, pr in dist if t > 250)
    return mean, median, math.sqrt(var), p_gt250

def main():
    p = 0.01
    e_star, k_star = optimal(p)
    print(f"p={p} optimal k*={k_star} E*={e_star:.4f} individual=1.0 ratio={e_star:.3f}")
    for k in (2, 5, 10, 11, 12, 20, 50, 100):
        print(f"  k={k:3d} E={expected(p,k):.4f} ratio_to_opt={expected(p,k)/e_star:.3f}")
    print("misspecification (k=11 fixed vs oracle):")
    for pt in (0.002, 0.005, 0.01, 0.02, 0.05, 0.10):
        eo, ko = optimal(pt)
        print(f"  true p={pt:<6} E_k11={expected(pt,11):.4f} oracle k={ko} E={eo:.4f} ratio={expected(pt,11)/eo:.3f}")
    print("correlation (beta-binomial, marginal p=0.01, k=11):")
    for rho in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
        print(f"  rho={rho:<5} P(all neg)={p_all_negative_bb(p,11,rho):.4f} E={expected_bb(p,11,rho):.4f}")
    print("correlation optimal k:")
    for rho in (0.0, 0.1, 0.2, 0.3):
        e, k = min((expected_bb(p, kk, rho), kk) for kk in range(1, 201))
        print(f"  rho={rho:<5} k*={k} E*={e:.4f}")
    mean, median, sd, p250 = batch_stats()
    print(f"batch 1100 (100 pools k11): mean={mean:.1f} median={median} sd={sd:.1f} "
          f"mean-median={mean-median:.1f} P(total>250)={p250:.3f}")
    # simulation cross-check of correlation rescue (household = shared beta draw)
    rng = random.Random(739)
    for rho in (0.0, 0.2):
        s = (1 - rho) / rho if rho else None
        reps, tests = 40000, 0
        for _ in range(reps):
            if rho:
                a, b = p * s, (1 - p) * s
                theta = rng.betavariate(a, b)
            else:
                theta = p
            pos = any(rng.random() < theta for _ in range(11))
            tests += 1 + (11 if pos else 0)
        print(f"  sim rho={rho}: E/person={tests/reps/11:.4f} (exact {expected_bb(p,11,rho):.4f})")

if __name__ == "__main__":
    main()
