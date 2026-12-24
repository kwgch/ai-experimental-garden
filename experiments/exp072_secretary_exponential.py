#!/usr/bin/env python3
"""Follow-up 072 (Uncertainty 75): secretary problem, expected-value
objective, values iid Exp(1) instead of Uniform[0,1].

Observe first r, then take first candidate exceeding the sample max M;
if none exceeds, take the last.  Given M=m, exceedance prob per
candidate q=e^{-m}; exceeding value is m+Exp(1) (memorylessness);
if none of k=n-r exceeds, last is Exp(1) truncated at m.
M has density r e^{-m} (1-e^{-m})^{r-1}.  E(r) by Simpson quadrature
over m in [0, 40].  MC cross-check at n=1000.
"""
import math
import random
import statistics


def expected_value(n, r, panels=20000, m_max=40.0):
    if r <= 0:
        return 1.0  # take first candidate, E=1
    if r >= n:
        return 1.0  # forced to take last, E=1
    k = n - r
    h = m_max / panels

    def integrand(m):
        u = math.exp(-m)               # P(candidate > m)
        dens = r * u * (1.0 - u) ** (r - 1)
        p_none = (1.0 - u) ** k
        # E[Exp(1) | X < m]
        trunc = (1.0 - (m + 1.0) * u) / (1.0 - u) if m > 1e-9 else 0.0
        return dens * ((1.0 - p_none) * (m + 1.0) + p_none * trunc)

    total = integrand(0.0) + integrand(m_max)
    for i in range(1, panels):
        total += (4.0 if i % 2 else 2.0) * integrand(i * h)
    return total * h / 3.0


def optimal_r(n):
    # golden-section-ish ternary search on integer r (E is unimodal)
    lo, hi = 1, n - 1
    while hi - lo > 2:
        m1 = lo + (hi - lo) // 3
        m2 = hi - (hi - lo) // 3
        if expected_value(n, m1, panels=4000) < expected_value(n, m2, panels=4000):
            lo = m1 + 1
        else:
            hi = m2 - 1
    best = max(range(lo, hi + 1), key=lambda r: expected_value(n, r))
    return best, expected_value(n, best)


def simulate(n, r, trials, seed):
    rng = random.Random(seed)
    total = 0.0
    total_sq = 0.0
    for _ in range(trials):
        m = max(rng.expovariate(1.0) for _ in range(r))
        picked = None
        last = None
        for _ in range(n - r):
            x = rng.expovariate(1.0)
            last = x
            if x > m:
                picked = x
                break
        if picked is None:
            picked = last
        total += picked
        total_sq += picked * picked
    mean = total / trials
    var = total_sq / trials - mean * mean
    return mean, math.sqrt(var / trials)


def main():
    results = {}
    for n in (100, 1000, 10000, 100000):
        r_star, e_star = optimal_r(n)
        results[n] = (r_star, e_star)
        r_e = round(n / math.e)
        r_sqrt = round(math.sqrt(n)) - 1
        print(f"n={n} r*={r_star} x*={r_star/n:.4f} E*={e_star:.4f} "
              f"E(n/e={r_e})={expected_value(n, r_e):.4f} "
              f"E(sqrt-1={r_sqrt})={expected_value(n, r_sqrt):.4f}")
    print(f"ratio r*(10000)/r*(100) = {results[10000][0]/results[100][0]:.3f}")
    print(f"effective exponent = "
          f"{math.log(results[10000][0]/results[100][0])/math.log(100):.3f}")
    r_star = results[1000][0]
    mc_mean, mc_se = simulate(1000, r_star, 20000, seed=20261225)
    print(f"MC n=1000 r={r_star}: mean={mc_mean:.4f} se={mc_se:.4f} "
          f"integral={results[1000][1]:.4f}")


if __name__ == "__main__":
    main()
