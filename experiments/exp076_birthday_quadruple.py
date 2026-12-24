"""Exp076: quadruple birthday threshold; does the Poisson slack grow?

P(no bin gets >=4 of k balls) = k! [x^k] prod_b (1 + p_b x + (p_b x)^2/2
+ (p_b x)^3/6).  The coefficient is extracted by Cauchy's integral on a
circle of saddlepoint radius r (r f'(r)/f(r) = k/m for uniform bins),
evaluated with the trapezoid rule, which converges spectrally for
analytic periodic integrands.  Cross-checked against the EGF combine
recurrence of exp073 at small m and against Monte Carlo.
"""
import cmath, math, random

def _f(z):
    return 1 + z + z * z / 2 + z ** 3 / 6

def _saddle_radius(m, k):
    # solve r f'(r)/f(r) = k/m for r>0 by bisection; LHS increases 0 -> 3
    target = k / m
    lo, hi = 1e-12, 50.0
    for _ in range(200):
        r = (lo + hi) / 2
        val = r * (1 + r + r * r / 2) / _f(r)
        if val < target:
            lo = r
        else:
            hi = r
    return (lo + hi) / 2

def prob_no_quadruple_uniform(m, k, npts=4096):
    if k < 4:
        return 1.0
    r = _saddle_radius(m, k)
    scale = m * math.log(_f(r)) - k * math.log(r)  # log integrand at theta=0
    total = 0j
    for j in range(npts):
        theta = 2 * math.pi * j / npts
        z = r * cmath.exp(1j * theta)
        total += cmath.exp(m * cmath.log(_f(z)) - k * cmath.log(z) - scale)
    # P = k! [x^k] f(x)^m / m^k, assembled in log space
    logp = scale + math.lgamma(k + 1) - k * math.log(m)
    return (math.exp(logp) * total / npts).real

def prob_no_quadruple_hotcold(k, npts=8192):
    # 1000 hot bins p=0.0005, 9000 cold bins p=0.5/9000.
    # Saddle radius on the scaled variable y where bin factor is f(p*y);
    # choose r so expected total = k: sum_b p r f'(pr)/f(pr) = k.
    groups = [(1000, 0.0005), (9000, 0.5 / 9000)]
    def mean_total(r):
        return sum(cnt * p * r * (1 + p * r + (p * r) ** 2 / 2) / _f(p * r)
                   for cnt, p in groups)
    lo, hi = 1e-9, 1e7
    for _ in range(200):
        r = math.sqrt(lo * hi)
        if mean_total(r) < k:
            lo = r
        else:
            hi = r
    r = math.sqrt(lo * hi)
    scale = sum(cnt * math.log(_f(p * r)) for cnt, p in groups) - k * math.log(r)
    total = 0j
    for j in range(npts):
        theta = 2 * math.pi * j / npts
        y = r * cmath.exp(1j * theta)
        logg = sum(cnt * cmath.log(_f(p * y)) for cnt, p in groups)
        total += cmath.exp(logg - k * cmath.log(y) - scale)
    logp = scale + math.lgamma(k + 1)
    return (math.exp(logp) * total / npts).real

def find_k50(prob_no, lo, hi):
    # smallest k in [lo,hi] with P(exists) >= 0.5; prob_no decreasing in k
    while lo < hi:
        mid = (lo + hi) // 2
        if 1 - prob_no(mid) >= 0.5:
            hi = mid
        else:
            lo = mid + 1
    return lo

def mc_quadruple(m, k, trials, seed):
    rng = random.Random(seed)
    hits = 0
    for _ in range(trials):
        counts = {}
        hit = False
        for _ in range(k):
            b = rng.randrange(m)
            c = counts.get(b, 0) + 1
            if c >= 4:
                hit = True
                break
            counts[b] = c
        hits += hit
    return hits / trials

def mean_quadruples_uniform(m, k):
    return math.comb(k, 4) / m ** 3

def main():
    m = 10000
    k50 = find_k50(lambda k: prob_no_quadruple_uniform(m, k), 1500, 3000)
    print(f"uniform m={m} k50={k50} P={1-prob_no_quadruple_uniform(m,k50):.6f} "
          f"P_prev={1-prob_no_quadruple_uniform(m,k50-1):.6f} "
          f"mean_quad={mean_quadruples_uniform(m,k50):.6f}")
    # trapezoid refinement check
    p1 = prob_no_quadruple_uniform(m, k50, npts=2048)
    p2 = prob_no_quadruple_uniform(m, k50, npts=8192)
    print(f"refinement npts2048_vs_8192 diff={abs(p1-p2):.3e}")
    kh = find_k50(prob_no_quadruple_hotcold, 300, 1500)
    sum_p4 = 1000 * 0.0005 ** 4 + 9000 * (0.5 / 9000) ** 4
    print(f"hotcold k50={kh} P={1-prob_no_quadruple_hotcold(kh):.6f} "
          f"ratio_to_uniform={kh/k50:.6f} mean_quad={math.comb(kh,4)*sum_p4:.6f}")
    exact = 1 - prob_no_quadruple_uniform(1000, 380)
    mc = mc_quadruple(1000, 380, 20000, seed=76)
    se = math.sqrt(mc * (1 - mc) / 20000)
    print(f"m=1000 k=380 exact_P={exact:.6f} mc={mc:.6f} se={se:.6f} "
          f"diff_se={abs(exact-mc)/se:.2f} mean_quad={mean_quadruples_uniform(1000,380):.6f}")

if __name__ == "__main__":
    main()
