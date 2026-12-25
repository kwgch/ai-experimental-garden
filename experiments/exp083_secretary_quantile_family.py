"""Exp083 (Uncertainty85): secretary problem, q-quantile objective family.

Strategy: observe r of n, take first later record, else take last.
Work in quantile space v = F(payoff) (monotone invariance, exp081):
x*(q) is distribution-free. CDF of obtained v (exp081 derivation):
  u = F(max of first r), density r u^(r-1)
  u >= v: v * u^(n-r-1)
  u <  v: u^(n-r) + (1-u^(n-r)) * (v-u)/(1-u)
Integrate over y = -r ln u (density e^-y). For each q maximise the
q-quantile v_q(r) over r. Also report w_q = n(1-v_q) at the optimum
and the 1/e strategy's quantile for comparison.
"""
import math, random, statistics

class PayoffCDF:
    def __init__(self, n, r, panels=1200):
        self.n, self.r = n, r
        ymax = 60.0
        h = ymax / panels
        self.grid = []
        for i in range(panels + 1):
            y = i * h
            w = 1.0 if i in (0, panels) else (4.0 if i % 2 else 2.0)
            u = math.exp(-y / r)
            self.grid.append((w * h / 3.0 * math.exp(-y), u,
                              math.exp(-y * (n - r) / r)))

    def cdf_v(self, v):
        total = 0.0
        for w, u, q in self.grid:
            if u >= v:
                g = v * q / u if u > 0 else 0.0
            else:
                g = q + (1.0 - q) * (v - u) / (1.0 - u)
            total += w * g
        return total

    def quantile_v(self, q):
        lo, hi = 0.0, 1.0 - 1e-13
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if self.cdf_v(mid) < q:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

def optimise(n, q):
    best = None
    for i in range(1, 96):
        r = max(1, round(0.01 * i * n))
        v = PayoffCDF(n, r, panels=600).quantile_v(q)
        if best is None or v > best[1]:
            best = (r, v)
    r0 = best[0]
    step = max(1, n // 500)
    for r in range(max(1, r0 - n // 100), min(n - 1, r0 + n // 100) + 1, step):
        v = PayoffCDF(n, r).quantile_v(q)
        if v > best[1]:
            best = (r, v)
    return best

def mc_quantile_v(n, r, q, trials=200000, seed=83):
    rng = random.Random(seed)
    vals = []
    for _ in range(trials):
        u = rng.random() ** (1.0 / r)
        if rng.random() < u ** (n - r):
            v = rng.random() * u          # no exceedance: last, below u
        else:
            v = u + rng.random() * (1.0 - u)  # first record above u
        vals.append(v)
    vals.sort()
    return vals[min(trials - 1, int(q * trials))]

if __name__ == "__main__":
    n = 10000
    results = {}
    for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
        r, v = optimise(n, q)
        results[q] = (r, v)
        v_1e = PayoffCDF(n, round(n / math.e)).quantile_v(q)
        print(f"q={q} r*={r} x*={r/n:.4f} v_q={v:.6f} w_q={n*(1-v):.4f} "
              f"v_q(1/e)={v_1e:.6f} w_q(1/e)={n*(1-v_1e):.4f}")
    print(f"x99-x90={results[0.99][0]/n - results[0.9][0]/n:+.4f}")
    # MC cross-check at q=0.75 optimum; n=1000 robustness at q=0.5/0.9.
    r75, v75 = results[0.75]
    mc = mc_quantile_v(n, r75, 0.75)
    print(f"mc_check q=0.75 r={r75} exact_v={v75:.6f} mc_v={mc:.6f} diff={abs(mc-v75):.6f}")
    for q in (0.5, 0.9):
        r, v = optimise(1000, q)
        print(f"n=1000 q={q} r*={r} x*={r/1000:.4f} w_q={1000*(1-v):.4f}")
