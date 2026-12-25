"""Exp081 (Uncertainty79): Pareto secretary, median objective.

Strategy: observe r, take first later record, else take last.
Let u=F(max of first r), density r u^(r-1); v=F(t). Payoff CDF at t:
  u >= v: v * u^(n-r-1)          (no exceedance, last <= t)
  u <  v: u^(n-r) + (1-u^(n-r)) * (v-u)/(1-u)
Integrate over y=-r ln u (density e^-y). Median payoff from CDF=1/2,
optimise observation rate x=r/n over a grid. alpha<=1 included
(mean infinite, median finite).
"""
import math, random, statistics

class PayoffCDF:
    def __init__(self, n, r, panels=1200):
        self.n, self.r = n, r
        ymax = 60.0
        h = ymax / panels
        self.grid = []  # (weight*e^-y, u, u^(n-r))
        for i in range(panels + 1):
            y = i * h
            w = 1.0 if i in (0, panels) else (4.0 if i % 2 else 2.0)
            u = math.exp(-y / r)
            self.grid.append((w * h / 3.0 * math.exp(-y), u,
                              math.exp(-y * (n - r) / r)))

    def cdf_v(self, v):
        n, r = self.n, self.r
        total = 0.0
        for w, u, q in self.grid:  # q = u^(n-r)
            if u >= v:
                g = v * q / u if u > 0 else 0.0
            else:
                g = q + (1.0 - q) * (v - u) / (1.0 - u)
            total += w * g
        return total

    def median_v(self):
        lo, hi = 0.0, 1.0 - 1e-12
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if self.cdf_v(mid) < 0.5:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

def median_payoff(n, r, alpha):
    v = PayoffCDF(n, r).median_v()
    return (1.0 - v) ** (-1.0 / alpha), v

def optimise(n, alpha):
    best = None
    xs = [0.01 * i for i in range(1, 51)]
    for x in xs:
        r = max(1, round(x * n))
        med, _ = median_payoff(n, r, alpha)
        if best is None or med > best[1]:
            best = (r, med)
    r0 = best[0]
    for dr in range(-100, 101, 20):
        r = r0 + dr
        if 1 <= r < n:
            med, _ = median_payoff(n, r, alpha)
            if med > best[1]:
                best = (r, med)
    return best

def mc_median(n, r, alpha, trials=200000, seed=81):
    rng = random.Random(seed)
    vals = []
    for _ in range(trials):
        u = rng.random() ** (1.0 / r)
        M = (1.0 - u) ** (-1.0 / alpha)
        if rng.random() < u ** (n - r):
            x = (1.0 - rng.random() * u) ** (-1.0 / alpha)
        else:
            x = M * rng.random() ** (-1.0 / alpha)
        vals.append(x)
    return statistics.median(vals)

MEAN_X = {1.5: 0.297, 2.0: 0.253, 3.0: 0.203}  # exp074, n=10000

if __name__ == "__main__":
    n = 10000
    for alpha in (0.8, 1.5, 2.0, 3.0):
        r, med = optimise(n, alpha)
        med_1e, _ = median_payoff(n, round(n / math.e), alpha)
        print(f"alpha={alpha} r*={r} x*={r/n:.4f} median*={med:.6f} "
              f"median_1e={med_1e:.6f} ratio_1e={med_1e/med:.4f} "
              f"mean_objective_x={MEAN_X.get(alpha)}")
        if alpha == 2.0:
            mc = mc_median(n, r, alpha)
            print(f"mc_check alpha=2 r={r} exact_median={med:.6f} "
                  f"mc_median={mc:.6f} rel_diff={abs(mc-med)/med:.4f}")
