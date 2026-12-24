"""Exp074 (Uncertainty77): secretary problem, expected-value objective, Pareto values.

Strategy: observe r, take first later record, else take last.
Given M=max of first r, u=F(M): payoff mean =
  (1-u^(n-r)) * E[X|X>M] + u^(n-r) * E[X|X<=M].
Integrate over y=-r ln u (density e^-y) with y=s^3 to tame the s=0 end.
Scaling-limit prediction: x*=alpha^(-alpha/(alpha-1)).
"""
import math, random

def expected_payoff(n, r, alpha, panels=4000):
    if r <= 0 or r >= n:
        return alpha / (alpha - 1.0)
    mean = alpha / (alpha - 1.0)
    smax = 60.0 ** (1.0 / 3.0)
    h = smax / panels
    total = 0.0
    for i in range(panels + 1):
        s = i * h
        if s == 0.0:
            f = 0.0
        else:
            y = s ** 3
            u = math.exp(-y / r)
            # t = (1-u)^(-1/alpha); 1-u = -expm1(-y/r) for accuracy
            one_minus_u = -math.expm1(-y / r)
            t = one_minus_u ** (-1.0 / alpha)
            mu = mean * t
            nu = mean * (1.0 - t ** (1.0 - alpha)) / u
            q = math.exp(-y * (n - r) / r)  # u^(n-r)
            f = math.exp(-y) * ((1.0 - q) * mu + q * nu) * 3.0 * s * s
        w = 1.0 if i in (0, panels) else (4.0 if i % 2 else 2.0)
        total += w * f
    return total * h / 3.0

def mc_payoff(n, r, alpha, trials, seed):
    rng = random.Random(seed)
    tot = tot2 = 0.0
    for _ in range(trials):
        u = rng.random() ** (1.0 / r)          # F(M)
        M = (1.0 - u) ** (-1.0 / alpha)
        q = u ** (n - r)
        if rng.random() < q:                    # no later record: last, given <=M
            x = (1.0 - rng.random() * u) ** (-1.0 / alpha)
        else:                                   # first exceedance, Pareto above M
            x = M * rng.random() ** (-1.0 / alpha)
        tot += x
        tot2 += x * x
    mean = tot / trials
    var = tot2 / trials - mean * mean
    return mean, math.sqrt(var / trials)

def optimise(n, alpha):
    best = None
    x = 0.01
    while x <= 0.6001:
        r = max(1, round(x * n))
        e = expected_payoff(n, r, alpha, panels=2000)
        if best is None or e > best[1]:
            best = (r, e)
        x += 0.005
    # refine +-0.01 in x at 0.001 steps
    r0 = best[0]
    for dr in range(-100, 101, 10):
        r = r0 + dr
        if 1 <= r < n:
            e = expected_payoff(n, r, alpha, panels=4000)
            if e > best[1]:
                best = (r, e)
    return best

def main():
    n = 10000
    for alpha in (1.5, 2.0, 3.0):
        r, e = optimise(n, alpha)
        x_star = r / n
        limit_x = alpha ** (-alpha / (alpha - 1.0))
        e_1e = expected_payoff(n, round(n / math.e), alpha)
        scale = n ** (1.0 / alpha)
        print(f"alpha={alpha} r*={r} x*={x_star:.4f} limit_x={limit_x:.4f} "
              f"E*={e:.6f} E*/n^(1/a)={e/scale:.6f} E(1/e)={e_1e:.6f} "
              f"norm_loss_1e={(e-e_1e)/scale:.6f}")
    # MC cross-check, alpha=2 at r=2500
    exact = expected_payoff(n, 2500, 2.0)
    mc, se = mc_payoff(n, 2500, 2.0, 40000, seed=74)
    print(f"mc_check alpha=2 r=2500 exact={exact:.6f} mc={mc:.6f} se={se:.6f} diff_se={abs(exact-mc)/se:.2f}")

if __name__ == "__main__":
    main()
