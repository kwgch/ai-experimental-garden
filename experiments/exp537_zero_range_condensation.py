#!/usr/bin/env python3
"""Zero-range process stationary condensation, exact conditional sampling.

Sites L, particles N fixed. Hop rate out of a site with k>=1 particles:
u(k)=1+b/k (u(0)=0). Stationary measure is product form conditioned on
total N: P(n_1..n_L) prop prod_i w_{n_i}, w_0=1,
w_n = prod_{k=1}^n 1/u(k) ~ Gamma(1+b) n^{-b}.
Grand-canonical (fugacity z=1) mean rho_c = 1/(b-2) for b>2 (exact:
b=4 -> 0.5, b=3 -> 1). For rho>rho_c the excess (rho-rho_c)L should
condense on a single site while the background stays at rho_c.
Alternative mechanism: u(k)=k (independent particles) gives w_n=1/n!,
Poisson background, max O(log L / log log L), no condensate.
Sampling is exact via DP over sites (partition-function table), then
sequential conditional sampling. No dynamics, no equilibration issue.
"""
import math
import random
import statistics

import numpy as np


def weights(b, nmax, mode="zrp"):
    w = np.empty(nmax + 1)
    w[0] = 1.0
    for n in range(1, nmax + 1):
        u = n if mode == "independent" else 1.0 + b / n
        w[n] = w[n - 1] / u
    return w


def dp_table(w, L, N):
    """dp[l][m] prop P(l sites hold m particles); each row rescaled."""
    dp = np.zeros((L + 1, N + 1))
    dp[0][0] = 1.0
    for l in range(1, L + 1):
        conv = np.convolve(dp[l - 1], w)[: N + 1]
        scale = conv.max()
        dp[l] = conv / scale if scale > 0 else conv
    return dp


def sample_one(dp, w, L, N, rng):
    occ = []
    remaining = N
    for site in range(L):
        sites_left = L - site - 1
        hi = remaining  # max this site can take
        # p(n) prop w[n] * dp[sites_left][remaining-n]
        probs = w[: hi + 1] * dp[sites_left][
            [remaining - n for n in range(hi + 1)]]
        total = probs.sum()
        x = rng.random() * total
        n = int(np.searchsorted(np.cumsum(probs), x))
        n = min(n, hi)
        occ.append(n)
        remaining -= n
    assert remaining == 0 and sum(occ) == N
    return occ


def summarize(samples, N):
    maxfrac, second, bgmean, maxcount = [], [], [], []
    for occ in samples:
        s = sorted(occ, reverse=True)
        maxcount.append(s[0])
        maxfrac.append(s[0] / N)
        second.append(s[1])
        bgmean.append((N - s[0]) / (len(occ) - 1))
    def stats(v):
        return (statistics.mean(v), statistics.median(v),
                statistics.pstdev(v),
                statistics.pstdev(v) / math.sqrt(len(v)))
    return {k: stats(v) for k, v in
            [("maxfrac", maxfrac), ("maxcount", maxcount),
             ("second", second), ("bgmean", bgmean)]}


def run_condition(label, L, N, b, reps, seed, mode="zrp"):
    w = weights(b, N, mode)
    dp = dp_table(w, L, N)
    rng = random.Random(seed)
    samples = [sample_one(dp, w, L, N, rng) for _ in range(reps)]
    out = summarize(samples, N)
    print(f"COND {label} L={L} N={N} b={b} mode={mode} reps={reps}")
    for k, (mean, med, sd, se) in out.items():
        print(f"  {k}: mean={mean:.4f} median={med:.4f} sd={sd:.4f} se={se:.4f}")
    return out


def rho_c_exact(b):
    return 1.0 / (b - 2.0)


def main():
    print("theory rho_c b=4:", rho_c_exact(4), "b=3:", rho_c_exact(3))
    print("theory condensate frac b4 rho2:", (2 - 0.5) / 2,
          "b3 rho2:", (2 - 1.0) / 2)
    run_condition("main_b4_rho2", 200, 400, 4.0, 400, seed=53701)
    run_condition("robust_b3_rho2", 200, 400, 3.0, 400, seed=53702)
    run_condition("alt_independent", 200, 400, 0.0, 400, seed=53703,
                  mode="independent")
    run_condition("subcritical_b4_rho0.25", 200, 50, 4.0, 400, seed=53704)


if __name__ == "__main__":
    main()
