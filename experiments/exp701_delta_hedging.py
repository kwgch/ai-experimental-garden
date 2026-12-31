"""exp701: discrete delta-hedging error scaling, skewness, turnover, cost optimum.

Long ATM call S0=K=100, sigma=0.2, T=1, r=0. Hedge error per path:
E = payoff - P0 - sum_i Delta(t_i, S_i) * (S_{i+1} - S_i)
Turnover = sum over rebalances |Delta_{i+1}-Delta_i| * S_{i+1}
(initial trade and final unwind excluded).
"""
import math

import numpy as np
from scipy.special import ndtr

S0, K, SIG, T = 100.0, 100.0, 0.2, 1.0


def bs_price_delta(S, tau, sigma=SIG, strike=K):
    d1 = (np.log(S / strike) + 0.5 * sigma**2 * tau) / (sigma * np.sqrt(tau))
    price = S * ndtr(d1) - strike * ndtr(d1 - sigma * np.sqrt(tau))
    return price, ndtr(d1)


def hedge_errors(rng, reps, grids, fine=1000, mu=0.0, sigma_hedge=SIG,
                 strike=K, put=False):
    """Return dict N -> (errors, turnovers) on nested grids sharing paths."""
    price0, _ = bs_price_delta(np.array([S0]), T, SIG, strike)
    price0 = float(price0[0])
    if put:
        price0 = price0 - S0 + strike  # parity, r=0
    errs = {n: [] for n in grids}
    turns = {n: [] for n in grids}
    chunk = 2000
    dt = T / fine
    for start in range(0, reps, chunk):
        m = min(chunk, reps - start)
        z = rng.standard_normal((m, fine))
        log_s = np.log(S0) + np.cumsum(
            (mu - 0.5 * SIG**2) * dt + SIG * math.sqrt(dt) * z, axis=1)
        s_path = np.exp(np.hstack([np.full((m, 1), math.log(S0)), log_s]))
        payoff = (np.maximum(strike - s_path[:, -1], 0.0) if put
                  else np.maximum(s_path[:, -1] - strike, 0.0))
        for n in grids:
            step = fine // n
            idx = np.arange(0, fine + 1, step)
            s_grid = s_path[:, idx]
            taus = T - idx[:-1] * dt
            _, delta = bs_price_delta(s_grid[:, :-1], taus[None, :],
                                      sigma_hedge, strike)
            if put:
                delta = delta - 1.0
            gains = np.sum(delta * np.diff(s_grid, axis=1), axis=1)
            errs[n].append(payoff - price0 - gains)
            d_delta = np.abs(np.diff(delta, axis=1))
            turns[n].append(np.sum(d_delta * s_grid[:, 1:-1], axis=1)
                            if n > 1 else np.zeros(m))
    return {n: (np.concatenate(errs[n]), np.concatenate(turns[n]))
            for n in grids}


def stats(x):
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    med = float(np.median(x))
    skew = float(np.mean(((x - mean) / sd) ** 3))
    return mean, sd, med, skew


def main():
    rng = np.random.default_rng(701)
    reps = 20000
    grids = [10, 50, 250, 1000]
    res = hedge_errors(rng, reps, grids)
    price0, delta0 = bs_price_delta(np.array([S0]), T)
    print(f"price0={float(price0[0]):.4f} delta0={float(delta0[0]):.4f} reps={reps}")
    sds = {}
    for n in grids:
        err, turn = res[n]
        mean, sd, med, skew = stats(err)
        sds[n] = sd
        rms_cost = float(np.sqrt(np.mean((err - 0.001 * turn) ** 2)))
        print(f"N={n} mean={mean:.4f} sd={sd:.4f} median={med:.4f} "
              f"skew={skew:.3f} turnover_mean={np.mean(turn):.1f} "
              f"turnover_median={np.median(turn):.1f} rms_c0.1%={rms_cost:.4f} "
              f"se_sd={sd/math.sqrt(2*reps):.4f}")
    print(f"sd50/sd250={sds[50]/sds[250]:.3f}")
    # alternative mechanisms on independent paths: unhedged / static delta
    rng2 = np.random.default_rng(1701)
    z = rng2.standard_normal(200000)
    s_t = S0 * np.exp(-0.5 * SIG**2 + SIG * z)
    payoff = np.maximum(s_t - K, 0.0)
    unhedged = payoff - float(price0[0])
    static = unhedged - float(delta0[0]) * (s_t - S0)
    print(f"unhedged sd={np.std(unhedged, ddof=1):.3f} mean={np.mean(unhedged):.4f}")
    print(f"static sd={np.std(static, ddof=1):.3f} mean={np.mean(static):.4f} "
          f"static/sd250={np.std(static, ddof=1)/sds[250]:.2f}")


if __name__ == "__main__":
    main()
