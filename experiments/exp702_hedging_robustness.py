"""exp702: vol-misspecification variance floor, cost-optimum scaling,
drift robustness, put-call parity identity, strike dependence (exp701系)."""
import math

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp701_delta_hedging import hedge_errors, stats


def main():
    # vol misspecification: hedge delta from sigma_h, bought at sigma=0.2 price
    for sh in (0.3, 0.1):
        rng = np.random.default_rng(702)
        res = hedge_errors(rng, 20000, [250, 1000], sigma_hedge=sh)
        sds = {}
        for n in (250, 1000):
            err, _ = res[n]
            mean, sd, med, skew = stats(err)
            sds[n] = sd
            print(f"sh={sh} N={n} mean={mean:.4f} sd={sd:.4f} "
                  f"median={med:.4f} skew={skew:.3f}")
        print(f"sh={sh} sd1000/sd250={sds[1000]/sds[250]:.3f}")

    # cost sweep on nested grids up to 2000
    rng = np.random.default_rng(2702)
    grids = [10, 25, 50, 100, 250, 500, 1000, 2000]
    res = hedge_errors(rng, 8000, grids, fine=2000)
    for c in (0.0001, 0.001, 0.01):
        rms = {}
        for n in grids:
            err, turn = res[n]
            rms[n] = float(np.sqrt(np.mean((err - c * turn) ** 2)))
        best = min(rms, key=rms.get)
        print(f"cost={c} rms=" +
              " ".join(f"N{n}:{rms[n]:.3f}" for n in grids) +
              f" bestN={best} bestRMS={rms[best]:.3f}")

    # drift robustness
    rng = np.random.default_rng(3702)
    res = hedge_errors(rng, 20000, [250], mu=0.1)
    mean, sd, med, skew = stats(res[250][0])
    print(f"mu=0.1 N=250 mean={mean:.4f} sd={sd:.4f} median={med:.4f}")

    # skewness scaling (base case, fresh seed)
    rng = np.random.default_rng(4702)
    res = hedge_errors(rng, 20000, [250, 1000])
    sk = {}
    for n in (250, 1000):
        mean, sd, med, skew = stats(res[n][0])
        sk[n] = skew
        print(f"base N={n} mean={mean:.4f} sd={sd:.4f} skew={skew:.3f}")
    print(f"skew1000/skew250={sk[1000]/sk[250]:.3f}")

    # put-call parity: hedging errors identical pathwise
    rng_a = np.random.default_rng(5702)
    call = hedge_errors(rng_a, 2000, [250])[250][0]
    rng_b = np.random.default_rng(5702)
    put = hedge_errors(rng_b, 2000, [250], put=True)[250][0]
    print(f"parity max|call-put|={np.max(np.abs(call - put)):.3e}")

    # strike dependence
    for strike in (80.0, 120.0):
        rng = np.random.default_rng(6702)
        res = hedge_errors(rng, 20000, [250], strike=strike)
        mean, sd, med, skew = stats(res[250][0])
        print(f"K={strike:.0f} N=250 mean={mean:.4f} sd={sd:.4f} "
              f"median={med:.4f} skew={skew:.3f}")


if __name__ == "__main__":
    main()
