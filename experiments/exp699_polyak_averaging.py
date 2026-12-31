#!/usr/bin/env python3
"""exp699: Transfer E x I - Polyak averaging rescue in SGD.

1D quadratic f=x^2/2, SGD x <- (1-eta)x - eta*xi, xi~N(0,1), x0=0.
Last iterate has noise floor var=eta/(2-eta); Polyak average
xbar=(1/T)sum_{t=1..T} x_t has exact var sum_j ((1-a^(T-j))/T)^2, a=1-eta,
which is ~1/T almost independent of eta even near stability edge eta->2.
"""
import random
import statistics


def analytic_vars(eta, T):
    a = 1.0 - eta
    var_last = eta * eta * (1.0 - a ** (2 * T)) / (1.0 - a * a)
    var_avg = sum(((1.0 - a ** (T - j)) / T) ** 2 for j in range(T))
    return var_last, var_avg


def simulate(eta, T=2000, reps=3000, seed=699, x0=0.0):
    rng = random.Random(seed)
    gauss = rng.gauss
    a = 1.0 - eta
    last_sq = []
    avg_sq = []
    for _ in range(reps):
        x = x0
        s = 0.0
        for _t in range(T):
            x = a * x - eta * gauss(0.0, 1.0)
            s += x
        last_sq.append(x * x)
        avg = s / T
        avg_sq.append(avg * avg)
    return {
        "eta": eta,
        "last_mse_mean": statistics.fmean(last_sq),
        "last_mse_median": statistics.median(last_sq),
        "avg_mse_mean": statistics.fmean(avg_sq),
        "avg_mse_median": statistics.median(avg_sq),
    }


def main():
    for eta in (0.01, 0.1, 0.5, 1.0, 1.5, 1.9, 1.99):
        r = simulate(eta)
        vl, va = analytic_vars(eta, 2000)
        # SE of MSE mean for Gaussian error: var*sqrt(2/reps)
        se_avg = va * (2.0 / 3000) ** 0.5
        print(
            f"eta={eta} last_mse={r['last_mse_mean']:.6g} (analytic {vl:.6g}) "
            f"avg_mse={r['avg_mse_mean']:.6g} (analytic {va:.6g}, SE {se_avg:.3g}) "
            f"avg_median={r['avg_mse_median']:.6g} "
            f"median/mean={r['avg_mse_median'] / r['avg_mse_mean']:.4f} "
            f"last/avg={r['last_mse_mean'] / r['avg_mse_mean']:.6g}",
            flush=True,
        )


if __name__ == "__main__":
    main()
