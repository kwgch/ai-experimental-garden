#!/usr/bin/env python3
"""exp700: Polyak averaging follow-up - finite T, bias, dimension, heavy tail.

- T sweep at eta=0.1 (checkpoints on same trajectories)
- x0=20: full average keeps bias x0/(eta*T); tail (second half) average
  removes it exponentially, at 2x variance cost when x0=0
- d=100: total MSE median/mean -> chi2_100 median ratio ~0.993
  (exact Gaussian representation: avg error per coord ~ N(0, var_avg))
- t3 noise scaled to var 1 (xi = Z/sqrt(V), V~chi2_3): averaging CLT-izes,
  last iterate keeps heavy tail
"""
import random
import statistics


def analytic_avg_var(eta, T):
    a = 1.0 - eta
    return sum(((1.0 - a ** (T - j)) / T) ** 2 for j in range(T))


def t_sweep(eta=0.1, reps=2000, seed=700):
    rng = random.Random(seed)
    gauss = rng.gauss
    a = 1.0 - eta
    checkpoints = (100, 1000, 10000)
    sq = {T: [] for T in checkpoints}
    for _ in range(reps):
        x = 0.0
        s = 0.0
        for t in range(1, 10001):
            x = a * x - eta * gauss(0.0, 1.0)
            s += x
            if t in sq:
                avg = s / t
                sq[t].append(avg * avg)
    return {T: statistics.fmean(v) for T, v in sq.items()}


def bias_run(x0=20.0, eta=0.1, T=1000, reps=3000, seed=701):
    rng = random.Random(seed)
    gauss = rng.gauss
    a = 1.0 - eta
    full_sq, tail_sq = [], []
    for _ in range(reps):
        x = x0
        s = 0.0
        s_tail = 0.0
        for t in range(1, T + 1):
            x = a * x - eta * gauss(0.0, 1.0)
            s += x
            if t > T // 2:
                s_tail += x
        full_sq.append((s / T) ** 2)
        tail_sq.append((s_tail / (T - T // 2)) ** 2)
    return statistics.fmean(full_sq), statistics.fmean(tail_sq)


def dimension_ratio(d=100, reps=20000, seed=702):
    rng = random.Random(seed)
    gauss = rng.gauss
    totals = []
    for _ in range(reps):
        totals.append(sum(gauss(0.0, 1.0) ** 2 for _ in range(d)))
    return statistics.median(totals) / statistics.fmean(totals)


def t3_run(eta=0.1, T=2000, reps=3000, seed=703):
    rng = random.Random(seed)
    gauss = rng.gauss
    a = 1.0 - eta
    last_sq, avg_sq = [], []
    for _ in range(reps):
        x = 0.0
        s = 0.0
        for _t in range(T):
            z = gauss(0.0, 1.0)
            v = gauss(0.0, 1.0) ** 2 + gauss(0.0, 1.0) ** 2 + gauss(0.0, 1.0) ** 2
            xi = z / (v ** 0.5)  # t3 scaled to variance 1
            x = a * x - eta * xi
            s += x
        last_sq.append(x * x)
        avg_sq.append((s / T) ** 2)
    return {
        "last_mean": statistics.fmean(last_sq),
        "last_median": statistics.median(last_sq),
        "avg_mean": statistics.fmean(avg_sq),
        "avg_median": statistics.median(avg_sq),
    }


def main():
    ts = t_sweep()
    for T, v in ts.items():
        print(f"T={T} avg_mse={v:.6g} analytic={analytic_avg_var(0.1, T):.6g}", flush=True)
    print(f"ratio T100/T10000={ts[100] / ts[10000]:.4f}", flush=True)
    full, tail = bias_run()
    print(f"x0=20 full_avg_mse={full:.6g} tail_avg_mse={tail:.6g} tail/full={tail / full:.4f}", flush=True)
    print(f"d100 median/mean={dimension_ratio():.4f}", flush=True)
    r = t3_run()
    print(
        f"t3 last_mean={r['last_mean']:.6g} last_median/mean={r['last_median'] / r['last_mean']:.4f} "
        f"avg_mean={r['avg_mean']:.6g} avg_median/mean={r['avg_median'] / r['avg_mean']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
