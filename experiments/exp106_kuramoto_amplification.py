#!/usr/bin/env python3
"""Follow-up 106 (Uncertainty 108): Kuramoto finite-N fluctuation
amplification below Kc and critical scaling at Kc.

Linear response predicts Var amplification 1/(1-K/Kc), so
mean r * sqrt(N) = (sqrt(pi)/2) / sqrt(1-K/2) for Cauchy gamma=1 (Kc=2).
At K=Kc, mean-field critical scaling gives r ~ N^(-1/4).
Alternatives: no amplification (flat 0.886), or saturation at Kc
(r ratio 1 across N instead of 2 for N ratio 16).
"""
import argparse
import json
import math

import numpy as np


def simulate_many(n, K, trials, seed, dt=0.1, t_total=240.0, t_discard=120.0):
    rng = np.random.default_rng(seed)
    omega = rng.standard_cauchy((trials, n))
    theta = rng.uniform(0, 2 * np.pi, (trials, n))

    def deriv_m(th):
        z = np.exp(1j * th).mean(axis=1, keepdims=True)
        return omega + K * np.imag(z * np.exp(-1j * th))

    steps = int(t_total / dt)
    discard = int(t_discard / dt)
    r_sum = np.zeros(trials)
    r_count = 0
    for s in range(steps):
        k1 = deriv_m(theta)
        k2 = deriv_m(theta + 0.5 * dt * k1)
        theta = (theta + dt * k2) % (2 * np.pi)
        if s >= discard:
            r_sum += np.abs(np.exp(1j * theta).mean(axis=1))
            r_count += 1
    return r_sum / r_count


def aggregate(n, K, trials, seed, **kw):
    vals = simulate_many(n, K, trials, seed, **kw)
    return {"n": n, "K": K, "trials": trials, "seed": seed,
            "r_mean": float(vals.mean()),
            "r_se": float(vals.std(ddof=1) / math.sqrt(len(vals))),
            "r_trial_sd": float(vals.std(ddof=1)),
            "r_sqrt_n": float(vals.mean() * math.sqrt(n))}


def linear_prediction(K):
    return (math.sqrt(math.pi) / 2) / math.sqrt(1 - K / 2) if K < 2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(aggregate(200, 1.0, 2, seed=1,
                                   t_total=40.0, t_discard=20.0)))
        return
    specs = [
        (2000, 0.0, 16, 20261801, dict(t_total=120.0, t_discard=40.0)),
        (2000, 1.0, 16, 20261802, dict(t_total=160.0, t_discard=60.0)),
        (2000, 1.5, 16, 20261803, dict(t_total=200.0, t_discard=80.0)),
        (2000, 1.9, 16, 20261804, dict()),
        (2000, 2.0, 16, 20261805, dict()),
        (400, 1.9, 32, 20261806, dict()),
        (6400, 1.9, 8, 20261807, dict()),
        (400, 2.0, 32, 20261808, dict()),
        (6400, 2.0, 8, 20261809, dict()),
        (2000, 1.5, 16, 777401, dict(t_total=200.0, t_discard=80.0)),
    ]
    for n, K, trials, seed, kw in specs:
        r = aggregate(n, K, trials, seed, **kw)
        r["linear_r_sqrt_n"] = linear_prediction(K)
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
