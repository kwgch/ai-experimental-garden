#!/usr/bin/env python3
"""Experiment 103: Kuramoto synchronization transition.

Mean-field form: dtheta_i/dt = omega_i + K*r*sin(psi - theta_i),
r*exp(i psi) = mean(exp(i theta)).
For Lorentzian (Cauchy) natural frequencies with half-width gamma,
Kc = 2*gamma and r = sqrt(1 - Kc/K) for K > Kc exactly (Ott-Antonsen).
Below Kc the measured r should be a finite-size fluctuation ~ 1/sqrt(N),
and a fully aligned initial condition should decay to the same level
(no hysteresis).  Robustness: Gaussian frequencies (Kc = 2/(pi g(0))
= 1.596 for sigma=1, lighter tails -> much larger r at the same K).
"""
import argparse
import json
import math

import numpy as np


def order_parameter(theta):
    z = np.exp(1j * theta).mean()
    return abs(z), np.angle(z)


def deriv(theta, omega, K):
    r, psi = order_parameter(theta)
    return omega + K * r * np.sin(psi - theta)


def simulate(n, K, seed, dist="cauchy", aligned=False,
             dt=0.1, t_total=120.0, t_discard=70.0):
    rng = np.random.default_rng(seed)
    if dist == "cauchy":
        omega = rng.standard_cauchy(n)  # gamma = 1
    elif dist == "gauss":
        omega = rng.standard_normal(n)
    else:
        raise ValueError(dist)
    theta = np.zeros(n) if aligned else rng.uniform(0, 2 * np.pi, n)
    steps = int(t_total / dt)
    discard = int(t_discard / dt)
    rs = []
    for s in range(steps):
        # midpoint (RK2) step
        k1 = deriv(theta, omega, K)
        k2 = deriv(theta + 0.5 * dt * k1, omega, K)
        theta = (theta + dt * k2) % (2 * np.pi)
        if s >= discard:
            rs.append(order_parameter(theta)[0])
    rs = np.array(rs)
    return {"n": n, "K": K, "dist": dist, "aligned": aligned,
            "r_mean": float(rs.mean()), "r_sd": float(rs.std()),
            "r_last": float(rs[-1])}


def simulate_many(n, K, trials, seed, dist="cauchy", aligned=False,
                  dt=0.1, t_total=120.0, t_discard=70.0):
    """All trials at once as a (trials, n) matrix; same model as simulate."""
    rng = np.random.default_rng(seed)
    if dist == "cauchy":
        omega = rng.standard_cauchy((trials, n))
    elif dist == "gauss":
        omega = rng.standard_normal((trials, n))
    else:
        raise ValueError(dist)
    theta = (np.zeros((trials, n)) if aligned
             else rng.uniform(0, 2 * np.pi, (trials, n)))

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
    out = {"n": n, "K": K, "trials": trials, "seed": seed,
           "dist": kw.get("dist", "cauchy"),
           "aligned": kw.get("aligned", False),
           "r_mean": float(vals.mean()),
           "r_se": float(vals.std(ddof=1) / math.sqrt(len(vals))),
           "r_trial_sd": float(vals.std(ddof=1))}
    return out


def theory_r_cauchy(K, gamma=1.0):
    kc = 2 * gamma
    return math.sqrt(1 - kc / K) if K > kc else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(aggregate(200, 3.0, 2, seed=1,
                                   dt=0.05, t_total=40.0, t_discard=20.0)))
        return
    specs = [
        (2000, 1.0, 16, 20261281, {}),
        (2000, 2.2, 16, 20261282, {}),
        (2000, 3.0, 16, 20261283, {}),
        (2000, 4.0, 16, 20261284, {}),
        (2000, 3.0, 16, 20261285, {"dist": "gauss"}),
        (500, 1.0, 16, 20261286, {}),
        (2000, 1.0, 16, 20261287, {"aligned": True}),
        (2000, 3.0, 8, 777201, {}),  # second seed check
        (2000, 3.0, 16, 20261283, {"dt": 0.05}),  # dt robustness, paired seed
    ]
    for n, K, trials, seed, kw in specs:
        j = aggregate(n, K, trials, seed=seed, **kw)
        j["dt"] = kw.get("dt", 0.1)
        j["theory_r"] = theory_r_cauchy(j["K"]) if j["dist"] == "cauchy" else None
        print(json.dumps(j), flush=True)


if __name__ == "__main__":
    main()
