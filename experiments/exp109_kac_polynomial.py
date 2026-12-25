#!/usr/bin/env python3
"""Experiment 109: Kac random polynomial roots.

P(z) = sum_{k=0}^n a_k z^k, a_k iid. Theory: expected real roots
~ (2/pi) ln n + const; roots concentrate near unit circle; coefficient
reversal maps roots to reciprocals, so E[fraction inside unit circle]=1/2.
Alternatives: real roots a positive fraction / sqrt(n); roots spread O(1)
from circle. Robustness: uniform coefficients, same variance.
"""
import argparse, json, math
import numpy as np

def roots_of(coeffs):
    # coeffs[k] multiplies z^k; np.roots wants highest first
    return np.roots(coeffs[::-1])

def aggregate(n, trials, seed, kind="gauss"):
    rng = np.random.default_rng(seed)
    real_counts = np.empty(trials); frac_in = np.empty(trials)
    med_log = np.empty(trials); max_mod = np.empty(trials)
    for t in range(trials):
        if kind == "gauss":
            a = rng.standard_normal(n + 1)
        elif kind == "uniform":
            a = rng.uniform(-math.sqrt(3), math.sqrt(3), size=n + 1)
        else:
            raise ValueError(kind)
        r = roots_of(a)
        # real root: imag part tiny relative to scale
        real_counts[t] = int(np.sum(np.abs(r.imag) < 1e-6))
        mod = np.abs(r)
        frac_in[t] = float(np.mean(mod < 1.0))
        med_log[t] = float(np.median(np.abs(np.log(mod))))
        max_mod[t] = float(mod.max())
    return {
        "n": n, "trials": trials, "seed": seed, "kind": kind,
        "real_mean": float(real_counts.mean()),
        "real_se": float(real_counts.std(ddof=1) / math.sqrt(trials)),
        "real_sd": float(real_counts.std(ddof=1)),
        "frac_zero_real": float(np.mean(real_counts == 0)),
        "frac_in_mean": float(frac_in.mean()),
        "frac_in_sd": float(frac_in.std(ddof=1)),
        "frac_in_se": float(frac_in.std(ddof=1) / math.sqrt(trials)),
        "med_abs_log_mod_mean": float(med_log.mean()),
        "med_scaled": float(med_log.mean() * n / math.log(n)),
        "max_mod_mean": float(max_mod.mean()),
        "max_mod_se": float(max_mod.std(ddof=1) / math.sqrt(trials)),
        "kac_center": 2 / math.pi * math.log(n) + 0.625,
    }

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(aggregate(32, 5, seed=1))); return
    for spec in [(64, 600, 20261226, "gauss"),
                 (256, 400, 20261227, "gauss"),
                 (256, 200, 777109, "gauss"),
                 (256, 400, 20261228, "uniform")]:
        print(json.dumps(aggregate(*spec)), flush=True)

if __name__ == "__main__":
    main()
