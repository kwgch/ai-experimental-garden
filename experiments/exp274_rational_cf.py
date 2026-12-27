"""exp274 (follow-up of exp271 / Uncertainty273): partial quotients of
rationals with denominator <= Q, and float Gauss-map tail / divergence.

Rationals: p/q uniform over 1<=p<q<=Q, gcd(p,q)=1; digits are the
continued-fraction partial quotients of p/q (Euclid algorithm).
Float orbit tail vs Gauss-Kuzmin P(a>k)=log2((k+2)/(k+1)).
Pathwise divergence: float orbit vs 50-digit Decimal orbit, same start.
"""
import math
import sys
from decimal import Decimal, getcontext

import numpy as np


def partial_quotients(p, q):
    """Digits of p/q in (0,1): a1, a2, ... via Euclid on (q, p)."""
    digits = []
    a, b = q, p
    while b:
        digits.append(a // b)
        a, b = b, a % b
    return digits


def sample_rationals(rng, Q, trials):
    terms, maxima, sums, all_digits = [], [], [], []
    got = 0
    while got < trials:
        q = int(rng.integers(2, Q + 1))
        p = int(rng.integers(1, q))
        if math.gcd(p, q) != 1:
            continue
        d = partial_quotients(p, q)
        terms.append(len(d))
        maxima.append(max(d))
        sums.append(sum(d))
        all_digits.extend(d)
        got += 1
    terms = np.array(terms, dtype=np.float64)
    maxima = np.array(maxima, dtype=np.float64)
    sums = np.array(sums, dtype=np.float64)
    all_digits = np.array(all_digits, dtype=np.float64)
    return {
        "Q": Q,
        "trials": trials,
        "terms_mean": float(terms.mean()),
        "terms_se": float(terms.std() / np.sqrt(trials)),
        "terms_median": float(np.median(terms)),
        "max_median": float(np.median(maxima)),
        "max_mean": float(maxima.mean()),
        "max_se": float(maxima.std() / np.sqrt(trials)),
        "max_q90": float(np.quantile(maxima, 0.90)),
        "max_mean_over_median": float(maxima.mean() / np.median(maxima)),
        "p_max_gt_001Q": float(np.mean(maxima > 0.01 * Q)),
        "sum_mean": float(sums.mean()),
        "sum_se": float(sums.std() / np.sqrt(trials)),
        "sum_median": float(np.median(sums)),
        "pooled_p1": float(np.mean(all_digits == 1)),
        "pooled_p_gt_1000": float(np.mean(all_digits > 1000)),
        "pooled_digits": int(len(all_digits)),
    }


def float_tail(rng, orbits, steps, burn=50):
    x = np.clip(rng.random(orbits), 1e-300, 1 - 1e-16)
    for _ in range(burn):
        x = np.clip(np.mod(1.0 / x, 1.0), 1e-300, 1 - 1e-16)
    cnt_gt = {1000: 0, 100000: 0, 10000000: 0}
    total = 0
    mx = 0.0
    for _ in range(steps):
        inv = 1.0 / x
        a = np.floor(inv)
        for k in cnt_gt:
            cnt_gt[k] += int(np.sum(a > k))
        mx = max(mx, float(a.max()))
        total += orbits
        x = np.clip(inv - a, 1e-300, 1 - 1e-16)
    out = {"digits": total, "max": mx}
    for k, c in cnt_gt.items():
        theory = math.log2((k + 2) / (k + 1))
        out[f"p_gt_{k}"] = c / total
        out[f"p_gt_{k}_theory"] = theory
        out[f"p_gt_{k}_ratio"] = (c / total) / theory
        out[f"count_gt_{k}"] = c
    return out


def divergence_steps(rng, trials, max_steps=500):
    """First index where float and Decimal(50-digit) digits differ."""
    getcontext().prec = 50
    steps = []
    for _ in range(trials):
        x0 = float(rng.random())
        if x0 == 0.0:
            x0 = 0.5
        xf = x0
        xd = Decimal(x0)  # exact binary value, same start
        diff = max_steps
        for t in range(max_steps):
            inv_f = 1.0 / xf
            af = int(inv_f)
            inv_d = Decimal(1) / xd
            ad = int(inv_d)
            if af != ad:
                diff = t
                break
            xf = inv_f - af
            xd = inv_d - ad
            if xf == 0.0 or xd == 0:
                diff = t
                break
        steps.append(diff)
    steps = np.array(steps, dtype=np.float64)
    return {
        "trials": trials,
        "median": float(np.median(steps)),
        "mean": float(steps.mean()),
        "q10": float(np.quantile(steps, 0.10)),
        "q90": float(np.quantile(steps, 0.90)),
        "min": float(steps.min()),
        "max": float(steps.max()),
    }


def main():
    smoke = "--smoke" in sys.argv
    if smoke:
        rng = np.random.default_rng(1)
        print("smoke rational", sample_rationals(rng, 1000, 500))
        print("smoke float tail", float_tail(np.random.default_rng(2), 200, 1000))
        print("smoke divergence", divergence_steps(np.random.default_rng(3), 20))
        print("smoke pq 3/5", partial_quotients(3, 5), "2/5", partial_quotients(2, 5))
        return
    for seed in (274, 1274):
        rng = np.random.default_rng(seed)
        for Q in (1000, 10000, 100000, 1000000):
            print(f"seed={seed} rational", sample_rationals(rng, Q, 20000), flush=True)
    print("float tail", float_tail(np.random.default_rng(2274), 2000, 10000), flush=True)
    print("float tail alt-seed", float_tail(np.random.default_rng(3274), 2000, 10000), flush=True)
    print("divergence", divergence_steps(np.random.default_rng(4274), 200), flush=True)


if __name__ == "__main__":
    main()
