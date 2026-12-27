"""Exp236 (Uncertainty235): parking-function success vs preference bias
exponent alpha, prefs=floor(n*U^alpha). Sorted condition: sorted prefs
a_i <= i (0-based) for all i. Robustness in n (small-k Poisson floor)."""
import math
import sys

import numpy as np


def success_sorted(prefs):
    """prefs: (trials, n) int array. Returns bool array."""
    n = prefs.shape[1]
    s = np.sort(prefs, axis=1)
    return np.all(s <= np.arange(n), axis=1)


def run(n, alpha, trials, rng, label=""):
    u = rng.random((trials, n))
    prefs = np.minimum(n - 1, (n * u ** alpha).astype(int))
    ok = success_sorted(prefs)
    p = float(ok.mean())
    se = math.sqrt(p * (1 - p) / trials)
    extra = ""
    if ok.any():
        # total displacement = sum(spots) - sum(prefs) on success
        td = n * (n - 1) / 2 - prefs[ok].sum(axis=1)
        extra = (f" cond_total_disp mean={td.mean():.1f} median={np.median(td):.1f} "
                 f"sd={td.std(ddof=1):.1f} SE={td.std(ddof=1)/math.sqrt(len(td)):.1f}")
    print(f"n={n} alpha={alpha} trials={trials} success={p:.5f} SE={se:.5f}{extra}{label}")
    return p


def main():
    smoke = "--smoke" in sys.argv
    rng = np.random.default_rng(20261227)
    scale = 0.02 if smoke else 1.0

    def T(v):
        return max(200, int(v * scale))

    rates = {}
    for alpha in (0.75, 1.0, 1.1, 1.25, 1.5, 2.0):
        rates[alpha] = run(100, alpha, T(40000), rng)
    rng2 = np.random.default_rng(777)
    run(100, 1.5, T(40000), rng2, label=" seed2")
    # interpolate alpha* where success crosses 0.5 (logit-free, linear in alpha)
    items = sorted(rates.items())
    for (a1, p1), (a2, p2) in zip(items, items[1:]):
        if p1 < 0.5 <= p2:
            print(f"alpha_star_interp={a1 + (0.5 - p1) * (a2 - a1) / (p2 - p1):.4f}")
    run(400, 1.5, T(20000), rng)
    run(400, 2.0, T(20000), rng)


if __name__ == "__main__":
    main()
