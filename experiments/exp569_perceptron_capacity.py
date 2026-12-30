#!/usr/bin/env python3
"""exp569: perceptron storage capacity (Cover), alpha_c = 2.

Random Gaussian patterns x in R^N, random labels: fraction of labelings
realizable by a homogeneous hyperplane is Cover's exact formula
    f(P,N) = 2^{1-P} sum_{k=0}^{N-1} C(P-1,k),  P = alpha*N,
crossing 0.5 at alpha=2 with binomial width ~ sqrt(2/N) in alpha.
Separability of each instance is decided exactly by LP: maximize t
s.t. y_i (w.x_i) >= t, w in [-1,1]^N (box only fixes scale; sign of
optimal t decides separability). Alternative mechanism: teacher labels
(realizable by construction) at alpha=2.4. Robustness: affine bias
(extra dimension, Cover with N+1). Margin t mean vs median reported.
"""
import math
import statistics

import numpy as np
from scipy.optimize import linprog


def cover_fraction(p, n):
    """Exact separable fraction via log-pmf sum (stable for large p)."""
    total = 0.0
    for k in range(n):
        logpmf = (math.lgamma(p) - math.lgamma(k + 1) - math.lgamma(p - k)
                   - (p - 1) * math.log(2.0))
        total += math.exp(logpmf)
    return total


def max_margin_t(x, y):
    """LP: max t s.t. y_i(w.x_i) >= t, w in [-1,1]^N. Returns optimal t."""
    p, n = x.shape
    c = np.zeros(n + 1)
    c[-1] = -1.0
    a_ub = np.hstack([-(y[:, None] * x), np.ones((p, 1))])
    bounds = [(-1.0, 1.0)] * n + [(None, None)]
    r = linprog(c, A_ub=a_ub, b_ub=np.zeros(p), bounds=bounds,
                method="highs")
    assert r.success, r.message
    return float(r.x[-1])


def run_condition(n, alpha, instances, seed, mode="random"):
    rng = np.random.default_rng(seed)
    p = int(round(alpha * n))
    ts = []
    for _ in range(instances):
        if mode == "binary":
            x = rng.choice([-1.0, 1.0], size=(p, n))
        else:
            x = rng.standard_normal((p, n))
        if mode == "teacher":
            w_true = rng.standard_normal(n)
            y = np.sign(x @ w_true)
            y[y == 0] = 1.0
        else:
            y = rng.choice([-1.0, 1.0], size=p)
        if mode == "bias":
            x = np.hstack([x, np.ones((p, 1))])
        ts.append(max_margin_t(x, y))
    frac = sum(1 for t in ts if t > 1e-7) / instances
    return frac, ts


def main():
    n, instances = 60, 120
    for i, alpha in enumerate([1.6, 1.8, 1.9, 2.0, 2.1, 2.2, 2.4]):
        frac, ts = run_condition(n, alpha, instances, seed=1000 + i)
        p = int(round(alpha * n))
        print(f"random alpha={alpha} frac={frac:.4f} "
              f"cover={cover_fraction(p, n):.4f} "
              f"t_mean={statistics.mean(ts):.4f} "
              f"t_median={statistics.median(ts):.4f} "
              f"min_abs_t={min(abs(t) for t in ts):.2e}", flush=True)
    frac, ts = run_condition(n, 2.4, instances, seed=2000, mode="teacher")
    print(f"teacher alpha=2.4 frac={frac:.4f} "
          f"t_mean={statistics.mean(ts):.4f} "
          f"t_median={statistics.median(ts):.4f}", flush=True)
    frac, ts = run_condition(n, 2.0, instances, seed=3000, mode="bias")
    print(f"bias alpha=2.0 frac={frac:.4f} "
          f"cover_N+1={cover_fraction(120, n + 1):.4f}", flush=True)


if __name__ == "__main__":
    main()
