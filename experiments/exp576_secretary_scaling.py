"""exp576 (follow-up of 575): finite-n correction, unknown horizon, relaxed goal.

- P*(n) - 1/e scaling, exact.
- n ~ Uniform{1..2000} unknown, fixed observation count r:
    n <= r: forced last pick, P = 1/n
    n >  r: P = (r/n)(H_{n-1} - H_{r-1})
  optimize r exactly over the mixture.
- Goal relaxed to overall rank <= 3 at n=1000: MC sweep of r.
"""
import math

import numpy as np

from exp575_secretary import best_r, select_indices


def scaling():
    for n in [10, 30, 100, 300, 1000, 3000, 10000]:
        r, p = best_r(n)
        print(f"n={n} r*={r} r*/n={r/n:.6f} P*={p:.6f} "
              f"P*-1/e={p-1/math.e:.3e} n*(P*-1/e)={n*(p-1/math.e):.4f}")


def unknown_horizon(nmax=2000):
    H = [0.0]
    for i in range(1, nmax + 1):
        H.append(H[-1] + 1.0 / i)

    def mean_p(r):
        tot = 0.0
        for n in range(1, nmax + 1):
            if n <= r:
                tot += 1.0 / n
            else:
                tot += (r / n) * (H[n - 1] - H[r - 1])
        return tot / nmax

    grid = [(r, mean_p(r)) for r in range(10, 901, 10)]
    r_best, p_best = max(grid, key=lambda t: t[1])
    # refine around the grid optimum
    fine = [(r, mean_p(r)) for r in range(max(1, r_best - 9), r_best + 10)]
    r_best, p_best = max(fine, key=lambda t: t[1])
    print(f"unknown n~U{{1..{nmax}}}: best fixed r={r_best} "
          f"E[P]={p_best:.4f} E[P|r=368]={mean_p(368):.4f} "
          f"gain={p_best-mean_p(368):.4f} E[P|r=200]={mean_p(200):.4f}")


def top3_goal(n=1000, reps=40000, chunk=2000):
    rng = np.random.default_rng(576)
    rs = [100, 150, 200, 250, 300, 368, 450]
    counts = {r: 0 for r in rs}
    for _ in range(reps // chunk):
        X = rng.random((chunk, n))
        rows = np.arange(chunk)
        for r in rs:
            idx = select_indices(X, r)
            rank = 1 + (X > X[rows, idx][:, None]).sum(axis=1)
            counts[r] += int((rank <= 3).sum())
    for r in rs:
        p = counts[r] / reps
        print(f"top3 r={r} P(rank<=3)={p:.4f} "
              f"SE={math.sqrt(p*(1-p)/reps):.4f}")


if __name__ == "__main__":
    scaling()
    unknown_horizon()
    top3_goal()
