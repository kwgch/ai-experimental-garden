"""exp575: secretary problem - 1/e rule, flatness asymmetry, value information.

Rank-only threshold r (observe r, take first record after, else last):
  P(success) = (r/n) * (H_{n-1} - H_{r-1})   for r >= 1
Value-known alternative: values Uniform[0,1], optimal expected-value DP
  V_0 = 0, V_m = (1 + V_{m-1}^2)/2, stop if x > V_{remaining after}.
Robustness: observed value = true * exp(sigma Z), records judged on observed.
"""
import math
import statistics

import numpy as np


def harmonic(n):
    return sum(1.0 / k for k in range(1, n + 1))


def success_prob(n, r):
    if r <= 0:
        return 1.0 / n
    if r >= n:
        return 1.0 / n
    return (r / n) * (harmonic(n - 1) - harmonic(r - 1))


def best_r(n):
    # O(n) with running harmonic numbers
    H = [0.0]
    for i in range(1, n + 1):
        H.append(H[-1] + 1.0 / i)
    vals = [(r / n) * (H[n - 1] - H[r - 1]) if 1 <= r < n else 1.0 / n
            for r in range(n + 1)]
    r = max(range(n + 1), key=lambda i: vals[i])
    return r, vals[r]


def value_dp(n):
    """V[m] = optimal expected selected value with m candidates remaining."""
    V = [0.0] * (n + 1)
    for m in range(1, n + 1):
        V[m] = (1.0 + V[m - 1] ** 2) / 2.0
    return V


def select_indices(X, r):
    """Rank-only threshold selection, X shape (reps, n). Returns indices."""
    reps, n = X.shape
    obs_max = X[:, :r].max(axis=1, keepdims=True)
    after = X[:, r:]
    hit = after > obs_max
    has = hit.any(axis=1)
    first = hit.argmax(axis=1)
    return np.where(has, r + first, n - 1)


def main():
    n = 1000
    r_star, p_star = best_r(n)
    print(f"exact n={n} r*={r_star} r*/n={r_star/n:.6f} P*={p_star:.6f} "
          f"1/e={1/math.e:.6f} P*-1/e={p_star-1/math.e:.6f}")
    for label, r in [("half", r_star // 2), ("double", 2 * r_star)]:
        p = success_prob(n, r)
        print(f"{label} r={r} P={p:.6f} ratio_to_P*={p/p_star:.4f}")

    V = value_dp(n)
    print(f"value-known DP V[n]={V[n]:.6f} threshold_first={V[n-1]:.6f}")

    rng = np.random.default_rng(575)
    reps, chunk = 40000, 2000
    succ_rank = succ_val = succ_noise = 0
    val_sum = 0.0
    ranks = []
    sigma = 0.5
    thresholds = np.array([V[n - i - 1] for i in range(n)])
    for _ in range(reps // chunk):
        X = rng.random((chunk, n))
        argmax = X.argmax(axis=1)
        rows = np.arange(chunk)
        idx = select_indices(X, r_star)
        succ_rank += int((idx == argmax).sum())
        ranks.extend((1 + (X > X[rows, idx][:, None]).sum(axis=1)).tolist())
        # value-known
        stop = X > thresholds[None, :]
        idx_v = stop.argmax(axis=1)  # last threshold is 0, always stops
        succ_val += int((idx_v == argmax).sum())
        val_sum += float(X[rows, idx_v].sum())
        # noisy observation
        Y = X * np.exp(sigma * rng.standard_normal((chunk, n)))
        idx_n = select_indices(Y, r_star)
        succ_noise += int((idx_n == argmax).sum())
    for label, s in [("rank-only MC", succ_rank), ("value-known MC", succ_val),
                     ("noisy sigma=0.5 MC", succ_noise)]:
        p = s / reps
        print(f"{label}: P={p:.4f} SE={math.sqrt(p*(1-p)/reps):.4f} reps={reps}")
    print(f"value-known E[selected]={val_sum/reps:.6f}")
    # post-hoc diagnostic (after seeing sigma=0.5 collapse): sigma sweep,
    # fresh seed, to check it is not an endpoint artifact
    rng2 = np.random.default_rng(1575)
    for sig in [0.0, 0.01, 0.05, 0.1, 0.2]:
        s = f = 0
        reps2 = 20000
        for _ in range(reps2 // chunk):
            X = rng2.random((chunk, n))
            Y = X * np.exp(sig * rng2.standard_normal((chunk, n)))
            idx = select_indices(Y, r_star)
            s += int((idx == X.argmax(axis=1)).sum())
            f += int((idx == n - 1).sum())
        print(f"noise sweep sigma={sig}: P={s/reps2:.4f} "
              f"forced_last_frac={f/reps2:.4f}")
    print(f"selected rank: mean={statistics.mean(ranks):.2f} "
          f"median={statistics.median(ranks)} "
          f"q90={sorted(ranks)[int(0.9*reps)]} max={max(ranks)}")


if __name__ == "__main__":
    main()
