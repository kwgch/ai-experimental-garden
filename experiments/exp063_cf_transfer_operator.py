#!/usr/bin/env python3
"""Exp063 (follow-up, Uncertainty67): deterministic transfer-operator
computation of d_n = P(a_n=1) - GK for continued fractions, to separate
Monte Carlo noise (exp061) from a second eigenmode.

Density of x_{m+1} = {1/x_m} evolves as
  f_next(y) = sum_{k>=1} f(1/(k+y)) / (k+y)^2.
Grid midpoints + linear interpolation + analytic tail correction."""
import math

import numpy as np

GK1 = math.log2(4 / 3)


def interp_grid(f, x):
    """Linear interpolation of grid-midpoint values f at points x in [0,1]."""
    n = len(f)
    pos = np.clip(x * n - 0.5, 0.0, n - 1.001)
    idx = np.floor(pos).astype(int)
    frac = pos - idx
    return f[idx] * (1 - frac) + f[idx + 1] * frac


def step(f, kmax=2000):
    n = len(f)
    y = (np.arange(n) + 0.5) / n
    ks = np.arange(1, kmax + 1)
    out = np.empty(n)
    f0 = f[0] + (f[0] - f[1]) * 0.5  # extrapolate density at 0
    chunk = 500
    for s in range(0, n, chunk):
        yy = y[s:s + chunk][:, None]
        denom = ks[None, :] + yy
        vals = interp_grid(f, 1.0 / denom) / denom ** 2
        tail = f0 / (kmax + y[s:s + chunk] + 0.5)
        out[s:s + chunk] = vals.sum(axis=1) + tail
    return out


def d_sequence(n_grid, steps=8, invariant=False):
    y = (np.arange(n_grid) + 0.5) / n_grid
    if invariant:
        f = 1.0 / ((1 + y) * math.log(2))
    else:
        f = np.ones(n_grid)
    ds = []
    for _ in range(steps):
        p1 = f[n_grid // 2:].mean() * 0.5  # integral over [1/2, 1]
        ds.append(p1 - GK1)
        f = step(f)
    return ds


def main():
    for n_grid in (2000, 8000):
        ds = d_sequence(n_grid)
        print("grid", n_grid, "d_n", [round(d, 6) for d in ds])
        print("grid", n_grid, "ratios",
              [round(ds[i + 1] / ds[i], 4) for i in range(len(ds) - 1)])
    inv = d_sequence(2000, invariant=True)
    print("invariant start d_n (grid2000)", [round(d, 6) for d in inv])


if __name__ == "__main__":
    main()
