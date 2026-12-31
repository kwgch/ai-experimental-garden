#!/usr/bin/env python3
"""Weak instrument: just-identified IV has no mean; median bias ~ OLS/F.

Model: z,v,e iid N(0,1); u = rho*v + sqrt(1-rho^2)*e; x = pi*z + v; y = u (beta=0).
OLS plim = rho/(1+pi^2). Concentration mu2 = n*pi^2, expected first-stage F ~ mu2+1.
IV = (z'y)/(z'x): ratio with denominator crossing zero -> tail index 1, no finite mean.
"""
import numpy as np


def iv_ols(z, x, y):
    """Single-sample OLS and IV slopes (through origin)."""
    ols = float(x @ y / (x @ x))
    iv = float(z @ y / (z @ x))
    return ols, iv


def simulate(n=200, pi=0.1414213562373095, rho=0.6, reps=60000, seed=611, chunk=2000):
    rng = np.random.default_rng(seed)
    ols = np.empty(reps)
    iv = np.empty(reps)
    done = 0
    while done < reps:
        m = min(chunk, reps - done)
        z = rng.standard_normal((m, n))
        v = rng.standard_normal((m, n))
        e = rng.standard_normal((m, n))
        u = rho * v + np.sqrt(1 - rho * rho) * e
        x = pi * z + v
        y = u
        ols[done:done + m] = np.einsum("ij,ij->i", x, y) / np.einsum("ij,ij->i", x, x)
        iv[done:done + m] = np.einsum("ij,ij->i", z, y) / np.einsum("ij,ij->i", z, x)
        done += m
    return ols, iv


def summarize(name, ols, iv):
    q = np.percentile(iv, [25, 50, 75])
    blocks = iv[:60000].reshape(30, 2000) if len(iv) >= 60000 else iv.reshape(10, -1)
    bmean_sd = float(blocks.mean(axis=1).std(ddof=1))
    bmed_sd = float(np.median(blocks, axis=1).std(ddof=1))
    print(f"{name}: OLS mean={ols.mean():.4f} med={np.median(ols):.4f} sd={ols.std():.4f} | "
          f"IV med={q[1]:.4f} q25={q[0]:.4f} q75={q[2]:.4f} IQR={q[2]-q[0]:.4f} "
          f"P(|IV|>2)={np.mean(np.abs(iv)>2):.5f} P(|IV|>5)={np.mean(np.abs(iv)>5):.5f} "
          f"max|IV|={np.abs(iv).max():.1f} IVmean={iv.mean():.4f} "
          f"blockmean_sd={bmean_sd:.4f} blockmed_sd={bmed_sd:.4f} ratio={bmean_sd/max(bmed_sd,1e-9):.2f}")
    return q[1]


def main():
    import math
    conds = [
        ("F5 n200 rho0.6", dict(n=200, pi=math.sqrt(4/200), rho=0.6, seed=611)),
        ("F100 n200 rho0.6 (strong alt)", dict(n=200, pi=math.sqrt(99/200), rho=0.6, seed=612)),
        ("F5 n1000 rho0.6 (robust)", dict(n=1000, pi=math.sqrt(4/1000), rho=0.6, seed=613)),
        ("F5 n200 rho0.3 (robust)", dict(n=200, pi=math.sqrt(4/200), rho=0.3, seed=614)),
    ]
    meds = {}
    for name, kw in conds:
        ols, iv = simulate(**kw)
        meds[name] = summarize(name, ols, iv)
    print(f"median diff n1000-n200 F5 = {meds['F5 n1000 rho0.6 (robust)']-meds['F5 n200 rho0.6']:.4f}")


if __name__ == "__main__":
    main()
