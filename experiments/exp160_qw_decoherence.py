"""exp160 (follow-up, Uncertainty160): quantum-walk decoherence coefficient.

exp157 found effective diffusion D=Var/t with D*p ~ 0.61-0.90 at t=400
for coin dephasing (random phase flips, prob p/2 per step). Here:
(a) extend t to 800 for p=0.01/0.05/0.2 -- does D settle to a constant
    with D*p ~ 0.9, or drift?
(b) position-measurement decoherence: with prob p per step collapse to
    a position eigenstate (sample site from |psi|^2, keep normalized
    coin state at that site). Alternative mechanism: ballistic segments
    of length 1/p restart, D ~ (0.541/p)^2/(1/p) = 0.293/p, several
    times smaller than coin dephasing.
Position count: 2t+1 sites. Summaries: D=Var/t and std separated,
mean 0 by symmetry. Ensemble variance = mean of per-trajectory E[x^2].
"""
import math
import sys

import numpy as np


def _step(L, R):
    s = 1.0 / math.sqrt(2.0)
    a = (L + R) * s
    b = (L - R) * s
    nL = np.zeros_like(L)
    nR = np.zeros_like(R)
    nL[:, :-1] = a[:, 1:]
    nR[:, 1:] = b[:, :-1]
    return nL, nR


def _init(t, n_traj):
    size = 2 * t + 1
    L = np.zeros((n_traj, size), dtype=complex)
    R = np.zeros((n_traj, size), dtype=complex)
    s = 1.0 / math.sqrt(2.0)
    L[:, t] = s
    R[:, t] = 1j * s
    return L, R


def coin_dephasing_D(t, p, n_traj, seed):
    rng = np.random.default_rng(seed)
    L, R = _init(t, n_traj)
    xs = np.arange(-t, t + 1, dtype=float)
    for _ in range(t):
        flip = rng.random(n_traj) < (p / 2.0)
        R[flip] *= -1.0
        L, R = _step(L, R)
    probs = np.abs(L) ** 2 + np.abs(R) ** 2
    ex2 = probs @ (xs ** 2)
    var = ex2.mean()
    se_var = ex2.std(ddof=1) / math.sqrt(n_traj)
    return var / t, se_var / t, math.sqrt(var)


def position_measurement_D(t, p, n_traj, seed):
    rng = np.random.default_rng(seed)
    L, R = _init(t, n_traj)
    xs = np.arange(-t, t + 1, dtype=float)
    rows = np.arange(n_traj)
    for _ in range(t):
        L, R = _step(L, R)
        meas = rng.random(n_traj) < p
        if meas.any():
            idx = rows[meas]
            probs = np.abs(L[idx]) ** 2 + np.abs(R[idx]) ** 2
            cdf = np.cumsum(probs, axis=1)
            u = rng.random(len(idx)) * cdf[:, -1]
            site = (cdf < u[:, None]).sum(axis=1)
            newL = np.zeros_like(L[idx])
            newR = np.zeros_like(R[idx])
            ampL = L[idx, site]
            ampR = R[idx, site]
            norm = np.sqrt(np.abs(ampL) ** 2 + np.abs(ampR) ** 2)
            newL[np.arange(len(idx)), site] = ampL / norm
            newR[np.arange(len(idx)), site] = ampR / norm
            L[idx] = newL
            R[idx] = newR
    probs = np.abs(L) ** 2 + np.abs(R) ** 2
    ex2 = probs @ (xs ** 2)
    ex = probs @ xs
    var = ex2.mean() - ex.mean() ** 2
    se_var = ex2.std(ddof=1) / math.sqrt(n_traj)
    return var / t, se_var / t, math.sqrt(var)


def main():
    if "--smoke" in sys.argv:
        D, se, std = coin_dephasing_D(100, 0.05, 400, 160001)
        print(f"smoke coin p=0.05 t=100 D={D:.3f} (SE {se:.3f}) std={std:.3f}", flush=True)
        D, se, std = position_measurement_D(100, 0.05, 200, 160002)
        print(f"smoke posmeas p=0.05 t=100 D={D:.3f} (SE {se:.3f}) std={std:.3f}", flush=True)
        return
    Ds = {}
    for p in (0.01, 0.05, 0.2):
        D, se, std = coin_dephasing_D(800, p, 1500, 160100 + int(p * 1000))
        Ds[p] = D
        print(f"coin p={p}: t=800 traj=1500 D={D:.3f} (SE {se:.3f}) "
              f"D*p={D*p:.3f} std={std:.2f}", flush=True)
    D, se, std = coin_dephasing_D(800, 0.05, 1500, 777160)
    print(f"coin p=0.05 altseed: D={D:.3f} (SE {se:.3f}) D*p={D*0.05:.3f} std={std:.2f}", flush=True)
    dps = [Ds[p] * p for p in Ds]
    print(f"D*p max/min ratio={max(dps)/min(dps):.3f}", flush=True)
    Dp, se, std = position_measurement_D(300, 0.05, 600, 160200)
    print(f"posmeas p=0.05: t=300 traj=600 D={Dp:.3f} (SE {se:.3f}) "
          f"D*p={Dp*0.05:.3f} std={std:.2f} ratio_vs_coin={Dp/Ds[0.05]:.3f}", flush=True)
    Dp2, se, std = position_measurement_D(300, 0.05, 600, 888160)
    print(f"posmeas p=0.05 altseed: D={Dp2:.3f} (SE {se:.3f}) std={std:.2f}", flush=True)


if __name__ == "__main__":
    main()
