"""exp162 (follow-up, Uncertainty163): position measurement + coin reset.

exp160: position-measurement decoherence (collapse to a site, keep the
normalized coin state there) gave D=23.95 at p=0.05, t=300, larger than
coin dephasing (19.01 at t=800). Mechanism candidate: the kept coin
retains velocity memory across collapses. Test: on collapse, reset the
coin to the initial symmetric state (1,i)/sqrt(2). Then segments of
geometric length L restart ballistically; Var per segment ~0.293 L^2,
E[L^2]=(2-p)/p^2, so D ~ p*0.293*E[L^2] = 0.293(2-p)/p = 11.4 at
p=0.05 -- about half the keep-coin value. Third variant: measure the
coin in the L/R basis on collapse (direction memory kept, phase lost).
Alternative: reset changes nothing (memory story wrong).
Position count: 2t+1 sites. D=Var/t, ensemble Var = mean E[x^2] - (mean E[x])^2.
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


def position_D(t, p, n_traj, seed, mode):
    """mode: 'keep' | 'reset' | 'basis' coin handling on collapse."""
    rng = np.random.default_rng(seed)
    L, R = _init(t, n_traj)
    xs = np.arange(-t, t + 1, dtype=float)
    rows = np.arange(n_traj)
    s = 1.0 / math.sqrt(2.0)
    for _ in range(t):
        L, R = _step(L, R)
        meas = rng.random(n_traj) < p
        if meas.any():
            idx = rows[meas]
            probs = np.abs(L[idx]) ** 2 + np.abs(R[idx]) ** 2
            cdf = np.cumsum(probs, axis=1)
            u = rng.random(len(idx)) * cdf[:, -1]
            site = (cdf < u[:, None]).sum(axis=1)
            ampL = L[idx, site]
            ampR = R[idx, site]
            newL = np.zeros_like(L[idx])
            newR = np.zeros_like(R[idx])
            ar = np.arange(len(idx))
            if mode == "keep":
                norm = np.sqrt(np.abs(ampL) ** 2 + np.abs(ampR) ** 2)
                newL[ar, site] = ampL / norm
                newR[ar, site] = ampR / norm
            elif mode == "reset":
                newL[ar, site] = s
                newR[ar, site] = 1j * s
            elif mode == "basis":
                pL = np.abs(ampL) ** 2 / (np.abs(ampL) ** 2 + np.abs(ampR) ** 2)
                chooseL = rng.random(len(idx)) < pL
                newL[ar[chooseL], site[chooseL]] = 1.0
                newR[ar[~chooseL], site[~chooseL]] = 1.0
            else:
                raise ValueError(mode)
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
        for mode in ("keep", "reset", "basis"):
            D, se, std = position_D(100, 0.05, 200, 162001, mode)
            print(f"smoke {mode} p=0.05 t=100 D={D:.3f} (SE {se:.3f})",
                  flush=True)
        return
    results = {}
    for mode, p, seed in (("reset", 0.05, 162100), ("keep", 0.05, 162100),
                          ("basis", 0.05, 162100), ("reset", 0.2, 162200),
                          ("keep", 0.2, 162200)):
        D, se, std = position_D(300, p, 600, seed, mode)
        results[(mode, p)] = D
        print(f"{mode} p={p}: t=300 traj=600 D={D:.3f} (SE {se:.3f}) "
              f"D*p={D * p:.3f} std={std:.2f}", flush=True)
    D, se, std = position_D(300, 0.05, 600, 888162, "reset")
    print(f"reset p=0.05 altseed: D={D:.3f} (SE {se:.3f})", flush=True)
    print(f"ratio reset/keep p=0.05 = "
          f"{results[('reset', 0.05)] / results[('keep', 0.05)]:.3f}",
          flush=True)
    for mode in ("reset", "keep"):
        D, se, std = position_D(300, 1.0, 600, 162300, mode)
        print(f"{mode} p=1.0: t=300 traj=600 D={D:.3f} (SE {se:.3f})",
              flush=True)


if __name__ == "__main__":
    main()
