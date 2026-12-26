#!/usr/bin/env python3
"""exp189: Lyapunov exponents of a product of random matrices.

For iid Ginibre (standard normal entries) d x d matrices, QR iteration
gives R_ii^2 ~ chi2_{d-i+1} in distribution, so
  lambda_i = 0.5 * (psi((d-i+1)/2) + ln 2).
d=2: lambda1 = 0.5*(psi(1)+ln2) = 0.0580,
     lambda2 = 0.5*(psi(1/2)+ln2) = -0.6352,
     gap = ln 2, sum = E log|det| = -0.5772.
So area shrinks on log scale while the top direction grows.
Alternative mechanisms: (a) determinant-only isotropic growth would give
lambda1 = lambda2 = sum/2 = -0.289 (gap 0); (b) eigenvalue growth would
give lambda1 = E log rho(A) for a single matrix.
Robustness: d=3 (lambda1 = 0.365, lambda3 = -0.635) and Rademacher
entries (singular with prob 1/2 in d=2; the image direction becomes
diagonal-type and a later matrix can annihilate it exactly, so the
product is absorbed at the zero matrix -- lambda1 is then -inf and
only the pre-absorption growth rate is meaningful).
Centre check: dimension d is the position count; we report mean log
growth (Lyapunov), its chain-to-chain sd, and median separately.
"""
import math
import statistics as st

import numpy as np

EULER_GAMMA = 0.5772156649015329


def digamma_half(k):
    """psi(k/2) for integer k>=1 via recurrence from psi(1), psi(1/2)."""
    if k % 2 == 0:
        # psi(m) = -gamma + H_{m-1}, m = k/2
        m = k // 2
        return -EULER_GAMMA + sum(1.0 / j for j in range(1, m))
    # psi(1/2) = -gamma - 2 ln 2; psi(x+1) = psi(x) + 1/x
    val = -EULER_GAMMA - 2.0 * math.log(2.0)
    x = 0.5
    while x < k / 2:
        val += 1.0 / x
        x += 1.0
    return val


def theory_lambdas(d):
    return [0.5 * (digamma_half(d - i) + math.log(2.0)) for i in range(d)]


def qr_step(Z):
    """Gram-Schmidt on batched columns Z (chains, d, d) -> Q, log|diag R|.

    Zero residual (singular step) gets an arbitrary orthogonal completion
    and log r = -inf for that direction.
    """
    chains, d, _ = Z.shape
    Q = np.zeros_like(Z)
    logr = np.full((chains, d), -np.inf)
    for i in range(d):
        w = Z[:, :, i].copy()
        for j in range(i):
            w -= (np.sum(Q[:, :, j] * w, axis=1, keepdims=True)
                  * Q[:, :, j])
        norm = np.linalg.norm(w, axis=1)
        ok = norm > 1e-12
        logr[ok, i] = np.log(norm[ok])
        Q[ok, :, i] = w[ok] / norm[ok, None]
        if not ok.all():
            # arbitrary unit vector orthogonal to previous columns
            for c in np.where(~ok)[0]:
                for basis in range(d):
                    v = np.zeros(d); v[basis] = 1.0
                    for j in range(i):
                        v -= np.dot(Q[c, :, j], v) * Q[c, :, j]
                    nv = np.linalg.norm(v)
                    if nv > 1e-9:
                        Q[c, :, i] = v / nv
                        break
    return Q, logr


def lyapunov(d, steps, chains, rng, kind="gauss"):
    """Mean log R_ii per step, per chain; returns (chains, d) estimates."""
    Q = np.tile(np.eye(d), (chains, 1, 1))
    acc = np.zeros((chains, d))
    singular_steps = 0
    for _ in range(steps):
        if kind == "gauss":
            A = rng.standard_normal((chains, d, d))
        elif kind == "rademacher":
            A = rng.choice(np.array([-1.0, 1.0]), size=(chains, d, d))
        else:
            raise ValueError(kind)
        Z = A @ Q
        Q, logr = qr_step(Z)
        singular_steps += int(np.sum(~np.isfinite(logr[:, -1])))
        acc += np.where(np.isfinite(logr), logr, 0.0)
    return acc / steps, singular_steps / (steps * chains)


def rademacher_absorption(steps, chains, rng):
    """Direction iteration v -> A v/|A v| for Rademacher A (d=2).

    Returns (pre-absorption log-growth rate per step averaged over
    chains up to absorption, absorbed fraction, median absorption
    time among absorbed, singular-step fraction).
    """
    v = np.tile(np.array([1.0, 0.0]), (chains, 1))
    acc = np.zeros(chains)
    alive = np.ones(chains, dtype=bool)
    absorb_t = np.full(chains, -1)
    singular = 0
    total_steps = 0
    for t in range(1, steps + 1):
        if not alive.any():
            break
        idx = np.where(alive)[0]
        A = rng.choice(np.array([-1.0, 1.0]), size=(len(idx), 2, 2))
        det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
        singular += int(np.sum(det == 0))
        total_steps += len(idx)
        w = np.einsum("cij,cj->ci", A, v[idx])
        norm = np.linalg.norm(w, axis=1)
        dead = norm < 1e-12
        acc[idx[~dead]] += np.log(norm[~dead])
        v[idx[~dead]] = w[~dead] / norm[~dead, None]
        absorb_t[idx[dead]] = t
        alive[idx[dead]] = False
    absorbed = absorb_t > 0
    rate = float(np.mean(acc / np.where(absorbed, absorb_t, steps)))
    med_t = float(np.median(absorb_t[absorbed])) if absorbed.any() else float("nan")
    return rate, float(np.mean(absorbed)), med_t, singular / total_steps


def spectral_radius_log(samples, rng):
    """E log rho(A) for single 2x2 Ginibre matrices (eigenvalue alt)."""
    A = rng.standard_normal((samples, 2, 2))
    tr = A[:, 0, 0] + A[:, 1, 1]
    det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
    disc = tr * tr / 4.0 - det
    rho = np.empty(samples)
    real = disc >= 0
    rho[real] = np.abs(tr[real] / 2.0) + np.sqrt(disc[real])
    rho[~real] = np.sqrt(det[~real])  # complex pair: |eig|^2 = det
    return np.log(rho)


def summ(name, est):
    """est: (chains, d) per-chain Lyapunov estimates."""
    d = est.shape[1]
    for i in range(d):
        col = est[:, i]
        mean = float(np.mean(col))
        se = float(np.std(col, ddof=1) / math.sqrt(len(col)))
        print(f"{name} lambda{i+1}: chains={len(col)} mean={mean:.4f} "
              f"se={se:.4f} median={float(np.median(col)):.4f} "
              f"sd={float(np.std(col, ddof=1)):.4f}")
    gap = est[:, 0] - est[:, -1]
    print(f"{name} gap(top-bottom): mean={float(np.mean(gap)):.4f} "
          f"se={float(np.std(gap, ddof=1)/math.sqrt(len(gap))):.4f}")
    print(f"{name} sum: mean={float(np.mean(np.sum(est, axis=1))):.4f}")


def main():
    for d in (2, 3):
        print(f"theory d={d}: "
              + " ".join(f"{v:.4f}" for v in theory_lambdas(d)))
    rng = np.random.default_rng(189)
    est, sing = lyapunov(2, 50000, 40, rng)
    summ("gauss_d2_T50000", est)
    print(f"gauss_d2 singular_step_frac={sing:.6f}")
    est_alt, _ = lyapunov(2, 50000, 20, np.random.default_rng(1189))
    summ("gauss_d2_altseed", est_alt)
    lr = spectral_radius_log(400000, rng)
    print(f"single_matrix E log rho: mean={float(np.mean(lr)):.4f} "
          f"se={float(np.std(lr, ddof=1)/math.sqrt(len(lr))):.4f} "
          f"median={float(np.median(lr)):.4f} sd={float(np.std(lr, ddof=1)):.4f}")
    est3, _ = lyapunov(3, 50000, 40, rng)
    summ("gauss_d3_T50000", est3)
    est_short, _ = lyapunov(2, 2000, 400, rng)
    summ("gauss_d2_T2000", est_short)
    rate, abs_frac, med_t, sing_rad = rademacher_absorption(20000, 2000, rng)
    print(f"rademacher_d2 pre-absorption growth rate={rate:.4f} "
          f"absorbed_frac={abs_frac:.4f} median_absorb_t={med_t:.1f} "
          f"singular_step_frac={sing_rad:.4f}")


if __name__ == "__main__":
    main()
