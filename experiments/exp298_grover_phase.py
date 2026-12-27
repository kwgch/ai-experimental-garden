#!/usr/bin/env python3
"""Experiment 298 (follow-up, Uncertainty297): Grover phase-error collapse
scaling pmax vs eps/theta, phase-matching recovery, diffusion-only error.

Exact 2D subspace iteration with complex amplitudes (no sampling noise).
Convention: oracle multiplies marked amplitude by exp(i*phi);
diffusion D = I - (1-exp(i*varphi)) |s><s|.
Basis: |m> marked uniform, |u> unmarked uniform. |s> = sqrt(M/N)|m> +
sqrt(1-M/N)|u>. Success prob = |amp_m|^2.
"""
import cmath
import math
import os

SMOKE = os.environ.get("SMOKE") == "1"


def pmax_kstar(N, M, phi, varphi, kmax=None):
    theta = math.asin(math.sqrt(M / N))
    if kmax is None:
        kmax = max(300, int(8 / theta))
    sm = math.sqrt(M / N)
    su = math.sqrt(1 - M / N)
    a_m, a_u = complex(sm), complex(su)  # start in |s>
    oracle = cmath.exp(1j * phi)
    coeff = 1 - cmath.exp(1j * varphi)
    best_p, best_k = abs(a_m) ** 2, 0
    first_p, first_k = None, None
    prev_p = abs(a_m) ** 2
    for k in range(1, kmax + 1):
        a_m *= oracle
        overlap = sm * a_m + su * a_u  # <s|psi>
        a_m -= coeff * sm * overlap
        a_u -= coeff * su * overlap
        p = abs(a_m) ** 2
        if first_p is None and k >= 2 and p < prev_p and prev_p > 0.01:
            first_p, first_k = prev_p, k - 1  # first local peak
        if p > best_p:
            best_p, best_k = p, k
        prev_p = p
    if first_p is None:
        first_p, first_k = best_p, best_k
    return first_p, first_k, best_p, best_k


def lorentz(eps, N, M):
    theta = math.asin(math.sqrt(M / N))
    return 1.0 / (1.0 + (eps / (4 * theta)) ** 2)


def main():
    pi = math.pi
    print("-- eps sweep N=4096 M=1 theta=%.6f oracle pi-eps diffusion pi"
          % math.asin(1 / 64))
    for eps in [0.0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.4]:
        p, k, hp, hk = pmax_kstar(4096, 1, pi - eps, pi)
        print(f"eps={eps:.2f} pmax={p:.6f} kstar={k} lorentz={lorentz(eps, 4096, 1):.6f} horizon_pmax={hp:.6f} horizon_k={hk}")
    print("-- N scaling eps=0.1")
    for N in [256, 1024, 4096, 16384, 65536]:
        p, k, hp, hk = pmax_kstar(N, 1, pi - 0.1, pi)
        print(f"N={N} theta={math.asin(math.sqrt(1/N)):.6f} pmax={p:.6f} kstar={k} "
              f"lorentz={lorentz(0.1, N, 1):.6f}")
    print("-- M scaling N=4096 eps=0.1")
    for M in [1, 4, 16, 64]:
        p, k, hp, hk = pmax_kstar(4096, M, pi - 0.1, pi)
        print(f"M={M} theta={math.asin(math.sqrt(M/4096)):.6f} pmax={p:.6f} kstar={k} "
              f"lorentz={lorentz(0.1, 4096, M):.6f}")
    print("-- phase matching phi=varphi")
    for phi in [pi, pi - 0.2, pi - 0.5, pi / 2, 1.0, 0.5, 0.25]:
        p, k, hp, hk = pmax_kstar(4096, 1, phi, phi, kmax=4000)
        print(f"phi={phi:.4f} pmax={p:.6f} kstar={k} "
              f"k_pred_50/sin(phi/2)={50 / math.sin(phi / 2):.1f}")
    print("-- diffusion-only error phi=pi varphi=pi-eps")
    for eps in [0.05, 0.1, 0.2]:
        p, k, hp, hk = pmax_kstar(4096, 1, pi, pi - eps)
        p_oracle, k_oracle, _, _ = pmax_kstar(4096, 1, pi - eps, pi)
        print(f"eps={eps:.2f} diffusion_only pmax={p:.6f} kstar={k} | "
              f"oracle_only pmax={p_oracle:.6f} kstar={k_oracle}")
    print("-- anti-matching phi=pi-eps varphi=pi+eps (difference 2eps)")
    for eps in [0.05, 0.1]:
        p, k, hp, hk = pmax_kstar(4096, 1, pi - eps, pi + eps)
        print(f"eps={eps:.2f} pmax={p:.6f} kstar={k} lorentz(2eps)={lorentz(2*eps, 4096, 1):.6f}")


if __name__ == "__main__":
    main()
