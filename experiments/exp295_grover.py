#!/usr/bin/env python3
"""Experiment 295: Grover search -- optimal rotation, over-rotation collapse,
unknown marked count M, exponential search alternative, phase-error robustness.

Exact computation (no sampling noise): 2D rotation formula
P(k) = sin^2((2k+1) theta), theta = asin(sqrt(M/N)), cross-checked against a
full state-vector simulation at N=4096. Boyer-style exponential search
expected query count computed exactly by round-survival summation.
Phase error: oracle phase pi-eps vs diffusion phase pi, exact 2D unitary
in the (marked, uniform-unmarked) basis.
"""
import cmath
import math
import os
import statistics


def theta(N, M):
    return math.asin(math.sqrt(M / N))


def prob(N, M, k):
    return math.sin((2 * k + 1) * theta(N, M)) ** 2


def optimal_k(N, M):
    return max(0, round(math.pi / (4 * theta(N, M)) - 0.5))


def state_vector_prob(N, marked, k):
    """Full amplitude simulation; marked = set of indices."""
    amp = [1.0 / math.sqrt(N)] * N
    for _ in range(k):
        for i in marked:
            amp[i] = -amp[i]
        mean = sum(amp) / N
        amp = [2 * mean - a for a in amp]
    return sum(amp[i] ** 2 for i in marked), sum(a * a for a in amp)


def phase_error(N, M, eps, kmax=80):
    """Oracle phase pi-eps, diffusion phase pi. Returns (pmax, argmax_k)."""
    s_m = math.sqrt(M / N)
    s_u = math.sqrt(1 - M / N)
    a, b = complex(s_m), complex(s_u)  # amplitudes on marked / unmarked basis
    phase = cmath.exp(1j * (math.pi - eps))
    best, best_k = abs(a) ** 2, 0
    for k in range(1, kmax + 1):
        a *= phase
        # diffusion 2|s><s| - I
        inner = s_m * a + s_u * b
        a, b = 2 * s_m * inner - a, 2 * s_u * inner - b
        p = abs(a) ** 2
        if p > best:
            best, best_k = p, k
    return best, best_k


def exponential_search_expected(N, M, lam=6 / 5):
    """Boyer et al.: m=1, each round j ~ Uniform{0..ceil(m)-1} iterations,
    then m *= lam capped at sqrt(N). Exact expected total iterations."""
    th = theta(N, M)
    m = 1.0
    cap = math.sqrt(N)
    survival = 1.0
    expected = 0.0
    for _ in range(10000):
        jmax = max(1, math.ceil(m))
        # success prob averaged over j in 0..jmax-1, mean cost (jmax-1)/2
        psucc = sum(math.sin((2 * j + 1) * th) ** 2
                    for j in range(jmax)) / jmax
        expected += survival * (jmax - 1) / 2
        survival *= (1 - psucc)
        if survival < 1e-12:
            break
        if m >= cap:
            # geometric tail at cap
            if psucc > 0:
                expected += survival * ((jmax - 1) / 2) / psucc
            break
        m = min(cap, m * lam)
    return expected


def main():
    scale = float(os.environ.get("EXP295_SCALE", "1"))
    N = 4096
    print(f"scale={scale} N={N}")
    for n in (1024, 4096, 16384, 65536):
        k = optimal_k(n, 1)
        print(f"N={n} M=1 k*={k} P={prob(n, 1, k):.6f} "
              f"k*/(pi/4 sqrtN)={k / (math.pi / 4 * math.sqrt(n)):.4f}")
    k = optimal_k(N, 1)
    print(f"headline N={N} M=1 theta={theta(N,1):.6f} k*={k} "
          f"P(k*)={prob(N,1,k):.6f} P(2k*)={prob(N,1,2*k):.6f} "
          f"P(k*/2)={prob(N,1,k//2):.4f}")
    classical = 1 - (1 - 1 / N) ** k
    print(f"classical {k} draws with replacement P={classical:.6f} "
          f"without={k/N:.6f} ratio={prob(N,1,k)/classical:.2f}")
    print(f"k ratio 65536/4096={optimal_k(65536,1)/optimal_k(4096,1):.4f}")
    # fixed k=50, varying true M
    for M in (1, 2, 3, 4, 8, 16, 64):
        print(f"fixed k={k} true M={M} P={prob(N, M, k):.6f} "
              f"(known-M k*={optimal_k(N,M)} P={prob(N,M,optimal_k(N,M)):.6f})")
    ms = [prob(N, M, k) for M in range(1, 17)]
    print(f"M uniform 1..16 fixed k={k}: mean={statistics.fmean(ms):.4f} "
          f"median={statistics.median(ms):.4f} min={min(ms):.4f} max={max(ms):.4f}")
    # exponential search alternative
    for M in (1, 4, 16, 64):
        print(f"exponential search M={M} expected_queries="
              f"{exponential_search_expected(N, M):.2f} "
              f"known-M k*={optimal_k(N, M)} sqrt(N/M)={math.sqrt(N/M):.1f}")
    # phase-error robustness
    for eps in (0.0, 0.1, 0.2, 0.5):
        pmax, argk = phase_error(N, 1, eps)
        print(f"phase eps={eps} pmax(k<=80)={pmax:.6f} argmax_k={argk}")
    # state-vector cross-check
    p_sv, norm = state_vector_prob(N, {1234}, k)
    print(f"state_vector P(k*)={p_sv:.9f} formula={prob(N,1,k):.9f} "
          f"diff={abs(p_sv-prob(N,1,k)):.3e} norm={norm:.12f}")
    p_sv2, _ = state_vector_prob(256, {3, 100, 200}, optimal_k(256, 3))
    print(f"state_vector N=256 M=3 P={p_sv2:.9f} "
          f"formula={prob(256,3,optimal_k(256,3)):.9f}")


if __name__ == "__main__":
    main()
