#!/usr/bin/env python3
"""exp517 transfer F x C: periodic band-gap cliff vs Anderson localization.

1D tight-binding, transfer matrix per site M(eps)=[[E-eps,-1],[1,0]].
Lyapunov exponent gamma = lim (1/N) log ||prod M|| (per site).
Periodic eps=+-a alternating (a=0.5): cell trace = E^2-a^2-2, bands where
|trace|<=2 i.e. 0.5<=|E|<=sqrt(4.25)=2.062; gamma=arcosh(|trace|/2)/2 in gap.
Weak disorder: gamma = sigma^2/(8 sin^2 k), E=2cos k.
Alternative (smeared cliff): disorder only broadens the periodic gap edge,
so gamma(band interior) << gamma(gap interior). Transfer bet: ordering flips.
"""
import math
import random
import statistics


def lyapunov(E, eps_seq, n_blocks=20):
    """gamma estimate + block SE from an iterable of site energies."""
    x, y = 1.0, 0.0
    total = 0.0
    blocks = []
    block_sum = 0.0
    block_len = 0
    per_block = None
    seq = list(eps_seq)
    per_block = max(1, len(seq) // n_blocks)
    for i, eps in enumerate(seq):
        nx = (E - eps) * x - y
        ny = x
        norm = math.hypot(nx, ny)
        lg = math.log(norm)
        total += lg
        block_sum += lg
        block_len += 1
        x, y = nx / norm, ny / norm
        if block_len == per_block and len(blocks) < n_blocks - 1:
            blocks.append(block_sum / block_len)
            block_sum = 0.0
            block_len = 0
    if block_len:
        blocks.append(block_sum / block_len)
    gamma = total / len(seq)
    se = statistics.stdev(blocks) / math.sqrt(len(blocks)) if len(blocks) > 1 else 0.0
    return gamma, se


def periodic_gamma_exact(E, a=0.5):
    tr = E * E - a * a - 2.0
    if abs(tr) <= 2.0:
        return 0.0
    return math.acosh(abs(tr) / 2.0) / 2.0


def weak_disorder_gamma(E, sigma2):
    sin2 = 1.0 - E * E / 4.0
    return sigma2 / (8.0 * sin2)


def main():
    N = 400_000
    a = 0.5
    print(f"N={N} per condition, block SE (20 blocks)")
    for E in (0.0, 1.0, 1.5, 2.2):
        seq = [a if i % 2 == 0 else -a for i in range(N)]
        g, se = lyapunov(E, seq)
        print(f"periodic E={E}: gamma={g:.5f} se={se:.5f} exact={periodic_gamma_exact(E):.5f}")
    rng = random.Random(517)
    W = 1.0
    base = [rng.uniform(-W / 2, W / 2) for _ in range(N)]
    gammas = {}
    for E in (0.0, 1.0, 1.5):
        g, se = lyapunov(E, base)
        gammas[E] = g
        print(f"uniform W=1 E={E}: gamma={g:.5f} se={se:.5f} "
              f"weak-formula={weak_disorder_gamma(E, W * W / 12):.5f}")
    print(f"ratio gamma(1.5)/gamma(0)={gammas[1.5]/gammas[0.0]:.3f} "
          f"gamma(1.0)/gamma(0)={gammas[1.0]/gammas[0.0]:.3f}")
    rng = random.Random(518)
    sigma = 1.0 / math.sqrt(12)
    gseq = [rng.gauss(0.0, sigma) for _ in range(N)]
    g, se = lyapunov(0.0, gseq)
    print(f"gaussian same-var E=0: gamma={g:.5f} se={se:.5f} "
          f"ratio-to-uniform={g/gammas[0.0]:.3f}")


if __name__ == "__main__":
    main()
