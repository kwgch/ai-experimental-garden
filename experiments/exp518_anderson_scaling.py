#!/usr/bin/env python3
"""exp518 follow-up (exp517): W^2 scaling of gamma, band-edge breakdown.

Weak disorder gamma = (W^2/12)/(8 sin^2 k). Check W=0.5/1/2 ratio at E=0,
E=1.9 near band edge (formula ratio 10.3 vs gamma(0)), and W=4 strong disorder.
"""
import math
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp517_transfer_fc_anderson import lyapunov, weak_disorder_gamma


def run(W, E, N, seed):
    rng = random.Random(seed)
    seq = [rng.uniform(-W / 2, W / 2) for _ in range(N)]
    g, se = lyapunov(E, seq)
    print(f"W={W} E={E} N={N}: gamma={g:.5f} se={se:.5f} "
          f"weak-formula={weak_disorder_gamma(E, W*W/12):.5f}", flush=True)
    return g


def main():
    g05 = run(0.5, 0.0, 2_000_000, 601)
    g1 = run(1.0, 0.0, 400_000, 602)
    g2 = run(2.0, 0.0, 400_000, 603)
    g4 = run(4.0, 0.0, 400_000, 604)
    g19 = run(1.0, 1.9, 400_000, 605)
    print(f"ratio W2/W1={g2/g1:.3f} W1/W0.5={g1/g05:.3f} W4/W2={g4/g2:.3f}")
    print(f"ratio E1.9/E0 (W=1, indep seq)={g19/g1:.3f}")


if __name__ == "__main__":
    main()
