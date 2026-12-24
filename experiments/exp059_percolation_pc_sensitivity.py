"""Exp059 (follow-up, Uncertainty64): pc sensitivity of site percolation.

If the pc=0.592746 approximation error explained the fast decay of the
critical largest-cluster fraction (ratio L256/L128=0.892 vs theory 0.930),
then shifting p by +-0.002 at L=128 must move the largest fraction by a
comparable amount. Finite-size scaling predicts d(maxfrac) ~ 0.01 and
d(span) ~ 0.05 over dp=0.004.
"""
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp054_percolation_scaling import site_trial

PC = 0.592746


def run(trials=600, seed0=59000):
    results = {}
    for i, dp in enumerate([-0.002, -0.001, 0.0, 0.001, 0.002]):
        rng = random.Random(seed0 + i)
        fracs, spans = [], 0
        for _ in range(trials):
            f, s = site_trial(128, PC + dp, rng)
            fracs.append(f)
            spans += s
        sd = statistics.pstdev(fracs)
        results[dp] = (statistics.mean(fracs), spans / trials)
        print(f"dp={dp:+.3f} maxfrac mean={statistics.mean(fracs):.4f} "
              f"sd={sd:.4f} se={sd/trials**0.5:.4f} "
              f"span_rate={spans/trials:.4f} trials={trials}")
    print(f"diff maxfrac (+0.002 - -0.002)="
          f"{results[0.002][0]-results[-0.002][0]:.4f}")
    print(f"diff span (+0.002 - -0.002)="
          f"{results[0.002][1]-results[-0.002][1]:.4f}")


if __name__ == "__main__":
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    run(trials=max(20, int(600 * scale)))
