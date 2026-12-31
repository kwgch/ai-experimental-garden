#!/usr/bin/env python3
"""exp632: follow-up sweeps for exp631 bus bunching (transfer H x B).

- delta sweep: bunching time ~ log(H/delta) if amplification is exponential.
- headway holding alpha: linearised effective feedback beta-alpha, so the
  rescue threshold should sit near alpha = beta = 0.03.
- beta=0 + travel noise only: diffusion without positive feedback.
- N sweep: relative amplification needed is H/delta.
"""
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp631_bus_bunching import simulate, fmt


def main():
    for delta in (0.1, 1.0, 3.0):
        fmt(f"delta={delta}", simulate(delta=delta))
    for alpha in (0.0, 0.01, 0.03, 0.1, 0.2):  # 0.2 exploratory, beyond recorded predictions
        fmt(f"holding alpha={alpha}", simulate(alpha=alpha))
    cvs, waits = [], []
    for seed in range(10):
        r = simulate(beta=0.0, noise_sigma_v=0.02, seed=seed)
        cvs.append(r["cv"]); waits.append(r["wait_ratio"])
        fmt(f"beta0+noise seed{seed}", r)
    print(f"beta0+noise: median CV={statistics.median(cvs):.3f} "
          f"median wait_ratio={statistics.median(waits):.3f}")
    for n in (5, 20):
        fmt(f"N={n}", simulate(n=n))


if __name__ == "__main__":
    main()
