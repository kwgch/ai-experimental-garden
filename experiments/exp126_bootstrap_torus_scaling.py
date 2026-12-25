#!/usr/bin/env python3
"""Exp126 (Uncertainty129): does the bootstrap-percolation torus
reversal weaken with L?  Exp123 found torus/square p50 ratio 0.925 at
L=64 (torus easier, against the boundary-helps intuition).  Measure
torus p50 at L=128/256 and square L=128 with a fresh seed, reusing
exp123's closure/grid code by import.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp123_bootstrap_percolation import run_grid, summarise


def main():
    # square L=128 fresh seed (replication)
    ps128 = [0.035, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07]
    rows = run_grid(128, ps128, 400, seed=126128)
    p50_sq128, w_sq = summarise(128, rows, label=" square freshseed")
    # torus L=128, grid shifted down (expect ~5% easier)
    ps128t = [0.03, 0.04, 0.045, 0.05, 0.055, 0.06, 0.065]
    rows = run_grid(128, ps128t, 400, seed=126129, torus=True)
    p50_t128, w_t = summarise(128, rows, label=" torus")
    for r in rows:
        print(f"  torus128 p={r['p']:.3f} mid(0.2,0.9)={r['frac_mid']:.3f}")
    # torus L=256 (square p50 was 0.0431 in exp123)
    ps256t = [0.03, 0.035, 0.04, 0.045, 0.05, 0.055]
    rows = run_grid(256, ps256t, 250, seed=126256, torus=True)
    p50_t256, w_t256 = summarise(256, rows, label=" torus")
    print(f"torus/square p50 ratio L128 = {p50_t128 / p50_sq128:.4f}")
    print(f"torus/square p50 ratio L256 (vs exp123 square 0.0431) = "
          f"{p50_t256 / 0.0431:.4f}")
    print(f"p50*logL: square128={p50_sq128 * math.log(128):.4f} "
          f"torus128={p50_t128 * math.log(128):.4f} "
          f"torus256={p50_t256 * math.log(256):.4f} "
          f"(lambda/2={math.pi**2 / 36:.4f})")
    print(f"widths: square128={w_sq:.4f} torus128={w_t:.4f} "
          f"torus256={w_t256:.4f}")


if __name__ == "__main__":
    main()
