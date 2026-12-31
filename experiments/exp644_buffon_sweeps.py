#!/usr/bin/env python3
"""Follow-up to exp643: Buffon noodle length sweep.

Does mean invariance 2L/pi hold across L while variance scaling class
(straight ~0.095 L^2, circle O(1), serpentine ~0.7 L^2), straight P0 tail
~1/(pi L), and median separation (serpentine median 0 at mean 6.37)
persist as L grows?
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp643_buffon_noodle import simulate


def main():
    for L in (0.5, 1.0, 2.0, 3.0, 6.0, 10.0):
        for i, name in enumerate(("straight", "circle", "square", "serpentine")):
            r = simulate(name, L, reps=100_000, seed=6440 + i)
            print(f"L={L:<4} {name:11s} mean={r['mean']:.4f} ratio={r['mean']/r['theory_mean']:.4f} "
                  f"median={r['median']} var={r['var']:.4f} var/L2={r['var']/L**2:.4f} "
                  f"P0={r['p0']:.4f}", flush=True)


if __name__ == "__main__":
    main()
