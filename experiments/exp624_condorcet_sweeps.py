"""exp624 (follow-up to exp623): stretch sweep vs orthant formula,
finite-n approach of IC cycle rate from below, candidate-asymmetry drift,
and disc-vs-Gaussian robustness."""
import itertools
import math

import numpy as np

from exp623_condorcet_spatial import (CANDS, ORDER_SIGNS, cycle_rate,
                                      ic_margins, orthant_cycle,
                                      sign_rhos_stretch, spatial_margins)


def exact_ic_cycle(n):
    """Exact IC cycle probability by enumerating ranking-count profiles."""
    total = cyc = 0
    for counts in itertools.product(range(n + 1), repeat=6):
        if sum(counts) != n:
            continue
        w = math.factorial(n)
        for c in counts:
            w //= math.factorial(c)
        m = [sum(counts[k] * ORDER_SIGNS[k][i] for k in range(6))
             for i in range(3)]
        total += w
        if all(x > 0 for x in m) or all(x < 0 for x in m):
            cyc += w
    return cyc / total


def main():
    rng = np.random.default_rng(20261231 + 624)
    print("stretch sweep n=1001 reps=40000")
    for s in [1, 1.5, 2, 3, 5, 10]:
        m = spatial_margins(1001, 40000, rng, stretch=s)
        print(f"  s={s:<4} cycle={cycle_rate(m):.4f} "
              f"orthant={orthant_cycle(sign_rhos_stretch(s)):.4f}")
    print("finite-n IC")
    for n in [3, 5, 7]:
        print(f"  n={n:<5} exact={exact_ic_cycle(n):.4f}")
    for n in [11, 101, 1001]:
        m = ic_margins(n, 40000, rng)
        print(f"  n={n:<5} sim={cycle_rate(m):.4f} "
              f"pred={0.08774 - 0.089 / n:.4f}")
    print("candidate A radius 1.2 (asymmetry drift)")
    cands = CANDS.copy()
    cands[0] = [1.2, 0.0]
    for n in [101, 1001]:
        m = spatial_margins(n, 40000, rng, cands=cands)
        print(f"  n={n:<5} cycle={cycle_rate(m):.4f} "
              f"mean margins/n={np.round(m.mean(axis=0) / n, 4)}")
    print("uniform disc voters, isotropic")
    m = spatial_margins(1001, 40000, rng, dist="disc")
    print(f"  disc cycle={cycle_rate(m):.4f} theory=0.0877")


if __name__ == "__main__":
    main()
