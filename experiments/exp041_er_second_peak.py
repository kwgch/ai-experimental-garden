"""Exp041 (follow-up, Uncertainty 46): where does the ER second-largest
component peak, in critical-window units lambda=(c-1)*n^(1/3)?

n=5000 (300 trials) and n=20000 (200 trials), lambda in -2..3.
Reuses exp037's union-find component_sizes.
"""
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from exp037_er_giant import component_sizes


def run(n, lam, trials, seed):
    c = 1.0 + lam / n ** (1 / 3)
    rng = random.Random(seed)
    seconds, largests = [], []
    for _ in range(trials):
        m = int(round(c * n / 2))
        edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(m)]
        sizes = component_sizes(n, edges)
        largests.append(sizes[0])
        seconds.append(sizes[1] if len(sizes) > 1 else 0)
    return {
        "c": c,
        "mean_second": statistics.mean(seconds),
        "se_second": statistics.pstdev(seconds) / math.sqrt(trials),
        "median_second": statistics.median(seconds),
        "mean_largest": statistics.mean(largests),
    }


def main():
    all_res = {}
    for n, trials in ((5000, 300), (20000, 200)):
        res = {}
        for lam in (-2, -1, 0, 1, 2, 3):
            r = run(n, lam, trials, 4101 + n // 1000)
            res[lam] = r
            print(f"n={n} lambda={lam} c={r['c']:.4f} "
                  f"mean_second={r['mean_second']:.1f} "
                  f"se={r['se_second']:.1f} "
                  f"median_second={r['median_second']:.0f} "
                  f"mean_largest={r['mean_largest']:.1f}")
        peak = max(res, key=lambda l: res[l]["mean_second"])
        print(f"n={n} peak_lambda={peak} "
              f"second(lambda0)/n^(2/3)={res[0]['mean_second']/n**(2/3):.3f}")
        all_res[n] = (res, peak)
    r5, _ = all_res[5000]
    r20, _ = all_res[20000]
    print(f"ratio second lambda0 20000/5000 = "
          f"{r20[0]['mean_second']/r5[0]['mean_second']:.3f} "
          f"(4^(2/3)={4**(2/3):.3f})")
    print(f"n=20000 second(lambda3)/second(lambda0) = "
          f"{r20[3]['mean_second']/r20[0]['mean_second']:.3f}")
    print(f"n=20000 second(lambda-2)/second(lambda0) = "
          f"{r20[-2]['mean_second']/r20[0]['mean_second']:.3f}")


if __name__ == "__main__":
    main()
