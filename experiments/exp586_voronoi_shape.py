#!/usr/bin/env python3
"""exp586 (follow-up of exp585): Poisson-Voronoi shape details --
side-count distribution, mean perimeter, isoperimetric quotient,
area skewness, adjacent-cell area correlation, Lewis slope, centroid
offset of the seed inside its cell. Same exact clipping as exp585;
cells computed on a wider crop so edge-sharing pairs are both known.
"""
import math
import os
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from exp585_poisson_voronoi import cells_for, poisson_points  # noqa: E402


def main(reps=24, seed0=586000):
    pooled = []
    pairs = []          # (area_i, area_j) unordered edge-sharing pairs
    for r in range(reps):
        rng = np.random.default_rng(seed0 + r)
        pts = poisson_points(rng, 1.0, 40.0)
        cells = cells_for(pts, 8.0, 32.0, 6.0)
        by_seed = {c["seed"]: c for c in cells}
        seen = set()
        for c in cells:
            for j in c["sharing"]:
                if j in by_seed and (j, c["seed"]) not in seen:
                    seen.add((c["seed"], j))
                    pairs.append((c["area"], by_seed[j]["area"]))
        pooled.extend(cells)
        print(f"rep{r} cells={len(cells)} pairs_so_far={len(pairs)}", flush=True)
    areas = [c["area"] for c in pooled]
    sides = [c["sides"] for c in pooled]
    pers = [c["per"] for c in pooled]
    ma = statistics.fmean(areas)
    va = statistics.pvariance(areas)
    skew = statistics.fmean([(a - ma) ** 3 for a in areas]) / va ** 1.5
    cnt = Counter(sides)
    n = len(pooled)
    q = [4 * math.pi * c["area"] / c["per"] ** 2 for c in pooled]
    # Lewis slope: regress area/mean on sides
    ms = statistics.fmean(sides)
    slope = (statistics.fmean([(s - ms) * (a / ma) for s, a in zip(sides, areas)])
             / statistics.pvariance(sides))
    # adjacent area correlation
    pa = [p[0] for p in pairs]
    pb = [p[1] for p in pairs]
    mpa, mpb = statistics.fmean(pa), statistics.fmean(pb)
    corr_adj = (statistics.fmean([(a - mpa) * (b - mpb) for a, b in pairs])
                / math.sqrt(statistics.pvariance(pa) * statistics.pvariance(pb)))
    offset = [math.hypot(*c["cent"]) / math.sqrt(c["area"]) for c in pooled]
    print(f"RESULT n={n} mean_area={ma:.4f} median_area={statistics.median(areas):.4f}")
    print("  side dist: " + " ".join(
        f"n={k}:{cnt[k]/n:.4f}" for k in sorted(cnt)))
    print(f"  p6={cnt[6]/n:.4f} p_le4={sum(v for k, v in cnt.items() if k <= 4)/n:.4f} "
          f"mean_sides={ms:.4f} var_sides={statistics.pvariance(sides):.4f}")
    print(f"  mean_perimeter={statistics.fmean(pers):.4f} "
          f"median_perimeter={statistics.median(pers):.4f}")
    print(f"  Q mean={statistics.fmean(q):.4f} median={statistics.median(q):.4f} "
          f"skew_area={skew:.4f} cv2={va/ma**2:.4f}")
    print(f"  lewis_slope={slope:.4f} corr_adjacent={corr_adj:.4f} "
          f"pairs={len(pairs)} pair_mean_area={mpa:.4f}")
    print(f"  centroid_offset/sqrtA mean={statistics.fmean(offset):.4f} "
          f"median={statistics.median(offset):.4f}")


if __name__ == "__main__":
    main()
