#!/usr/bin/env python3
"""exp190 (follow-up, Uncertainty189): 2D cover-time correction shape.

exp187: torus constant mean/(n (ln n)^2) was 0.368 (L16), 0.343 (L32),
approaching 1/pi = 0.318 from above (the 4/pi prediction had dropped
the ln n = 2 ln L conversion).  Here L64 tests whether the correction
keeps decaying like 1/log: fit from L32 gives ~0.339 at L64.
Fluctuations: sd/mean should decay like 1/ln n (Gumbel scale n ln n
against mean n (ln n)^2 / pi); median < mean (right tail).
Alternative: coupon mechanism (n ln n mean, ratio L64/L32 = 4.8) and
constant-correction (constant stays 0.343).
Robustness: reflecting boundary L32 (mirror reflection, centre start)
vs torus; last-covered site should concentrate on the boundary
(perimeter is 124/1024 = 12% of sites), corners hardest.
Centre check: position count n = L^2; mean/median/sd reported apart.
"""
import math
import statistics as st

import numpy as np


def cover(L, trials, rng, boundary=False):
    """Cover times and last-covered flat site, centre start.

    boundary=False: torus. boundary=True: mirror reflection
    (-1 -> 1, L -> L-2), so the walk always moves.
    """
    n = L * L
    pos = np.full((trials, 2), L // 2, dtype=np.int64)
    visited = np.zeros((trials, n), dtype=bool)
    visited[:, (L // 2) * L + L // 2] = True
    remaining = np.full(trials, n - 1, dtype=np.int64)
    cover_t = np.zeros(trials, dtype=np.int64)
    last_site = np.full(trials, -1, dtype=np.int64)
    rows = np.arange(trials)
    t = 0
    chunk = 8192
    while (remaining > 0).any():
        axes = rng.integers(0, 2, size=(chunk, trials))
        steps = rng.choice(np.array([-1, 1]), size=(chunk, trials))
        for k in range(chunk):
            if not (remaining > 0).any():
                break
            t += 1
            axis = axes[k]
            new_coord = pos[rows, axis] + steps[k]
            if boundary:
                new_coord = np.where(new_coord < 0, 1, new_coord)
                new_coord = np.where(new_coord >= L, L - 2, new_coord)
            else:
                new_coord = new_coord % L
            pos[rows, axis] = new_coord
            flat = pos[:, 0] * L + pos[:, 1]
            active = remaining > 0
            idx = rows[active]
            new = ~visited[idx, flat[idx]]
            visited[idx, flat[idx]] = True
            remaining[idx] -= new.astype(np.int64)
            done = idx[remaining[idx] == 0]
            cover_t[done] = t
            last_site[done] = flat[done]
            assert t < 200 * n * (math.log(n) ** 2 + 1)
    return cover_t, last_site


def summ(name, x):
    x = [float(v) for v in x]
    mean = st.mean(x)
    se = st.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else 0.0
    print(f"{name}: trials={len(x)} mean={mean:.2f} se={se:.2f} "
          f"median={st.median(x):.1f} sd={st.stdev(x):.2f} "
          f"median/mean={st.median(x)/mean:.4f} sd/mean={st.stdev(x)/mean:.4f}")
    return mean


def const_of(mean, L):
    n = L * L
    return mean / (n * math.log(n) ** 2)


def main():
    rng = np.random.default_rng(190)
    t32, _ = cover(32, 160, rng)
    m32 = summ("torus_L32", t32)
    print(f"  const L32={const_of(m32, 32):.4f} (exp187: 0.343, 1/pi=0.3183)")
    t64, _ = cover(64, 160, rng)
    m64 = summ("torus_L64", t64)
    print(f"  const L64={const_of(m64, 64):.4f} "
          f"mean_ratio_L64/L32={m64/m32:.4f} "
          f"const_diff={const_of(m64, 64)-const_of(m32, 32):.4f}")
    t64b, _ = cover(64, 80, np.random.default_rng(1190))
    m64b = summ("torus_L64_altseed", t64b)
    print(f"  const L64 altseed={const_of(m64b, 64):.4f}")
    tb, last = cover(32, 160, rng, boundary=True)
    mb = summ("boundary_L32", tb)
    print(f"  boundary/torus mean ratio={mb/m32:.4f}")
    xs, ys = last // 32, last % 32
    on_boundary = (xs == 0) | (xs == 31) | (ys == 0) | (ys == 31)
    corner = ((xs == 0) | (xs == 31)) & ((ys == 0) | (ys == 31))
    print(f"  last site on boundary frac={float(np.mean(on_boundary)):.4f} "
          f"(site share {124/1024:.4f}) corner frac={float(np.mean(corner)):.4f} "
          f"(site share {4/1024:.4f})")


if __name__ == "__main__":
    main()
