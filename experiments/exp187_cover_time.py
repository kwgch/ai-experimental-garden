#!/usr/bin/env python3
"""exp187: cover time of random walks on complete graph / cycle / tori.

Complete graph: geometric waiting sum, mean (n-1) H_{n-1}.
Cycle: mean n(n-1)/2 exactly (n^2 scale, not coupon n log n).
2D torus: mean ~ (4/pi) n (ln n)^2.  3D torus: mean ~ G n ln n with
G = 1/(1-return prob) ~ 1.516.  Lazy walk = exact factor 2 in steps.
Alternative mechanism: iid coupon sampling would give n log n everywhere.
"""
import math
import statistics as st

import numpy as np


def expected_complete(n):
    return (n - 1) * sum(1.0 / k for k in range(1, n))


def cover_complete(n, trials, rng):
    total = np.zeros(trials, dtype=np.int64)
    for k in range(1, n):  # k visited, new-node prob (n-k)/(n-1)
        total += rng.geometric((n - k) / (n - 1), size=trials)
    return total


def cover_cycle(n, trials, rng):
    pos = np.zeros(trials, dtype=np.int64)
    visited = np.zeros((trials, n), dtype=bool)
    visited[:, 0] = True
    remaining = np.full(trials, n - 1)
    cover = np.zeros(trials, dtype=np.int64)
    t = 0
    active = remaining > 0
    while active.any():
        t += 1
        step = rng.choice(np.array([-1, 1]), size=trials)
        pos = (pos + step) % n
        idx = np.where(active)[0]
        new = ~visited[idx, pos[idx]]
        visited[idx, pos[idx]] = True
        remaining[idx] -= new.astype(np.int64)
        done = idx[remaining[idx] == 0]
        cover[done] = t
        active = remaining > 0
        assert t < 100 * n * n
    return cover


def cover_torus(shape, trials, rng, lazy=0.0):
    dim = len(shape)
    n = int(np.prod(shape))
    pos = np.zeros((trials, dim), dtype=np.int64)
    visited = np.zeros((trials, n), dtype=bool)
    visited[:, 0] = True
    remaining = np.full(trials, n - 1)
    cover = np.zeros(trials, dtype=np.int64)
    strides = np.array([int(np.prod(shape[d + 1:])) if d + 1 < dim else 1
                        for d in range(dim)])
    t = 0
    while (remaining > 0).any():
        t += 1
        axis = rng.integers(0, dim, size=trials)
        step = rng.choice(np.array([-1, 1]), size=trials)
        if lazy:
            step = np.where(rng.random(trials) < lazy, 0, step)
        rows = np.arange(trials)
        pos[rows, axis] = (pos[rows, axis] + step) % np.array(shape)[axis]
        flat = pos @ strides
        active = remaining > 0
        idx = np.where(active)[0]
        new = ~visited[idx, flat[idx]]
        visited[idx, flat[idx]] = True
        remaining[idx] -= new.astype(np.int64)
        cover[idx[remaining[idx] == 0]] = t
        assert t < 200 * n * (math.log(n) ** 2 + 1)
    return cover


def summ(name, x):
    x = [float(v) for v in x]
    mean = st.mean(x)
    se = st.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else 0.0
    print(f"{name}: trials={len(x)} mean={mean:.2f} se={se:.2f} "
          f"median={st.median(x):.1f} sd={st.stdev(x):.2f} "
          f"median/mean={st.median(x)/mean:.4f} sd/mean={st.stdev(x)/mean:.4f}")
    return mean


def main():
    rng = np.random.default_rng(187)
    kc = cover_complete(200, 4000, rng)
    print(f"expected_complete(200)={expected_complete(200):.2f}")
    summ("K200", kc)
    summ("K200_altseed", cover_complete(200, 2000, np.random.default_rng(1187)))
    cy = cover_cycle(100, 2000, rng)
    print("expected_cycle(100)=4950")
    summ("C100", cy)
    t16 = cover_torus((16, 16), 300, rng)
    m16 = summ("torus2_L16", t16)
    print(f"  ratio n(ln n)^2: {m16/(256*math.log(256)**2):.4f} (4/pi=1.2732)")
    t32 = cover_torus((32, 32), 120, rng)
    m32 = summ("torus2_L32", t32)
    print(f"  ratio n(ln n)^2: {m32/(1024*math.log(1024)**2):.4f} "
          f"L32/L16={m32/m16:.4f}")
    summ("torus2_L16_altseed", cover_torus((16, 16), 150, np.random.default_rng(2187)))
    t3 = cover_torus((8, 8, 8), 300, rng)
    m3 = summ("torus3_L8", t3)
    print(f"  ratio n ln n: {m3/(512*math.log(512)):.4f} (G~1.516)")
    lz = cover_torus((16, 16), 300, rng, lazy=0.5)
    mlz = summ("torus2_L16_lazy0.5", lz)
    print(f"  lazy/simple={mlz/m16:.4f}")


if __name__ == "__main__":
    main()
