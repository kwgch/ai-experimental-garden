#!/usr/bin/env python3
"""exp188 (follow-up, Uncertainty187): closest pair under repulsion.

Jittered grid on torus, spacing s=1/L, uniform jitter amplitude a*s.
a<0.5: adjacent-pair dx has floor (1-2a)s, so dmin is s-scale.
a=0.5: one point uniform per cell; edge-neighbour pairs have
P(dist<r) ~ (2/3)(r/s)^3, 2n such pairs, so dmin/s ~ n^(-1/3)
(dmin ~ n^(-5/6)), between Poisson n^(-1) and grid n^(-1/2).
Gaussian jitter has no floor: dmin is set by the tail of dx.
Poisson contrast (exp185): mean dmin/s = 0.014 at n=2500.
"""
import math
import random
import statistics as st


def jitter_points(L, a, rng, gaussian_sigma=None):
    pts = []
    for i in range(L):
        for j in range(L):
            if gaussian_sigma is not None:
                dx = rng.gauss(0.0, gaussian_sigma)
                dy = rng.gauss(0.0, gaussian_sigma)
            else:
                dx = rng.uniform(-a, a)
                dy = rng.uniform(-a, a)
            pts.append(((i + 0.5 + dx) / L, (j + 0.5 + dy) / L))
    return pts


def closest_and_nn(pts, L):
    """Exact closest pair + per-point NN via cell hashing (cell=1/L).

    Pairs in non-adjacent cells are >1/L apart, so the result is exact
    whenever the best found is < 1/L (asserted).
    """
    s = 1.0 / L
    grid = {}
    for idx, (x, y) in enumerate(pts):
        grid.setdefault((int(x * L) % L, int(y * L) % L), []).append(idx)
    best = float("inf")
    nn = []
    for idx, (x, y) in enumerate(pts):
        cx, cy = int(x * L) % L, int(y * L) % L
        my_best = float("inf")
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for j in grid.get(((cx + ox) % L, (cy + oy) % L), ()):
                    if j == idx:
                        continue
                    dx = abs(x - pts[j][0]); dx = min(dx, 1.0 - dx)
                    dy = abs(y - pts[j][1]); dy = min(dy, 1.0 - dy)
                    d = math.hypot(dx, dy)
                    my_best = min(my_best, d)
                    if j > idx:
                        best = min(best, d)
        nn.append(my_best)
    assert best < s, f"closest pair {best} not certified (< s={s})"
    return best, nn


def run(L, a, trials, seed, gaussian_sigma=None):
    rng = random.Random(seed)
    dmins, nn_means = [], []
    for _ in range(trials):
        pts = jitter_points(L, a, rng, gaussian_sigma)
        d, nn = closest_and_nn(pts, L)
        dmins.append(d * L)          # in units of s
        nn_means.append(st.mean(nn) * L)
    mean = st.mean(dmins)
    se = st.stdev(dmins) / math.sqrt(trials)
    print(f"L={L} a={a} gauss={gaussian_sigma} trials={trials} "
          f"dmin/s mean={mean:.4f} se={se:.4f} median={st.median(dmins):.4f} "
          f"sd={st.stdev(dmins):.4f} nn/s mean={st.mean(nn_means):.4f}")
    return mean


def main():
    run(50, 0.1, 200, 188)
    run(50, 0.1, 100, 1188)
    run(50, 0.25, 200, 289)
    run(50, 0.4, 200, 390)
    m2500 = run(50, 0.5, 300, 491)
    m10000 = run(100, 0.5, 120, 592)
    print(f"a=0.5 ratio n10000/n2500 = {m10000/m2500:.4f} (4^-1/3=0.6300)")
    print(f"a=0.5 theory mean rho n2500={math.gamma(4/3)/((4/3)*2500)**(1/3):.4f} "
          f"n10000={math.gamma(4/3)/((4/3)*10000)**(1/3):.4f}")
    run(50, 0.0, 200, 693, gaussian_sigma=0.1)


if __name__ == "__main__":
    main()
