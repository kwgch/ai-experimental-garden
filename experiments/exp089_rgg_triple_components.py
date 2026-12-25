#!/usr/bin/env python3
"""Exp089: RGG small components of size>=3 at mu=log n (Uncertainty93)."""
import math
import random
import sys
from collections import defaultdict


def component_sizes(n, mu, rng):
    r = math.sqrt(mu / (math.pi * n))
    xs = [rng.random() for _ in range(n)]
    ys = [rng.random() for _ in range(n)]
    nc = max(1, int(1.0 / r))
    grid = defaultdict(list)
    for i in range(n):
        grid[(int(xs[i] * nc) % nc, int(ys[i] * nc) % nc)].append(i)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    r2 = r * r
    for i in range(n):
        x, y = xs[i], ys[i]
        cx, cy = int(x * nc) % nc, int(y * nc) % nc
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get(((cx + dx) % nc, (cy + dy) % nc), ()):
                    if j <= i:
                        continue
                    ddx = abs(x - xs[j]); ddx = min(ddx, 1 - ddx)
                    if ddx > r:
                        continue
                    ddy = abs(y - ys[j]); ddy = min(ddy, 1 - ddy)
                    if ddx * ddx + ddy * ddy <= r2:
                        ra, rb = find(i), find(j)
                        if ra != rb:
                            parent[ra] = rb
    sizes = defaultdict(int)
    for i in range(n):
        sizes[find(i)] += 1
    return list(sizes.values())


def brute_sizes(n, mu, xs, ys):
    """Independent O(n^2) component sizes for tests."""
    r = math.sqrt(mu / (math.pi * n))
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            ddx = abs(xs[i] - xs[j]); ddx = min(ddx, 1 - ddx)
            ddy = abs(ys[i] - ys[j]); ddy = min(ddy, 1 - ddy)
            if ddx * ddx + ddy * ddy <= r * r:
                parent[find(i)] = find(j)
    sizes = defaultdict(int)
    for i in range(n):
        sizes[find(i)] += 1
    return sorted(sizes.values())


def run_case(n, mu, trials, rng, label):
    tot = defaultdict(float)
    tot2 = defaultdict(float)
    conn = 0
    for _ in range(trials):
        comp = component_sizes(n, mu, rng)
        if len(comp) == 1:
            conn += 1
        counts = {
            "size1": sum(1 for s in comp if s == 1),
            "size2": sum(1 for s in comp if s == 2),
            "size3": sum(1 for s in comp if s == 3),
            "size4": sum(1 for s in comp if s == 4),
            "size_ge4": sum(1 for s in comp if s >= 4),
            "size_ge5": sum(1 for s in comp if s >= 5),
            # small components only: exclude the giant (largest) component
            "small_ge4": sum(1 for s in comp if s >= 4) - (1 if max(comp) >= 4 else 0),
            "small_ge5": sum(1 for s in comp if s >= 5) - (1 if max(comp) >= 5 else 0),
            "small_ge2": sum(1 for s in comp if 2 <= s <= 20),
        }
        for k, v in counts.items():
            tot[k] += v
            tot2[k] += v * v
    p = conn / trials
    out = {}
    parts = [f"{label} n={n} mu={mu:.4f} trials={trials} "
             f"p_conn={p:.4f} se={math.sqrt(p*(1-p)/trials):.4f}"]
    for k in ("size1", "size2", "size3", "size4", "size_ge4", "size_ge5",
              "small_ge4", "small_ge5", "small_ge2"):
        mean = tot[k] / trials
        var = max(tot2[k] / trials - mean * mean, 0.0)
        out[k] = mean
        parts.append(f"{k}={mean:.4f}(se{math.sqrt(var/trials):.4f})")
    if p > 0:
        resid = -math.log(p) - 1.0 - 0.268
        parts.append(f"resid_vs_pairs={resid:.4f}")
    print(" ".join(parts), flush=True)
    out["p_conn"] = p
    return out


def run(seed=20261225):
    rng = random.Random(seed)
    a = run_case(600, math.log(600), 800, rng, "base")
    b = run_case(9600, math.log(9600), 400, rng, "base")
    c = run_case(9600, math.log(9600) + 1.0, 400, rng, "mu+1")
    print(f"ratio_size3_9600/600={b['size3']/a['size3']:.4f} "
          f"ratio_size3_mu+1/base={c['size3']/b['size3']:.4f} "
          f"mu2_size3_9600={b['size3']*math.log(9600)**2:.3f} "
          f"mu2_size3_600={a['size3']*math.log(600)**2:.3f}")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 20261225)
