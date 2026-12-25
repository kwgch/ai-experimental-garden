"""Exp085: torus RGG connectivity at mu=log n for n=600/2400/9600.
Grid method; component sizes via union-find.
"""
import random, math, sys
from collections import defaultdict

def trial(n, rng):
    mu = math.log(n)
    r = math.sqrt(mu / (math.pi * n))  # torus side 1, pi r^2 n = mu
    pts = [(rng.random(), rng.random()) for _ in range(n)]
    cell = r
    nc = max(1, int(1.0 / cell))
    grid = defaultdict(list)
    for i, (x, y) in enumerate(pts):
        grid[(int(x * nc) % nc, int(y * nc) % nc)].append(i)
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    r2 = r * r
    for i, (x, y) in enumerate(pts):
        cx, cy = int(x * nc) % nc, int(y * nc) % nc
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get(((cx + dx) % nc, (cy + dy) % nc), ()):
                    if j <= i:
                        continue
                    ddx = abs(x - pts[j][0]); ddx = min(ddx, 1 - ddx)
                    ddy = abs(y - pts[j][1]); ddy = min(ddy, 1 - ddy)
                    if ddx * ddx + ddy * ddy <= r2:
                        union(i, j)
    sizes = defaultdict(int)
    for i in range(n):
        sizes[find(i)] += 1
    comp = list(sizes.values())
    return dict(connected=1 if len(comp) == 1 else 0,
                isolated=sum(1 for s in comp if s == 1),
                pairs=sum(1 for s in comp if s == 2),
                triples=sum(1 for s in comp if s == 3),
                ncomp=len(comp), largest=max(comp) / n)

def brute_connected(n, pts, r):
    """Independent O(n^2) check for tests."""
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            ddx = abs(pts[i][0] - pts[j][0]); ddx = min(ddx, 1 - ddx)
            ddy = abs(pts[i][1] - pts[j][1]); ddy = min(ddy, 1 - ddy)
            if ddx * ddx + ddy * ddy <= r * r:
                parent[find(i)] = find(j)
    return len({find(i) for i in range(n)})

def run(seed=20261225):
    rng = random.Random(seed)
    for n, trials in [(600, 800), (2400, 400), (9600, 200)]:
        rows = [trial(n, rng) for _ in range(trials)]
        def avg(key):
            return sum(r[key] for r in rows) / trials
        p = avg("connected")
        print(f"n={n} trials={trials} mu={math.log(n):.4f} p_conn={p:.4f} "
              f"se={math.sqrt(p*(1-p)/trials):.4f} isolated={avg('isolated'):.4f} "
              f"pairs={avg('pairs'):.4f} triples={avg('triples'):.4f} "
              f"ncomp={avg('ncomp'):.3f} largest={avg('largest'):.4f}")

if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 20261225)
