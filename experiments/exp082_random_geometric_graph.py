"""Exp082: random geometric graph vs Erdos-Renyi at equal mean degree.

n uniform points, connect pairs within r where pi r^2 n = mu.
Torus (periodic) main arm; unit square with boundary as robustness variant.
Grid hashing (cell = r) + union-find. Metrics: largest component fraction,
connectivity rate, mean isolated count, mean degree.
ER alternative: giant fraction solves S = 1 - exp(-mu S).
"""
import math, random, statistics

def components(n, edges):
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    deg = [0] * n
    for a, b in edges:
        deg[a] += 1; deg[b] += 1
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    sizes = {}
    for i in range(n):
        r = find(i); sizes[r] = sizes.get(r, 0) + 1
    return max(sizes.values()), len(sizes), sum(1 for d in deg if d == 0), sum(deg) / n

def edges_grid(pts, r, torus):
    n = len(pts)
    cells = max(1, int(1.0 / r))
    cs = 1.0 / cells
    grid = {}
    for i, (x, y) in enumerate(pts):
        grid.setdefault((min(cells - 1, int(x / cs)), min(cells - 1, int(y / cs))), []).append(i)
    r2 = r * r
    out = []
    # Forward offsets only, so each unordered cell pair is visited once.
    for (cx, cy), idxs in grid.items():
        for dx, dy in ((0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
            nx, ny = cx + dx, cy + dy
            if torus:
                key = (nx % cells, ny % cells)
                if cells <= 2:
                    continue
            else:
                if not (0 <= nx < cells and 0 <= ny < cells):
                    continue
                key = (nx, ny)
            if key not in grid:
                continue
            for i in idxs:
                xi, yi = pts[i]
                for j in grid[key]:
                    if dx == 0 and dy == 0 and j <= i:
                        continue
                    ddx = abs(xi - pts[j][0]); ddy = abs(yi - pts[j][1])
                    if torus:
                        ddx = min(ddx, 1.0 - ddx); ddy = min(ddy, 1.0 - ddy)
                    if ddx * ddx + ddy * ddy <= r2:
                        out.append((min(i, j), max(i, j)))
    return out

def edges_brute(pts, r, torus):
    out = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dx = abs(pts[i][0] - pts[j][0]); dy = abs(pts[i][1] - pts[j][1])
            if torus:
                dx = min(dx, 1.0 - dx); dy = min(dy, 1.0 - dy)
            if dx * dx + dy * dy <= r * r:
                out.append((i, j))
    return out

def run_config(n, mu, trials, seed, torus=True):
    rng = random.Random(seed)
    r = math.sqrt(mu / (math.pi * n))
    giant, conn, iso, deg = [], [], [], []
    for _ in range(trials):
        pts = [(rng.random(), rng.random()) for _ in range(n)]
        g, ncomp, niso, mdeg = components(n, edges_grid(pts, r, torus))
        giant.append(g / n); conn.append(1.0 if ncomp == 1 else 0.0)
        iso.append(niso); deg.append(mdeg)
    def ms(v):
        m = statistics.mean(v)
        se = statistics.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0
        return m, se
    return {"r": r, "giant": ms(giant), "conn": ms(conn), "iso": ms(iso), "deg": ms(deg)}

def er_giant(mu):
    if mu <= 1:
        return 0.0
    s = 0.5
    for _ in range(200):
        s = 1.0 - math.exp(-mu * s)
    return s

if __name__ == "__main__":
    n, trials = 600, 800
    mus = [2.0, 3.0, 5.5, math.log(n), math.log(n) + 1.0]
    for mu in mus:
        res = run_config(n, mu, trials, seed=82, torus=True)
        print(f"torus mu={mu:.3f} r={res['r']:.4f} giant={res['giant'][0]:.4f}(SE{res['giant'][1]:.4f}) "
              f"conn={res['conn'][0]:.4f}(SE{res['conn'][1]:.4f}) iso={res['iso'][0]:.4f}(SE{res['iso'][1]:.4f}) "
              f"deg={res['deg'][0]:.3f} er_giant={er_giant(mu):.4f}")
    res = run_config(n, math.log(n), trials, seed=82, torus=False)
    print(f"square mu={math.log(n):.3f} giant={res['giant'][0]:.4f}(SE{res['giant'][1]:.4f}) "
          f"conn={res['conn'][0]:.4f}(SE{res['conn'][1]:.4f}) iso={res['iso'][0]:.4f}(SE{res['iso'][1]:.4f}) deg={res['deg'][0]:.3f}")
    # Second-seed check on headline mu=3 and connectivity mu=log n.
    for mu in (3.0, math.log(n)):
        res = run_config(n, mu, 400, seed=8202, torus=True)
        print(f"seed2 torus mu={mu:.3f} giant={res['giant'][0]:.4f}(SE{res['giant'][1]:.4f}) conn={res['conn'][0]:.4f} iso={res['iso'][0]:.4f}")
