"""exp461 transfer J (Evolution 14, 3rd transfer): boundary/small-component
residual -> rumor spread on random geometric graph.
Motif J quantitative form from exp082/085/089: RGG connectivity residual is
carried by small components (size 2-3), decaying only ~1/log n.
Bet on untouched substrate (push rumor, square vs torus): residual
(uninformed = outside giant) is boundary-dominated on the square, size2-3
share is NOT dominant (isolated + size4-10 carry it), residual node count
barely decays as n grows 16x at c=log n, push tail last-1% are low-degree
boundary nodes. Alternative mechanism: ER graph same mean degree (degree
distribution alone, no geometry) should have far smaller residual/faster push.
Robustness: denser c=log n+2.
"""
import math, os, random
from collections import Counter, deque

SCALE = float(os.environ.get("SCALE", "1"))

def rgg(n, c, torus, rng):
    r = math.sqrt(c / (math.pi * n))
    pts = [(rng.random(), rng.random()) for _ in range(n)]
    m = max(1, int(1 / r))
    grid = {}
    for i, (x, y) in enumerate(pts):
        grid.setdefault((min(m - 1, int(x * m)), min(m - 1, int(y * m))), []).append(i)
    adj = [[] for _ in range(n)]
    for i, (x, y) in enumerate(pts):
        gx, gy = min(m - 1, int(x * m)), min(m - 1, int(y * m))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                kx = (gx + dx) % m if torus else gx + dx
                ky = (gy + dy) % m if torus else gy + dy
                for j in grid.get((kx, ky), []):
                    if j <= i:
                        continue
                    ddx = abs(x - pts[j][0]); ddy = abs(y - pts[j][1])
                    if torus:
                        ddx = min(ddx, 1 - ddx); ddy = min(ddy, 1 - ddy)
                    if ddx * ddx + ddy * ddy <= r * r:
                        adj[i].append(j); adj[j].append(i)
    return pts, adj, r

def er_graph(n, c, rng):
    # G(n,p) via geometric skipping per row (approx: independent edges)
    p = c / (n - 1)
    adj = [[] for _ in range(n)]
    for i in range(n):
        j = i + 1
        while j < n:
            # geometric gap
            u = rng.random()
            gap = int(math.log(1 - u) / math.log(1 - p)) if p < 1 else 0
            j += gap
            if j < n:
                adj[i].append(j); adj[j].append(i)
                j += 1
    return adj

def components(adj):
    n = len(adj); comp = [-1] * n; sizes = []
    for s in range(n):
        if comp[s] >= 0:
            continue
        cid = len(sizes); q = deque([s]); comp[s] = cid; sz = 0
        while q:
            u = q.popleft(); sz += 1
            for v in adj[u]:
                if comp[v] < 0:
                    comp[v] = cid; q.append(v)
        sizes.append(sz)
    return comp, sizes

def push_times(adj, seed, rng, target):
    n = len(adj); t = [-1] * n; t[seed] = 0
    informed = [seed]; cnt = 1; rnd = 0
    while cnt < target and rnd < 100000:
        rnd += 1; new = []
        for u in informed:
            if adj[u]:
                v = adj[u][rng.randrange(len(adj[u]))]
                if t[v] < 0:
                    t[v] = rnd; new.append(v)
        informed += new; cnt += len(new)
    return t

def trial(n, c, torus, rng, do_push=False, er=False):
    if er:
        adj = er_graph(n, c, rng); pts = None; r = 0.0
    else:
        pts, adj, r = rgg(n, c, torus, rng)
    comp, sizes = components(adj)
    giant = max(range(len(sizes)), key=lambda i: sizes[i])
    resid = [i for i in range(n) if comp[i] != giant]
    by_size = Counter()
    for i in resid:
        s = sizes[comp[i]]
        by_size[1 if s == 1 else 2 if s == 2 else 3 if s == 3 else 4 if s <= 10 else 11] += 1
    out = {"resid_frac": len(resid) / n, "resid_count": len(resid),
           "share23": (by_size[2] + by_size[3]) / max(1, len(resid)),
           "share_iso": by_size[1] / max(1, len(resid)),
           "share_4_10": by_size[4] / max(1, len(resid))}
    if pts is not None:
        bnd = lambda i: min(pts[i][0], 1 - pts[i][0], pts[i][1], 1 - pts[i][1]) < r
        out["bnd_frac_resid"] = (sum(bnd(i) for i in resid) / max(1, len(resid)))
        out["bnd_frac_all"] = sum(bnd(i) for i in range(n)) / n
    if do_push:
        members = [i for i in range(n) if comp[i] == giant]
        seed = members[rng.randrange(len(members))]
        t = push_times(adj, seed, rng, len(members))
        ts = sorted(t[i] for i in members)
        out["t50"] = ts[len(ts) // 2]
        out["t99"] = ts[int(0.99 * len(ts))]
        out["tall"] = ts[-1]
        last = sorted(members, key=lambda i: -t[i])[:max(1, len(members) // 100)]
        out["last_deg"] = sum(len(adj[i]) for i in last) / len(last)
        out["mean_deg"] = sum(len(a) for a in adj) / n
        if pts is not None:
            out["last_bnd"] = sum(bnd(i) for i in last) / len(last)
    return out

def agg(rows):
    keys = rows[0].keys()
    return {k: sum(r[k] for r in rows if k in r) / max(1, sum(1 for r in rows if k in r))
            for k in keys}

def main():
    for n, trials in [(500, 60), (2000, 40), (8000, 20)]:
        trials = max(5, int(trials * SCALE))
        c = math.log(n)
        for torus in (True, False):
            rng = random.Random(46100 + n + torus)
            rows = [trial(n, c, torus, rng, do_push=(n == 2000)) for _ in range(trials)]
            a = agg(rows)
            print(f"n={n} torus={int(torus)} c={c:.2f} resid_frac={a['resid_frac']:.5f} "
                  f"resid_count={a['resid_count']:.2f} share23={a['share23']:.3f} "
                  f"share_iso={a['share_iso']:.3f} share_4_10={a['share_4_10']:.3f} "
                  f"bnd_resid={a.get('bnd_frac_resid', float('nan')):.3f} bnd_all={a.get('bnd_frac_all', float('nan')):.3f}"
                  + (f" t50={a['t50']:.1f} t99={a['t99']:.1f} tall={a['tall']:.1f} "
                     f"last_deg={a['last_deg']:.2f} mean_deg={a['mean_deg']:.2f} last_bnd={a.get('last_bnd', float('nan')):.3f}"
                     if n == 2000 else ""), flush=True)
    # alternative mechanism: ER same c, n=2000
    n = 2000; c = math.log(n); rng = random.Random(46199)
    rows = [trial(n, c, True, rng, do_push=True, er=True) for _ in range(max(5, int(40 * SCALE)))]
    a = agg(rows)
    print(f"ER n={n} c={c:.2f} resid_frac={a['resid_frac']:.5f} resid_count={a['resid_count']:.2f} "
          f"share23={a['share23']:.3f} t50={a['t50']:.1f} t99={a['t99']:.1f} tall={a['tall']:.1f} "
          f"last_deg={a['last_deg']:.2f} mean_deg={a['mean_deg']:.2f}", flush=True)
    # robustness: denser c=log n + 2
    for torus in (True, False):
        rng = random.Random(46200 + torus)
        rows = [trial(n, c + 2, torus, rng) for _ in range(max(5, int(40 * SCALE)))]
        a = agg(rows)
        print(f"dense n={n} torus={int(torus)} c={c+2:.2f} resid_frac={a['resid_frac']:.5f} "
              f"resid_count={a['resid_count']:.2f} share23={a['share23']:.3f} bnd_resid={a['bnd_frac_resid']:.3f}", flush=True)

if __name__ == "__main__":
    main()
