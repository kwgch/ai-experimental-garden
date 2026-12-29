"""exp423: 方向最適化BFS (Beamer型) の辺検査回数。

格子/8正則/RMAT/BA (n約131072) で top-down / 純bottom-up / hybrid
(frontier辺数 > 2E/alpha でBU、frontier < n/beta でTDへ戻る) を比較。
代替機構: bottom-upは常時top-down以下。
頑健性: 隣接次数降順、alpha掃引、ランダム始点。
"""
import os
import random
import statistics

SCALE = float(os.environ.get("SCALE", "1"))
N = max(4096, int(131072 * SCALE))


def build(kind, n, rng):
    adj = [[] for _ in range(n)]

    def add(u, v):
        if u != v:
            adj[u].append(v)
            adj[v].append(u)

    if kind == "grid":
        s = int(n ** 0.5)
        adj = [[] for _ in range(s * s)]
        for y in range(s):
            for x in range(s):
                if x + 1 < s:
                    add(y * s + x, y * s + x + 1)
                if y + 1 < s:
                    add(y * s + x, (y + 1) * s + x)
        return adj, (s // 2) * s + s // 2
    if kind == "reg8":
        stubs = [i for i in range(n) for _ in range(8)]
        rng.shuffle(stubs)
        seen = set()
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            key = (min(u, v), max(u, v))
            if u == v or key in seen:
                continue
            seen.add(key)
            add(u, v)
        return adj, 0
    if kind == "rmat":
        levels = n.bit_length() - 1
        n = 1 << levels
        adj = [[] for _ in range(n)]
        seen = set()
        for _ in range(8 * n):
            u = v = 0
            for k in range(levels):
                r = rng.random()
                bit = 1 << (levels - 1 - k)
                if r < 0.57:
                    pass
                elif r < 0.76:
                    v |= bit
                elif r < 0.95:
                    u |= bit
                else:
                    u |= bit
                    v |= bit
            key = (min(u, v), max(u, v))
            if u == v or key in seen:
                continue
            seen.add(key)
            add(u, v)
        return adj, max(range(n), key=lambda i: len(adj[i]))
    if kind == "ba":
        m = 4
        repeated = []
        for v in range(m + 1):
            for u in range(v):
                add(u, v)
            repeated += [v] * m
        for v in range(m + 1, n):
            targets = set()
            while len(targets) < m:
                targets.add(rng.choice(repeated))
            for u in targets:
                add(u, v)
            repeated += list(targets) + [v] * m
        return adj, max(range(n), key=lambda i: len(adj[i]))
    raise ValueError(kind)


def bfs_costs(adj, src, alpha=14, beta=24):
    """辺検査回数: TD総和 / 純BU総和 / hybrid。BUは未訪問節点の隣接を
    frontier所属が見つかるまで走査。visited bitmap走査語数は別計上。"""
    n = len(adj)
    dist = [-1] * n
    dist[src] = 0
    frontier = [src]
    m2 = sum(len(a) for a in adj)
    td = bu = hybrid = 0
    bu_levels = 0
    mode = "td"
    visited = 1
    depth = 0
    while frontier:
        fset = set(frontier)
        td_level = sum(len(adj[u]) for u in frontier)
        bu_level = 0
        nxt = []
        for v in range(n):
            if dist[v] >= 0:
                continue
            for w in adj[v]:
                bu_level += 1
                if w in fset:
                    nxt.append(v)
                    break
        if mode == "td" and td_level > m2 / alpha:
            mode = "bu"
        elif mode == "bu" and len(frontier) < n / beta:
            mode = "td"
        if mode == "bu":
            bu_levels += 1
        hybrid += bu_level if mode == "bu" else td_level
        td += td_level
        bu += bu_level
        depth += 1
        for v in nxt:
            dist[v] = depth
        visited += len(nxt)
        frontier = nxt
    return dict(n=n, m2=m2, visited=visited, levels=depth, td=td, bu=bu,
                hybrid=hybrid, bu_bitmap_words=bu_levels * n // 64,
                maxdeg=max(len(a) for a in adj))


def agg(rows, key):
    vals = [r[key] for r in rows]
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def report(label, rows):
    n = rows[0]["n"]
    parts = []
    for k in ("td", "bu", "hybrid"):
        m, s = agg(rows, k)
        parts.append(f"{k}/n={m / n:.3f}(sd{s / n:.3f})")
    bu_r, _ = agg(rows, "bu")
    hy_r, _ = agg(rows, "hybrid")
    td_r, _ = agg(rows, "td")
    vis, _ = agg(rows, "visited")
    print(f"{label} n={n} reps={len(rows)} avgdeg={rows[0]['m2'] / n:.2f} "
          f"maxdeg={rows[0]['maxdeg']} visited_frac={vis / n:.3f} "
          f"levels={rows[0]['levels']} " + " ".join(parts) +
          f" bu/td={bu_r / td_r:.3f} hybrid/td={hy_r / td_r:.3f}", flush=True)
    return rows


def main():
    reps = max(1, int(4 * SCALE))
    for kind in ("grid", "reg8", "rmat", "ba"):
        r = 1 if kind == "grid" else reps
        rows = []
        for seed in range(r):
            adj, src = build(kind, N, random.Random(1000 + seed))
            rows.append(bfs_costs(adj, src))
        report(kind, rows)
    # 頑健性1: 隣接次数降順 (RMAT純BU)
    rows_rand, rows_sort = [], []
    for seed in range(reps):
        adj, src = build("rmat", N, random.Random(2000 + seed))
        rows_rand.append(bfs_costs(adj, src))
        deg = [len(a) for a in adj]
        adj_sorted = [sorted(a, key=lambda w: -deg[w]) for a in adj]
        rows_sort.append(bfs_costs(adj_sorted, src))
    report("rmat adj-random", rows_rand)
    report("rmat adj-degdesc", rows_sort)
    print(f"rmat bu sorted/random={agg(rows_sort, 'bu')[0] / agg(rows_rand, 'bu')[0]:.3f}",
          flush=True)
    # 頑健性2: alpha掃引 (reg8)
    for alpha in (4, 14, 50):
        rows = []
        for seed in range(reps):
            adj, src = build("reg8", N, random.Random(3000 + seed))
            rows.append(bfs_costs(adj, src, alpha=alpha))
        report(f"reg8 alpha={alpha}", rows)
    # 頑健性3: ランダム始点 (RMAT、到達可能な節点から)
    rows = []
    for seed in range(reps):
        rng = random.Random(4000 + seed)
        adj, _ = build("rmat", N, rng)
        cand = [i for i in range(len(adj)) if len(adj[i]) >= 4]
        rows.append(bfs_costs(adj, rng.choice(cand)))
    report("rmat random-src", rows)


if __name__ == "__main__":
    main()
