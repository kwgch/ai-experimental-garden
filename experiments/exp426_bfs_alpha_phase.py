"""追試426 (Uncertainty425): 方向最適化BFSの最適alphaは点ではなく
切替レベルの位相区間か。reg8でn=8192..262144、alpha掃引、beta掃引、
bitmap語走査込みコスト、RMAT/gridでのalpha感度を測る。
代替機構: alpha=4が全n・全グラフで一様に最良 (単調)。
"""
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp423_direction_bfs import build, bfs_costs  # noqa: E402

SCALE = float(os.environ.get("SCALE", "1"))
REPS = max(1, int(4 * SCALE))


def frontier_profile(adj, src):
    """レベルごとの frontier辺数/2E と BU/TD 比。切替位相の予測材料。"""
    n = len(adj)
    dist = [-1] * n
    dist[src] = 0
    frontier = [src]
    m2 = sum(len(a) for a in adj)
    prof = []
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
        prof.append((depth, len(frontier) / n, td_level / m2,
                     bu_level / max(td_level, 1)))
        depth += 1
        for v in nxt:
            dist[v] = depth
        frontier = nxt
    return prof


def sweep(kind, n, alphas, reps=REPS, beta=24, seed0=3000):
    graphs = [build(kind, n, random.Random(seed0 + s)) for s in range(reps)]
    out = {}
    for alpha in alphas:
        rows = [bfs_costs(adj, src, alpha=alpha, beta=beta)
                for adj, src in graphs]
        hy = [r["hybrid"] / r["td"] for r in rows]
        hyw = [(r["hybrid"] + r["bu_bitmap_words"]) / r["td"] for r in rows]
        out[alpha] = statistics.mean(hy)
        print(f"{kind} n={rows[0]['n']} alpha={alpha} beta={beta} "
              f"reps={reps} hy/td={statistics.mean(hy):.3f}"
              f"(sd{statistics.pstdev(hy):.3f}) "
              f"hy+words/td={statistics.mean(hyw):.3f} "
              f"levels={rows[0]['levels']}", flush=True)
    best = min(out, key=out.get)
    print(f"{kind} n={n} oracle_alpha={best} oracle={out[best]:.3f} "
          f"alpha14={out.get(14, float('nan')):.3f}", flush=True)
    return out


def main():
    alphas = (2, 4, 8, 14, 25, 50)
    for n in (8192, 16384, 32768, 65536, 131072, 262144):
        nn = max(2048, int(n * SCALE))
        sweep("reg8", nn, alphas)
        if SCALE >= 1 and n in (32768, 131072, 262144):
            adj, src = build("reg8", n, random.Random(3000))
            prof = frontier_profile(adj, src)
            print(f"reg8 n={n} profile " + " ".join(
                f"L{d}:f={ff:.3f},td/m2={tm:.3f},bu/td={bt:.2f}"
                for d, ff, tm, bt in prof), flush=True)
    # beta掃引 (戻り条件)
    for beta in (4, 12, 24, 48, 96):
        sweep("reg8", max(4096, int(65536 * SCALE)), (14,), beta=beta)
    # 頑健性: RMAT / grid の alpha感度
    sweep("rmat", max(4096, int(131072 * SCALE)), alphas, seed0=2000)
    sweep("grid", max(4096, int(131072 * SCALE)), (4, 14, 50), reps=1)


if __name__ == "__main__":
    main()
