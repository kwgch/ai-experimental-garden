#!/usr/bin/env python3
"""Experiment 119: k-core emergence in ER graphs -- continuous or jump?

Fixed point q = P(Pois(c q) >= k-1), core fraction = P(Pois(c q) >= k).
2-core emerges continuously at c=1; 3-core jumps at c~3.35 to frac~0.3;
4-core jumps at c~5.14 to frac~0.44.
Alternative (giant-component type): fraction grows continuously from 0.
Robustness: 4-regular random graph (same mean degree, no degree variance).
"""
import argparse, json, math, random
from collections import deque


def core_fraction(n, edges, k):
    adj = [[] for _ in range(n)]
    deg = [0] * n
    for u, v in edges:
        adj[u].append(v); adj[v].append(u)
        deg[u] += 1; deg[v] += 1
    alive = [True] * n
    dq = deque(i for i in range(n) if deg[i] < k)
    removed = 0
    while dq:
        u = dq.popleft()
        if not alive[u] or deg[u] >= k:
            continue
        alive[u] = False; removed += 1
        for w in adj[u]:
            if alive[w]:
                deg[w] -= 1
                if deg[w] < k:
                    dq.append(w)
    return (n - removed) / n


def er_edges(n, c, rng):
    m = int(round(c * n / 2))
    edges = set()
    while len(edges) < m:
        u = rng.randrange(n); v = rng.randrange(n)
        if u == v:
            continue
        if u > v:
            u, v = v, u
        edges.add((u, v))
    return list(edges)


def regular_edges(n, d, rng):
    # Configuration model; drop self-loops/multi-edges (few at this n).
    while True:
        stubs = [i for i in range(n) for _ in range(d)]
        rng.shuffle(stubs)
        edges = set(); bad = 0
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v:
                bad += 1; continue
            if u > v:
                u, v = v, u
            if (u, v) in edges:
                bad += 1; continue
            edges.add((u, v))
        if bad <= n // 100:
            return list(edges)


def pois_ge(lam, k):
    return 1.0 - sum(math.exp(-lam) * lam ** i / math.factorial(i)
                     for i in range(k))


def theory_frac(c, k):
    q = 0.99
    for _ in range(10000):
        nq = pois_ge(c * q, k - 1)
        if abs(nq - q) < 1e-14:
            q = nq; break
        q = nq
    return pois_ge(c * q, k)


def summarize(vals):
    m = sum(vals) / len(vals)
    var = sum((x - m) ** 2 for x in vals) / max(1, len(vals) - 1)
    return {"mean": m, "se": math.sqrt(var / len(vals)),
            "min": min(vals), "max": max(vals), "trials": len(vals)}


def run(n, c, ks, trials, seed):
    rng = random.Random(seed)
    out = {k: [] for k in ks}
    for _ in range(trials):
        edges = er_edges(n, c, rng)
        for k in ks:
            out[k].append(core_fraction(n, edges, k))
    return {str(k): summarize(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(run(2000, 3.45, [3], 3, seed=1))); return
    res = {}
    for c, ks, seed in [(3.0, [2, 3], 11901), (3.3, [3], 11902),
                        (3.45, [3], 11903), (4.0, [3], 11904),
                        (5.0, [4], 11905), (5.3, [4], 11906)]:
        res[f"er_c{c}"] = run(20000, c, ks, 24, seed)
        res[f"er_c{c}"]["theory"] = {str(k): theory_frac(c, k) for k in ks}
    # second seed for headline c=3.45
    res["er_c3.45_seed2"] = run(20000, 3.45, [3], 24, 11913)
    # finite-n near threshold
    rng = random.Random(11907)
    vals = [core_fraction(2000, er_edges(2000, 3.35, rng), 3)
            for _ in range(200)]
    big = [v for v in vals if v > 0.1]
    res["finite_n2000_c3.35"] = {
        "p_gt_0.1": len(big) / len(vals),
        "cond_mean_gt_0.1": (sum(big) / len(big)) if big else None,
        "mean": sum(vals) / len(vals), "trials": len(vals),
        "frac_zero": sum(1 for v in vals if v == 0) / len(vals)}
    # robustness: 4-regular
    rng = random.Random(11908)
    vals = [core_fraction(20000, regular_edges(20000, 4, rng), 3)
            for _ in range(12)]
    res["regular4_3core"] = summarize(vals)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
