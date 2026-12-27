"""exp263: Karger random contraction min-cut success vs graph structure.

Karger: repeatedly contract a uniformly random remaining edge (multi-edges
count separately) until 2 supernodes; the cut between them is the output.
Equivalent implementation: give every original edge an iid priority and
contract in increasing priority order (Kruskal-style) until 2 components;
the next contracted edge is uniform among remaining original edges.

Centre check: vertex count n, edge count, mincut value, success = cut==mincut,
mean/SE/median of cut and smaller-side size separated.
"""
import numpy as np


def cycle_edges(n):
    return [(i, (i + 1) % n) for i in range(n)]


def complete_edges(n, offset=0):
    return [(offset + i, offset + j) for i in range(n) for j in range(i + 1, n)]


def barbell_edges(m=50, bridge_weight=1):
    edges = complete_edges(m, 0) + complete_edges(m, m)
    edges += [(0, m)] * bridge_weight
    return edges, 2 * m


def two_cycles_edges(m=50):
    edges = cycle_edges(m) + [(a + m, b + m) for a, b in cycle_edges(m)]
    edges += [(0, m), (m // 2, m + m // 2)]
    return edges, 2 * m


def torus_edges(L=10):
    edges = []
    for x in range(L):
        for y in range(L):
            v = x * L + y
            edges.append((v, ((x + 1) % L) * L + y))
            edges.append((v, x * L + (y + 1) % L))
    return edges, L * L


def karger_once(rng, edges, n):
    """Return (cut, smaller_side_size)."""
    order = rng.permutation(len(edges))
    parent = list(range(n))
    size = [1] * n

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    components = n
    for idx in order:
        if components <= 2:
            break
        a, b = edges[idx]
        ra, rb = find(a), find(b)
        if ra != rb:
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            size[ra] += size[rb]
            components -= 1
    roots = [find(v) for v in range(n)]
    root0 = roots[0]
    side = sum(1 for r in roots if r == root0)
    cut = sum(1 for a, b in edges if (roots[a] == root0) != (roots[b] == root0))
    return cut, min(side, n - side)


def run(name, edges, n, mincut, trials, rng):
    cuts = np.empty(trials)
    small = np.empty(trials)
    for t in range(trials):
        cuts[t], small[t] = karger_once(rng, edges, n)
    succ = np.mean(cuts == mincut)
    se = np.sqrt(succ * (1 - succ) / trials)
    print(f"{name}: n={n} edges={len(edges)} mincut={mincut} trials={trials} "
          f"success={succ:.4f} (SE={se:.4f}) cut_mean={cuts.mean():.3f} "
          f"cut_median={np.median(cuts):.1f} cut_q90={np.quantile(cuts,0.9):.1f} "
          f"small_median={np.median(small):.1f} small_mean={small.mean():.2f}")
    return succ


def main():
    rng = np.random.default_rng(263)
    run("cycle C100", cycle_edges(100), 100, 2, 20000, rng)
    e, n = barbell_edges(50, 1)
    s = run("barbell K50+K50 bridge1", e, n, 1, 20000, rng)
    print(f"barbell success / bound 2/(n(n-1)) = {s / (2/(100*99)):.1f}x")
    rng2 = np.random.default_rng(1263)
    run("barbell seed2", e, n, 1, 20000, rng2)
    run("complete K50", complete_edges(50), 50, 49, 20000, rng)
    e100, n100 = barbell_edges(50, 100)
    run("barbell bridge weight100 (robustness)", e100, n100, 100, 20000, rng)
    et, nt = torus_edges(10)
    run("torus 10x10", et, nt, 4, 20000, rng)
    e2, n2 = two_cycles_edges(50)
    run("two C50 + 2 bridges", e2, n2, 2, 20000, rng)
    # extra: path (tree) sanity, smaller barbell scaling
    run("path P100", [(i, i + 1) for i in range(99)], 100, 1, 5000, rng)
    e25, n25 = barbell_edges(25, 1)
    run("barbell K25+K25", e25, n25, 1, 20000, rng)


if __name__ == "__main__":
    main()
