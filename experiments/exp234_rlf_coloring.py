"""Exp234: RLF (recursive largest first) greedy coloring.

Follow-up to Uncertainty232: DSATUR / iterated greedy floor ~115 on
G(1000,0.5).  RLF builds each color class by repeatedly adding the
candidate vertex with most neighbours in the excluded set (vertices
adjacent to the class).  Variant scores by degree in remaining graph.
Bitset adjacency (Python ints).
"""
import math
import sys

import numpy as np


def gen_graph(n, p, rng):
    """Return adjacency bitmasks (no self loops)."""
    adj = [0] * n
    # upper triangle in blocks to bound memory
    for i in range(n):
        if i + 1 < n:
            row = rng.random(n - i - 1) < p
            js = np.nonzero(row)[0] + (i + 1)
            mask = 0
            for j in js:
                mask |= 1 << int(j)
                adj[int(j)] |= 1 << i
            adj[i] |= mask
    return adj


def rlf_coloring(adj, n, variant=False):
    """Return list of color class sizes."""
    remaining = (1 << n) - 1
    sizes = []
    while remaining:
        # start class: max degree within remaining
        cand = []
        m = remaining
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            cand.append(v)
            m ^= lsb
        v0 = max(cand, key=lambda v: (adj[v] & remaining).bit_count())
        cls = [v0]
        excluded = adj[v0] & remaining
        cand_mask = remaining & ~excluded & ~(1 << v0)
        cand = [v for v in cand if (cand_mask >> v) & 1]
        while cand:
            if variant:
                # score: degree within remaining graph
                v = max(cand, key=lambda v: (adj[v] & remaining).bit_count())
            else:
                # RLF score: neighbours in excluded set; tie: degree in cand+excluded
                v = max(cand, key=lambda v: ((adj[v] & excluded).bit_count(),
                                             (adj[v] & remaining).bit_count()))
            cls.append(v)
            newly = adj[v] & cand_mask
            excluded |= newly
            cand_mask &= ~newly
            cand_mask &= ~(1 << v)
            cand = [u for u in cand if u != v and not ((newly >> u) & 1)]
        sizes.append(len(cls))
        for v in cls:
            remaining &= ~(1 << v)
    return sizes


def summarize(label, colors, firsts=None, seconds=None):
    c = np.array(colors, dtype=float)
    se = c.std(ddof=1) / math.sqrt(len(c)) if len(c) > 1 else 0.0
    print(f"{label}: graphs={len(c)} colors mean={c.mean():.3f} SE={se:.3f} "
          f"median={np.median(c):.1f} sd={c.std(ddof=1):.3f}")
    if firsts is not None:
        f = np.array(firsts, dtype=float)
        s = np.array(seconds, dtype=float)
        print(f"  first_class mean={f.mean():.3f} second mean={s.mean():.3f} "
              f"ratio2/1={s.mean()/f.mean():.4f}")
    return float(c.mean())


def run_condition(n, p, graphs, rng, variant=False, label=""):
    colors, firsts, seconds = [], [], []
    for _ in range(graphs):
        adj = gen_graph(n, p, rng)
        sizes = rlf_coloring(adj, n, variant=variant)
        assert sum(sizes) == n
        colors.append(len(sizes))
        firsts.append(sizes[0])
        seconds.append(sizes[1] if len(sizes) > 1 else 0)
    return summarize(label, colors, firsts, seconds)


def main():
    smoke = "--smoke" in sys.argv
    rng = np.random.default_rng(20261227)
    if smoke:
        run_condition(200, 0.5, 3, rng, label="smoke RLF n=200")
        return
    # paired: same graphs for RLF and variant -> regenerate with same seeds
    graphs = 40
    seeds = [int(rng.integers(0, 2**31)) for _ in range(graphs)]
    colors, firsts, seconds, vcolors = [], [], [], []
    for sd in seeds:
        adj = gen_graph(1000, 0.5, np.random.default_rng(sd))
        sizes = rlf_coloring(adj, 1000)
        vsizes = rlf_coloring(adj, 1000, variant=True)
        assert sum(sizes) == 1000 and sum(vsizes) == 1000
        colors.append(len(sizes)); firsts.append(sizes[0]); seconds.append(sizes[1])
        vcolors.append(len(vsizes))
    mean_c = summarize("RLF G(1000,0.5)", colors, firsts, seconds)
    mean_v = summarize("variant remaining-degree G(1000,0.5)", vcolors)
    print(f"variant-RLF diff={mean_v-mean_c:.3f} mean_class={1000/mean_c:.3f}")
    # second seed batch headline check
    run_condition(1000, 0.5, 15, np.random.default_rng(999), label="RLF G(1000,0.5) seed2")
    mean2000 = run_condition(2000, 0.5, 12, rng, label="RLF G(2000,0.5)")
    print(f"ratio colors2000/colors1000={mean2000/mean_c:.4f}")
    run_condition(1000, 0.1, 25, rng, label="RLF G(1000,0.1)")


if __name__ == "__main__":
    main()
