#!/usr/bin/env python3
"""exp591 cuckoo hashing: each tree component has exactly one free slot.

Two tables of m slots, n=alpha*2m items, each item an edge between its two
candidate slots (bipartite random graph, mean degree 2*alpha, threshold
alpha=0.5). Globally 1-alpha of slots are free, but a tree component with
s vertices and s-1 edges has exactly one free vertex, so the eviction
chain length is the distance (following occupants' alternate slots) to
that unique free slot. Alternative mechanism: linear probing at the same
load (unsuccessful probe mean 0.5*(1+1/(1-alpha)^2)). Robustness:
alpha=0.49.
"""
import argparse
import math
import random
import statistics


def components(edges, nverts):
    """Return list of (size, edge_count) per component via DSU."""
    parent = list(range(nverts))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    sizes, ecounts = {}, {}
    for x in range(nverts):
        r = find(x)
        sizes[r] = sizes.get(r, 0) + 1
    for u, _ in edges:
        r = find(u)
        ecounts[r] = ecounts.get(r, 0) + 1
    return [(s, ecounts.get(r, 0)) for r, s in sizes.items()]


def insert_all(edges, nverts):
    """Sequential cuckoo insertion, shorter of the two eviction chains.

    Returns (chains, failures): chains[i] = displacements for item i
    (-1 if insertion failed)."""
    occupant = [-1] * nverts  # vertex -> edge index occupying it
    chains, failures = [], 0
    for i, (u, v) in enumerate(edges):
        best = None
        for start in (u, v):
            path, seen, x = [start], {start}, start
            while occupant[x] != -1:
                e = edges[occupant[x]]
                x = e[1] if e[0] == x else e[0]
                if x in seen:
                    path = None
                    break
                seen.add(x)
                path.append(x)
            if path is not None and (best is None or len(path) < len(best)):
                best = path
        if best is None:
            chains.append(-1)
            failures += 1
            continue
        for j in range(len(best) - 1, 0, -1):
            occupant[best[j]] = occupant[best[j - 1]]
        occupant[best[0]] = i
        chains.append(len(best) - 1)
    return chains, failures


def trial(alpha, m, rng):
    nverts, n = 2 * m, round(alpha * 2 * m)
    edges = [(rng.randrange(m), m + rng.randrange(m)) for _ in range(n)]
    comps = components(edges, nverts)
    vw_mean = sum(s * s for s, _ in comps) / nverts
    largest = max(s for s, _ in comps)
    excess = [(s, e) for s, e in comps if e > s]
    excess_items = sum(e for _, e in excess)
    chains, failures = insert_all(edges, nverts)
    tail = [c for c in chains[int(0.9 * n):] if c >= 0]
    return dict(vw_mean=vw_mean, largest=largest, fail=bool(excess),
                excess_frac=excess_items / n, seq_fail=failures,
                tail=tail)


def linear_probing(alpha, nverts, reps, rng):
    n = round(alpha * nverts)
    means = []
    for _ in range(reps):
        table = [False] * nverts
        for _ in range(n):
            x = rng.randrange(nverts)
            while table[x]:
                x = (x + 1) % nverts
            table[x] = True
        probes = []
        for _ in range(2000):
            x, k = rng.randrange(nverts), 1
            while table[x]:
                x = (x + 1) % nverts
                k += 1
            probes.append(k)
        means.append(statistics.mean(probes))
    return statistics.mean(means), statistics.pstdev(means) / math.sqrt(reps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    reps = 6 if args.smoke else 120
    m = 2000
    for alpha in (0.30, 0.40, 0.45):
        rng = random.Random(591000 + int(alpha * 100))
        rs = [trial(alpha, m, rng) for _ in range(reps)]
        tail = [c for r in rs for c in r["tail"]]
        tail.sort()
        p_fail = statistics.mean(r["fail"] for r in rs)
        print(f"alpha={alpha} reps={reps} vw_comp_mean="
              f"{statistics.mean(r['vw_mean'] for r in rs):.3f} "
              f"largest_mean={statistics.mean(r['largest'] for r in rs):.1f} "
              f"largest_med={statistics.median(r['largest'] for r in rs):.0f} "
              f"P_fail={p_fail:.3f} (SE {math.sqrt(p_fail*(1-p_fail)/reps):.3f}) "
              f"excess_frac={statistics.mean(r['excess_frac'] for r in rs):.4f} "
              f"seq_fail_mean={statistics.mean(r['seq_fail'] for r in rs):.2f}")
        print(f"  chain tail10%: mean={statistics.mean(tail):.3f} "
              f"median={statistics.median(tail):.0f} "
              f"p99={tail[int(0.99*len(tail))]} max={tail[-1]} "
              f"mean/med={statistics.mean(tail)/max(statistics.median(tail),1):.2f} "
              f"n={len(tail)}")
    # robustness alpha=0.49
    rng = random.Random(591049)
    rs = [trial(0.49, m, rng) for _ in range(4 if args.smoke else 40)]
    tail = [c for r in rs for c in r["tail"]]
    print(f"robust alpha=0.49 reps={len(rs)} vw_comp_mean="
          f"{statistics.mean(r['vw_mean'] for r in rs):.2f} "
          f"P_fail={statistics.mean(r['fail'] for r in rs):.3f} "
          f"chain_mean={statistics.mean(tail):.3f} "
          f"chain_med={statistics.median(tail):.0f}")
    lp_mean, lp_se = linear_probing(0.45, 2 * m, 6 if args.smoke else 60,
                                    random.Random(591777))
    print(f"linear probing load0.45 unsuccessful mean={lp_mean:.3f} "
          f"(SE {lp_se:.3f}, theory {0.5*(1+1/0.55**2):.3f})")


if __name__ == "__main__":
    main()
