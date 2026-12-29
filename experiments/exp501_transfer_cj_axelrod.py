#!/usr/bin/env python3
"""exp501: transfer C x J -- Axelrod cultural dissemination cliff.

Motif C (threshold/cliff, exp152) x J (boundary/small components, exp467)
transferred to Axelrod model: agents on a graph hold F features with q
traits each; an edge with 0 < similarity < F is active, interaction copies
one differing trait with probability similarity/F. Bet: the monoculture
cliff sits near where the initial active-bond fraction 1-(1-1/q)^F crosses
the square-lattice bond percolation threshold 0.5 (q=7.7 for F=5).
"""
import math
import random
import statistics


def grid_edges(L, torus=False):
    edges = []
    for y in range(L):
        for x in range(L):
            u = y * L + x
            if x + 1 < L:
                edges.append((u, u + 1))
            elif torus:
                edges.append((u, y * L))
            if y + 1 < L:
                edges.append((u, u + L))
            elif torus:
                edges.append((u, x))
    return edges


def ring_edges(n):
    return [(i, (i + 1) % n) for i in range(n)]


def complete_edges(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def similarity(a, b):
    return sum(1 for x, y in zip(a, b) if x == y)


# culture vectors encoded as ints, one byte per feature (q <= 255)
_ZERO_BYTES = [((i & 255) == 0) + ((i >> 8) == 0) for i in range(65536)]


def encode(vec):
    code = 0
    for k, t in enumerate(vec):
        code |= t << (8 * k)
    return code


def decode(code, F):
    return [(code >> (8 * k)) & 255 for k in range(F)]


def similarity_int(a, b, F):
    x = a ^ b
    s = 0
    for _ in range((F + 1) // 2):
        s += _ZERO_BYTES[x & 65535]
        x >>= 16
    if F % 2 == 1:
        s -= 1  # padding byte counted as equal
    return s


def run_axelrod(n, edges, F, q, rng, max_copies=3000000):
    """Embedded chain: pick uniform active edge, copy w.p. sim/F.

    Equivalent to the original dynamics up to inactive attempts.
    Culture is returned as list of encoded ints.
    Returns (culture, copies, capped)."""
    culture = []
    for _ in range(n):
        code = 0
        for k in range(F):
            code |= rng.randrange(q) << (8 * k)
        culture.append(code)
    incident = [[] for _ in range(n)]
    for ei, (u, v) in enumerate(edges):
        incident[u].append(ei)
        incident[v].append(ei)
    sim = [similarity_int(culture[u], culture[v], F) for u, v in edges]
    active = [ei for ei, s in enumerate(sim) if 0 < s < F]
    pos = [-1] * len(edges)
    for i, ei in enumerate(active):
        pos[ei] = i
    rand = rng.random
    randrange = rng.randrange
    copies = 0
    while active and copies < max_copies:
        ei = active[int(rand() * len(active))]
        if rand() * F >= sim[ei]:
            continue
        u, v = edges[ei]
        if rand() < 0.5:
            u, v = v, u
        x = culture[u] ^ culture[v]
        diff = [k for k in range(F) if (x >> (8 * k)) & 255]
        k = diff[int(rand() * len(diff))]
        shift = 8 * k
        culture[v] = (culture[v] & ~(255 << shift)) | (culture[u] & (255 << shift))
        copies += 1
        cv = culture[v]
        for ej in incident[v]:
            a, b = edges[ej]
            s = similarity_int(culture[a], culture[b], F)
            sim[ej] = s
            on = 0 < s < F
            if on and pos[ej] < 0:
                pos[ej] = len(active)
                active.append(ej)
            elif not on and pos[ej] >= 0:
                i = pos[ej]
                last = active[-1]
                active[i] = last
                pos[last] = i
                active.pop()
                pos[ej] = -1
    return culture, copies, bool(active)


def regions(culture, edges, F):
    """Connected components of identical culture. Returns list of sizes
    and per-cell region size."""
    n = len(culture)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        if culture[u] == culture[v]:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
    sizes = {}
    for i in range(n):
        r = find(i)
        sizes[r] = sizes.get(r, 0) + 1
    per_cell = [sizes[find(i)] for i in range(n)]
    return sorted(sizes.values(), reverse=True), per_cell


def trial(n, edges, F, q, rng):
    culture, copies, capped = run_axelrod(n, edges, F, q, rng)
    sizes, _ = regions(culture, edges, F)
    return {
        "mono": 1 if len(sizes) == 1 else 0,
        "regions": len(sizes),
        "largest_frac": sizes[0] / n,
        "copies": copies,
        "capped": capped,
    }


def sweep(label, n, edges, F, qs, trials, seed):
    rng = random.Random(seed)
    out = {}
    for q in qs:
        rs = [trial(n, edges, F, q, rng) for _ in range(trials)]
        mono = statistics.mean(r["mono"] for r in rs)
        se = math.sqrt(mono * (1 - mono) / trials) if 0 < mono < 1 else 0.0
        regs = [r["regions"] for r in rs]
        out[q] = {
            "pmono": mono, "se": se,
            "mean_regions": statistics.mean(regs),
            "median_regions": statistics.median(regs),
            "mean_largest": statistics.mean(r["largest_frac"] for r in rs),
            "median_copies": statistics.median(r["copies"] for r in rs),
            "capped": sum(r["capped"] for r in rs),
        }
        o = out[q]
        print(f"{label} F={F} q={q} trials={trials} pmono={mono:.3f} se={se:.3f} "
              f"mean_regions={o['mean_regions']:.2f} median_regions={o['median_regions']} "
              f"mean_largest={o['mean_largest']:.4f} median_copies={o['median_copies']} "
              f"capped={o['capped']}", flush=True)
    return out


def q50(out):
    qs = sorted(out)
    for a, b in zip(qs, qs[1:]):
        pa, pb = out[a]["pmono"], out[b]["pmono"]
        if pa >= 0.5 >= pb and pa > pb:
            return a + (b - a) * (pa - 0.5) / (pa - pb)
    return float("nan")


def main():
    L = 16
    edges = grid_edges(L)
    main_out = sweep("grid16", L * L, edges, 5,
                     [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 20, 30], 40, seed=501)
    print(f"q50_F5={q50(main_out):.3f}")
    torus_out = sweep("torus16", L * L, grid_edges(L, torus=True), 5, [8], 40, seed=502)
    print(f"pmono_open_minus_torus_q8={main_out[8]['pmono'] - torus_out[8]['pmono']:.3f}")
    comp = sweep("complete64", 64, complete_edges(64), 5, [10], 30, seed=503)
    ring = sweep("ring256", 256, ring_edges(256), 5, [3], 40, seed=504)
    f10 = sweep("grid16", L * L, edges, 10, [5, 7, 10, 14, 20, 28], 30, seed=505)
    print(f"q50_F10={q50(f10):.3f} q50_ratio_F10_F5={q50(f10) / q50(main_out):.3f}")
    print(f"complete_q10_pmono={comp[10]['pmono']:.3f} ring_q3_pmono={ring[3]['pmono']:.3f}")
    print(f"regions_mean_median_ratio_q6="
          f"{main_out[6]['mean_regions'] / main_out[6]['median_regions']:.3f}")


if __name__ == "__main__":
    main()
