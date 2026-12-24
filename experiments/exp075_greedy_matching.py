"""Exp075: random-order greedy matching coverage on path / cycle / grid.

Edges are scanned in uniformly random order; an edge is taken iff both
endpoints are still unmatched.  Local-minimum edges alone would cover
2/3 of a path's vertices; recursive blocking (a neighbouring edge is
itself blocked) is the mechanism under test.
"""
import math, random, statistics

def greedy_matching(n_vertices, edges, rng):
    order = list(range(len(edges)))
    rng.shuffle(order)
    used = bytearray(n_vertices)
    taken = 0
    for ei in order:
        a, b = edges[ei]
        if not used[a] and not used[b]:
            used[a] = used[b] = 1
            taken += 1
    return taken

def path_edges(n):
    return [(i, i + 1) for i in range(n - 1)]

def cycle_edges(n):
    return [(i, (i + 1) % n) for i in range(n)]

def grid_edges(w, h):
    edges = []
    for y in range(h):
        for x in range(w):
            if x + 1 < w:
                edges.append((y * w + x, y * w + x + 1))
            if y + 1 < h:
                edges.append((y * w + x, (y + 1) * w + x))
    return edges

def coverage_stats(n_vertices, edges, trials, seed):
    rng = random.Random(seed)
    covs = [2 * greedy_matching(n_vertices, edges, rng) / n_vertices
            for _ in range(trials)]
    mean = statistics.fmean(covs)
    sd = statistics.stdev(covs) if trials > 1 else 0.0
    return mean, sd, sd / math.sqrt(trials)

def main():
    n = 20000
    for name, edges, nv, trials, seed in [
        ("path", path_edges(n), n, 200, 7501),
        ("cycle", cycle_edges(n), n, 200, 7502),
        ("path_seed2", path_edges(n), n, 200, 7599),
        ("grid100x100", grid_edges(100, 100), 10000, 100, 7503),
        ("path_n2000", path_edges(2000), 2000, 400, 7504),
    ]:
        mean, sd, se = coverage_stats(nv, edges, trials, seed)
        print(f"{name} n={nv} trials={trials} coverage={mean:.6f} "
              f"uncovered={1-mean:.6f} sd={sd:.6f} se={se:.6f}")
    print(f"reference 1-exp(-2)={1-math.exp(-2):.6f} local_min_only={2/3:.6f}")

if __name__ == "__main__":
    main()
