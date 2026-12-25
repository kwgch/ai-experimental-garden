"""Exp078 (Uncertainty80): random greedy matching uncovered fraction vs degree d."""
import math, random, statistics

def config_edges(rng, n, d):
    stubs = [v for v in range(n) for _ in range(d)]
    rng.shuffle(stubs)
    edges, seen = [], set()
    for a, b in zip(stubs[::2], stubs[1::2]):
        if a == b:
            continue
        e = (a, b) if a < b else (b, a)
        if e in seen:
            continue
        seen.add(e); edges.append(e)
    return edges

def uncovered_fraction(rng, n, d):
    edges = config_edges(rng, n, d)
    rng.shuffle(edges)
    matched = bytearray(n)
    covered = 0
    for a, b in edges:
        if not matched[a] and not matched[b]:
            matched[a] = matched[b] = 1
            covered += 2
    return 1 - covered / n, len(edges) / n  # edges per vertex (~d/2)

def run(seed=20261225, n=20000, trials=30):
    rng = random.Random(seed)
    out = {}
    for d in (3, 4, 6, 8, 12):
        vals, dens = [], []
        for _ in range(trials):
            u, dens_i = uncovered_fraction(rng, n, d)
            vals.append(u); dens.append(dens_i)
        out[d] = (statistics.mean(vals), statistics.stdev(vals)/math.sqrt(trials),
                  statistics.mean(dens))
    return out

if __name__ == "__main__":
    for seed in (20261225, 999):
        print(f"seed={seed}")
        res = run(seed)
        for d, v in res.items():
            print(f"d={d} uncovered={v[0]:.6f} SE={v[1]:.6f} edges_per_vertex={v[2]:.4f}")
        print("ratio_u12_u3", res[12][0]/res[3][0])
        print("monotone", all(res[a][0] > res[b][0] for a, b in zip((3,4,6,8),(4,6,8,12))))
