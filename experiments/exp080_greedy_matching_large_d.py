"""Exp080 (Uncertainty83): greedy matching uncovered fraction, large degree.

Configuration model, n=20000, d=12..48. Question: does u_d keep decaying
like a power (effective exponent ~0.58 from exp078) or bend toward
(log d)/d, or flatten?
"""
import math, random, statistics

def uncovered_fraction(rng, n, d):
    stubs = [v for v in range(n) for _ in range(d)]
    rng.shuffle(stubs)
    seen = set()
    edges = []
    for i in range(0, len(stubs), 2):
        a, b = stubs[i], stubs[i+1]
        if a == b:
            continue
        if a > b:
            a, b = b, a
        key = a * n + b
        if key in seen:
            continue
        seen.add(key)
        edges.append((a, b))
    rng.shuffle(edges)
    matched = bytearray(n)
    covered = 0
    for a, b in edges:
        if not matched[a] and not matched[b]:
            matched[a] = matched[b] = 1
            covered += 2
    return 1 - covered / n, len(edges) / n

def run(seed=20261225, n=20000, trials=12, ds=(12, 16, 24, 32, 48)):
    rng = random.Random(seed)
    out = {}
    for d in ds:
        vals, dens = [], []
        for _ in range(trials):
            u, dens_i = uncovered_fraction(rng, n, d)
            vals.append(u); dens.append(dens_i)
        out[d] = (statistics.mean(vals),
                  statistics.stdev(vals) / math.sqrt(trials),
                  statistics.mean(dens))
    return out

if __name__ == "__main__":
    for seed, trials in ((20261225, 12), (999, 6)):
        print(f"seed={seed} trials={trials}")
        res = run(seed, trials=trials)
        for d, v in res.items():
            print(f"d={d} uncovered={v[0]:.6f} SE={v[1]:.6f} "
                  f"edges_per_vertex={v[2]:.4f}")
        print("ratio_u48_u12", res[48][0] / res[12][0])
        print("eff_exponent_12_48",
              -math.log(res[48][0] / res[12][0]) / math.log(4))
        ds = (12, 16, 24, 32, 48)
        print("monotone", all(res[a][0] > res[b][0]
                              for a, b in zip(ds, ds[1:])))
