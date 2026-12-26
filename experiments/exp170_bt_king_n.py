#!/usr/bin/env python3
"""exp170 follow-up (Uncertainty169): BT king cliff vs n.
Predictions 1032-1036 recorded before running.
Centre check: n players, C(n,3) triples; king fraction mean vs median
over trials reported separately (tail trials pull the mean at large s).
"""
import math, random, statistics, sys

def tournament_stats(adj, n):
    full = (1 << n) - 1
    kings = 0
    for i in range(n):
        reach = adj[i]; m = adj[i]
        while m:
            lsb = m & -m; j = lsb.bit_length() - 1
            reach |= adj[j]; m ^= lsb
        if reach | (1 << i) == full:
            kings += 1
    outdeg = [bin(a).count("1") for a in adj]
    transitive = sum(d * (d - 1) // 2 for d in outdeg)
    total = n * (n - 1) * (n - 2) // 6
    return kings / n, (total - transitive) / total

def run(n, s, trials, rng, dist="normal", label=""):
    king, cyc = [], []
    for _ in range(trials):
        if dist == "normal":
            x = [rng.gauss(0.0, s) for _ in range(n)]
        else:
            h = math.sqrt(3.0) * s
            x = [rng.uniform(-h, h) for _ in range(n)]
        adj = [0] * n
        for i in range(n):
            xi = x[i]
            for j in range(i + 1, n):
                p = 1.0 / (1.0 + math.exp(-(xi - x[j])))
                if rng.random() < p:
                    adj[i] |= 1 << j
                else:
                    adj[j] |= 1 << i
        k, cy = tournament_stats(adj, n)
        king.append(k); cyc.append(cy)
    km = statistics.fmean(king); kse = statistics.pstdev(king) / trials ** 0.5
    ym = statistics.fmean(cyc); yse = statistics.pstdev(cyc) / trials ** 0.5
    print(f"{label}n={n} s={s} dist={dist} trials={trials}: king={km:.4f} SE={kse:.4f} "
          f"median_king={statistics.median(king):.4f} cycle={ym:.4f} SE={yse:.4f}", flush=True)
    return km

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda x: max(2, int(x * scale))
    rng = random.Random(170)
    for s in (1.0, 1.5, 2.0):
        run(51, s, t(300), rng)
    for s in (1.0, 1.5, 2.0):
        run(201, s, t(150), rng)
    run(201, 2.0, t(150), rng, dist="uniform")
    rng2 = random.Random(1170)
    run(201, 1.5, t(60), rng2, label="altseed ")
    run(51, 1.5, t(120), rng2, label="altseed ")

if __name__ == "__main__":
    main()
