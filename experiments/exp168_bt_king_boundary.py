#!/usr/bin/env python3
"""exp168 follow-up (Uncertainty168): BT strength sd vs king fraction.

Predictions 1018-1024 recorded before running.
Centre check: n=101 positions, triples C(101,3)=166650; king fraction
is a mean over players, Condorcet is an all-win product event (tail).
"""
import math, random, statistics, sys
from itertools import combinations

def tournament_stats(adj, n):
    """adj[i] = bitmask of players i beats. Returns king frac, condorcet, cycle frac, max outdeg."""
    full = (1 << n) - 1
    kings = 0
    for i in range(n):
        reach = adj[i]
        m = adj[i]
        while m:
            lsb = m & -m
            j = lsb.bit_length() - 1
            reach |= adj[j]
            m ^= lsb
        if reach | (1 << i) == full:
            kings += 1
    outdeg = [bin(a).count("1") for a in adj]
    condorcet = 1 if max(outdeg) == n - 1 else 0
    # 3-cycles from outdegrees: transitive triples = sum C(outdeg,2)
    transitive = sum(d * (d - 1) // 2 for d in outdeg)
    total = n * (n - 1) * (n - 2) // 6
    cycles = total - transitive
    return kings / n, condorcet, cycles / total, max(outdeg)

def run(s, trials, rng, dist="normal", n=101):
    king, cond, cyc, mx = [], [], [], []
    for _ in range(trials):
        if dist == "normal":
            x = [rng.gauss(0.0, s) for _ in range(n)]
        else:  # uniform, variance matched: half-width sqrt(3)*s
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
        k, c, cy, m = tournament_stats(adj, n)
        king.append(k); cond.append(c); cyc.append(cy); mx.append(m)
    def ms(xs):
        return statistics.fmean(xs), statistics.pstdev(xs) / math.sqrt(len(xs))
    km, kse = ms(king); cm, cse = ms(cond); ym, yse = ms(cyc); mm, mse = ms(mx)
    print(f"s={s} dist={dist} trials={trials}: king={km:.4f} SE={kse:.4f} median_king={statistics.median(king):.4f} "
          f"P(condorcet)={cm:.4f} SE={cse:.4f} cycle={ym:.4f} SE={yse:.4f} max_outdeg={mm:.2f} SE={mse:.2f}", flush=True)
    return km

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    rng = random.Random(16820261226)
    for s in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        run(s, max(20, int(400 * scale)), rng)
    run(2.0, max(20, int(400 * scale)), rng, dist="uniform")
    rng2 = random.Random(999168)
    run(2.0, max(20, int(200 * scale)), rng2)
    run(3.0, max(20, int(200 * scale)), rng2)

if __name__ == "__main__":
    main()
