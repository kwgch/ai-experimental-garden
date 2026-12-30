"""exp511: iid records -- count is distribution-free (rank), value is not.
Same uniforms: Uniform vs Pareto=1/(1-U) share record positions exactly,
but max median differs hugely and Pareto max mean/median splits.
Alternative mechanism: Gaussian max. Robustness: 100-value discretization (ties).
"""
import math, random, statistics

def records(xs):
    cnt, last, mx = 0, 0, -math.inf
    for i, x in enumerate(xs, 1):
        if x > mx:
            mx, cnt, last = x, cnt + 1, i
    return cnt, last, mx

def main(reps=4000, n=10000, seed=511):
    rng = random.Random(seed)
    counts, lasts, umax, pmax, gmax, dcounts, counts100 = [], [], [], [], [], [], []
    no_late = 0
    for _ in range(reps):
        us = [rng.random() for _ in range(n)]
        c, last, um = records(us)
        cp, lastp, pm = records([1.0 / (1.0 - u) for u in us])
        assert (c, last) == (cp, lastp)  # rank invariance, exact
        counts.append(c); lasts.append(last); umax.append(um); pmax.append(pm)
        if last <= n // 2: no_late += 1
        counts100.append(records(us[:100])[0])
        dcounts.append(records([int(u * 100) for u in us])[0])
        gmax.append(max(rng.gauss(0, 1) for _ in range(n)))
    def q(v, p): return sorted(v)[int(p * len(v))]
    print(f"reps={reps} n={n}")
    print(f"record_count mean={statistics.mean(counts):.4f} sd={statistics.pstdev(counts):.4f} median={statistics.median(counts)}")
    print(f"pareto_record_diff=0 (exact, asserted)")
    print(f"p_no_record_second_half={no_late/reps:.4f}")
    print(f"last_record mean={statistics.mean(lasts):.1f} median={statistics.median(lasts):.1f}")
    print(f"uniform_max median={statistics.median(umax):.6f}")
    print(f"pareto_max median={statistics.median(pmax):.1f} mean={statistics.mean(pmax):.1f} mean/median={statistics.mean(pmax)/statistics.median(pmax):.3f} q90={q(pmax,0.9):.1f} max={max(pmax):.1f}")
    print(f"gauss_max median={statistics.median(gmax):.4f} mean={statistics.mean(gmax):.4f}")
    print(f"discrete100_count mean={statistics.mean(dcounts):.4f} sd={statistics.pstdev(dcounts):.4f}")
    print(f"count_n100 mean={statistics.mean(counts100):.4f} diff_10000_100={statistics.mean(counts)-statistics.mean(counts100):.4f}")

if __name__ == "__main__":
    main()
