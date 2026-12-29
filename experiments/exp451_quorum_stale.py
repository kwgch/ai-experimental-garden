"""exp451: quorum stale probability is set by the intersection combinatorics
C(N-W,R)/C(N,R), not by W+R; exp(-WR/N) is only a small-W,R approximation.
Majority availability flips sign at p_up=0.5 as N grows; rack-correlated
failures fatten the upper tail for high quorums; read repair speed is
nonlinear in R. Alternatives: sum determines stale / product approximation
holds everywhere / majority is a magic cliff / correlation always hurts.
Summaries separate mean/median/max (repair stale fraction is skewed)."""
import math, os, random, statistics
from math import comb

SCALE = float(os.environ.get("SCALE", "1"))

def stale_exact(N, W, R):
    if R > N - W:
        return 0.0
    return comb(N - W, R) / comb(N, R)

def avail_exact(N, W, p):
    return sum(comb(N, k) * p**k * (1 - p)**(N - k) for k in range(W, N + 1))

def summ(label, vals):
    print(f"{label} n={len(vals)} mean={statistics.mean(vals):.4f} "
          f"med={statistics.median(vals):.4f} sd={statistics.pstdev(vals):.4f}",
          flush=True)

def main():
    reps = 20000 if SCALE >= 0.5 else 2000
    # exact + MC stale
    for N, W, R in [(101,1,39),(101,20,20),(101,39,1),(101,2,50),(101,10,10),
                    (101,50,2),(1001,32,32),(1001,100,10),(101,30,30),(101,51,51)]:
        rng = random.Random(45100 + W * 131 + R)
        written = set(range(W))
        hits = 0
        for _ in range(reps):
            read = rng.sample(range(N), R)
            if not any(x in written for x in read):
                hits += 1
        mc = hits / reps
        print(f"stale N{N} W{W} R{R} exact={stale_exact(N,W,R):.6f} mc={mc:.6f} "
              f"se={math.sqrt(max(mc*(1-mc),1e-12)/reps):.6f} "
              f"exp_prod={math.exp(-W*R/N):.4f} indep_lag={(1-W/N)**R:.6f}",
              flush=True)
    # independent lag MC check W20 R20
    rng = random.Random(45199)
    hits = sum(1 for _ in range(reps)
               if not any(rng.random() < 20/101 for _ in range(20)))
    print(f"indep_lag_mc W20 R20 frac={hits/reps:.6f} "
          f"theory={(1-20/101)**20:.6f} fixedW={stale_exact(101,20,20):.6f}",
          flush=True)
    # availability sign flip
    for p in (0.6, 0.4, 0.9):
        for N in (5, 11, 51, 101):
            W = N // 2 + 1
            print(f"avail_majority p{p} N{N} W{W} avail={avail_exact(N,W,p):.6f}",
                  flush=True)
    # rack correlated vs independent, N=90
    for W in (46, 80, 85):
        rng = random.Random(45200 + W)
        rreps = reps
        rack = sum(1 for _ in range(rreps)
                   if sum(10 for _ in range(9) if rng.random() > 0.1) >= W)
        node = sum(1 for _ in range(rreps)
                   if sum(1 for _ in range(90) if rng.random() > 0.1) >= W)
        print(f"rack W{W} rack_avail={rack/rreps:.4f} node_mc={node/rreps:.4f} "
              f"node_exact={avail_exact(90,W,0.9):.4f} mean_alive=81", flush=True)
    # read repair
    for W, R, rounds in [(10,10,20),(10,10,50),(1,10,50),(10,3,50),(10,20,20)]:
        rng = random.Random(45300 + W * 17 + R)
        trials = 2000 if SCALE >= 0.5 else 200
        finals = []
        for _ in range(trials):
            updated = set(range(W))
            for _ in range(rounds):
                read = rng.sample(range(101), R)
                if any(x in updated for x in read):
                    updated.update(read)
            finals.append(1 - len(updated) / 101)
        summ(f"repair W{W} R{R} rounds{rounds} stalefrac", finals)
        print(f"repair W{W} R{R} rounds{rounds} "
              f"p90={sorted(finals)[int(0.9*len(finals))]:.4f} "
              f"frac_zero={sum(1 for x in finals if x==0)/len(finals):.4f}",
              flush=True)

if __name__ == "__main__":
    main()
