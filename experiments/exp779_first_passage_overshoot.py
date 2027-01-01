"""exp779: first-passage overshoot R = S_T - b, T = first time S >= b.
Step distributions all mean 1: deterministic, exponential, Pareto alpha=1.5,
Gaussian N(1,1). Alternative mechanism: fixed T=100 (no stopping)."""
import math, random, statistics as st

def run(gen, b, reps, rng):
    Rs, Ts = [], []
    for _ in range(reps):
        s, t = 0.0, 0
        while s < b:
            # batch-generate to speed up heavy-tailed cases
            for x in gen(rng, 64):
                s += x; t += 1
                if s >= b:
                    break
        Rs.append(s - b); Ts.append(t)
    return Rs, Ts

def summ(name, Rs, Ts):
    Rs_sorted = sorted(Rs)
    med = Rs_sorted[len(Rs)//2]
    mean = st.fmean(Rs)
    se = st.pstdev(Rs) / math.sqrt(len(Rs))
    print(f"{name}: R mean={mean:.4f} (SE {se:.4f}) median={med:.4f} "
          f"p90={Rs_sorted[int(0.9*len(Rs))]:.3f} max={Rs_sorted[-1]:.1f} "
          f"T mean={st.fmean(Ts):.3f} T median={sorted(Ts)[len(Ts)//2]} "
          f"mean/median={mean/max(med,1e-9):.2f}")
    return mean, med

def main():
    rng = random.Random(779)
    b = 100.0
    # deterministic
    Rs, Ts = run(lambda r, n: [1.0]*n, b, 100, rng)
    summ("det b=100", Rs, Ts)
    # exponential mean 1
    Rs, Ts = run(lambda r, n: [r.expovariate(1.0) for _ in range(n)], b, 60000, rng)
    summ("exp b=100", Rs, Ts)
    # Pareto alpha=1.5, xm=1/3 -> mean 1
    xm = 1/3
    Rs, Ts = run(lambda r, n: [xm * r.paretovariate(1.5) for _ in range(n)], b, 60000, rng)
    summ("pareto1.5 b=100", Rs, Ts)
    # Gaussian N(1,1)
    Rs, Ts = run(lambda r, n: [r.gauss(1.0, 1.0) for _ in range(n)], b, 60000, rng)
    summ("gauss b=100", Rs, Ts)
    # alternative: fixed T=100 exponential sum
    cnt = 0; reps = 60000; sums = []
    for _ in range(reps):
        s = sum(rng.expovariate(1.0) for _ in range(100))
        sums.append(s); cnt += s >= 100
    print(f"fixedT100 exp: P(S>=100)={cnt/reps:.4f} mean={st.fmean(sums):.3f} "
          f"median={sorted(sums)[reps//2]:.3f}")
    # robustness b=1000
    Rs, Ts = run(lambda r, n: [r.expovariate(1.0) for _ in range(n)], 1000.0, 20000, rng)
    summ("exp b=1000", Rs, Ts)
    Rs, Ts = run(lambda r, n: [xm * r.paretovariate(1.5) for _ in range(n)], 1000.0, 20000, rng)
    summ("pareto1.5 b=1000", Rs, Ts)

if __name__ == "__main__":
    main()
