"""exp780 (follow-up of 779): overshoot vs Pareto alpha, lattice steps,
lognormal sigma=2. All steps mean 1, b=100 unless noted."""
import math, random, statistics as st, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp779_first_passage_overshoot import run, summ

def main():
    rng = random.Random(780)
    b = 100.0
    for alpha in (1.2, 1.5, 1.8, 2.5):
        xm = (alpha - 1) / alpha
        Rs, Ts = run(lambda r, n, a=alpha, x=xm: [x * r.paretovariate(a) for _ in range(n)],
                     b, 40000, rng)
        summ(f"pareto{alpha} b=100", Rs, Ts)
    # lattice {0,2}
    for bb in (100.0, 101.0):
        Rs, Ts = run(lambda r, n: [2.0 if r.random() < 0.5 else 0.0 for _ in range(n)],
                     bb, 20000, rng)
        print(f"lattice02 b={bb}: R values={sorted(set(Rs))} T mean={st.fmean(Ts):.3f}")
    # lattice {0.5,1.5}
    Rs, Ts = run(lambda r, n: [1.5 if r.random() < 0.5 else 0.5 for _ in range(n)],
                 b, 40000, rng)
    from collections import Counter
    c = Counter(round(x, 6) for x in Rs)
    print("lattice05/15 R dist:", {k: round(v/len(Rs), 4) for k, v in sorted(c.items())},
          f"T mean={st.fmean(Ts):.3f}")
    # lognormal sigma=2, mean 1: mu = -sigma^2/2 = -2
    Rs, Ts = run(lambda r, n: [r.lognormvariate(-2.0, 2.0) for _ in range(n)], b, 40000, rng)
    summ("lognormal sigma2 b=100", Rs, Ts)

if __name__ == "__main__":
    main()
