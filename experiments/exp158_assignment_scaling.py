"""exp158 (follow-up, Uncertainty158): assignment problem fluctuation scaling.

exp155: optimal total cost mean -> pi^2/6, sd shrank 0.258/0.166/0.113 at
n=30/60/120 (sd*sqrt(n)=1.42/1.28/1.24), max edge mean 0.186/0.111/0.060.
Question: Var ~ c/n (sd ratio 480/240 = 0.707) or Var ~ (log n)/n
(ratio 0.75)? Max edge coefficient vs (log n)/n?
Position count: n^2 cost entries, n chosen edges.
Summaries separated: mean / median / sd / max edge.
"""
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp155_assignment_problem import hungarian  # noqa: E402


def run(label, n, reps, seed, dist):
    totals, maxedges = [], []
    for r in range(reps):
        rng = random.Random(seed + r)
        if dist == "exp":
            cost = [[rng.expovariate(1.0) for _ in range(n)] for _ in range(n)]
        else:
            cost = [[rng.random() for _ in range(n)] for _ in range(n)]
        total, assign = hungarian(cost)
        totals.append(total)
        maxedges.append(max(cost[i][assign[i]] for i in range(n)))
    mean = statistics.mean(totals)
    sd = statistics.stdev(totals) if reps > 1 else 0.0
    se = sd / math.sqrt(reps)
    # SE of sd itself ~ sd/sqrt(2 reps)
    print(f"{label}: n={n} reps={reps} opt_mean={mean:.4f} (SE {se:.4f}) "
          f"median={statistics.median(totals):.4f} sd={sd:.4f} "
          f"(SE~{sd/math.sqrt(2*reps):.4f}) sd*sqrt(n)={sd*math.sqrt(n):.3f} "
          f"maxedge_mean={statistics.mean(maxedges):.4f} "
          f"maxedge_coef={statistics.mean(maxedges)*n/math.log(n):.3f} "
          f"maxedge_max={max(maxedges):.4f}", flush=True)
    return mean, sd


def main():
    smoke = "--smoke" in sys.argv
    print(f"theory pi^2/6={math.pi**2/6:.4f}", flush=True)
    if smoke:
        run("smoke exp", 60, 3, 158001, "exp")
        run("smoke exp", 240, 1, 158101, "exp")
        return
    _, sd240 = run("exp", 240, 100, 158001, "exp")
    _, sd480 = run("exp", 480, 40, 158101, "exp")
    run("exp altseed", 480, 20, 777158, "exp")
    print(f"sd ratio 480/240={sd480/sd240:.4f} "
          f"(1/sqrt(n)型 0.7071, (log n)/n型 "
          f"{math.sqrt((math.log(480)/480)/(math.log(240)/240)):.4f})",
          flush=True)
    run("uniform robustness", 240, 60, 158201, "uniform")


if __name__ == "__main__":
    main()
