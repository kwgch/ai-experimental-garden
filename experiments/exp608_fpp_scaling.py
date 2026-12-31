"""exp608 follow-up: finite-size scaling of FPP rescue (exp607 system).

n = 40/80/160, Exp(1) bonds, p in {0, 0.3} coupled zeroing.
Checks: T(0)/n decreasing in n (subadditivity), sd(T(0)) log-log slope
(KPZ 1/3), p=0.3 rescue ratio stability across n.
"""
import math
import statistics
import sys

sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp607_fpp_rescue import run


def main():
    smoke = "--smoke" in sys.argv
    plan = [(16, 10), (24, 8)] if smoke else [(40, 400), (80, 250), (160, 120)]
    print(f"exp608 FPP scaling plan={plan}")
    rows = []
    for n, reps in plan:
        times, steps = run(n, reps, [0.0, 0.3], "exp", seed=608000 + n)
        m0 = statistics.mean(times[0.0])
        sd0 = statistics.pstdev(times[0.0])
        m3 = statistics.mean(times[0.3])
        ratio = m3 / m0
        print(f"n={n} reps={reps}: T0 mean={m0:.4f} median={statistics.median(times[0.0]):.4f} "
              f"T0/n={m0 / n:.4f} sd0={sd0:.4f} steps0={statistics.mean(steps[0.0]):.1f} "
              f"T03 mean={m3:.4f} ratio={ratio:.4f} steps03={statistics.mean(steps[0.3]):.1f}")
        rows.append((n, m0 / n, sd0, ratio))
    if len(rows) >= 2:
        xs = [math.log(r[0]) for r in rows]
        ys = [math.log(r[2]) for r in rows]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        print(f"sd log-log slope={slope:.4f}")
        print(f"T0/n first={rows[0][1]:.4f} last={rows[-1][1]:.4f} "
              f"ratio03 first={rows[0][3]:.4f} last={rows[-1][3]:.4f}")


if __name__ == "__main__":
    main()
