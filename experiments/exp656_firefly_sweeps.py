"""exp656 follow-up: eps / N / heterogeneity sweeps for exp655 model."""
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp655_firefly import run_condition


def main():
    smoke = "--smoke" in sys.argv
    reps = 20 if smoke else 200
    med = {}
    for eps in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        r = run_condition(f"eps{eps}", reps=reps, seed=int(eps * 1000),
                          eps=eps)
        if "cycles_median" in r:
            med[eps] = r["cycles_median"]
    if len(med) >= 3:
        xs = [math.log(e) for e in med]
        ys = [math.log(m) for m in med.values()]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        slope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                 / sum((x - mx) ** 2 for x in xs))
        print({"loglog_slope_median_cycles_vs_eps": slope,
               "medians": med}, flush=True)
    for n in (10, 30, 100, 300):
        run_condition(f"N{n}", reps=reps if n < 300 else reps // 2,
                      seed=100 + n, n=n, eps=0.2)
    for delta in (0.0, 0.01, 0.03, 0.1):
        run_condition(f"delta{delta}", reps=reps, seed=200 + int(delta * 1000),
                      eps=0.2, delta=delta)


if __name__ == "__main__":
    main()
