"""Follow-up to exp665: n-sweep of the connectivity gap and the
minimum-degree-2 lag.

Prediction: P(gap=0) rises toward 1 with n, yet E[gap] grows like
(log n)/4 because the rare surviving size-2 component waits ~n/4 edges.
Minimum degree >= 2 arrives ~(n/2)(log log n) edges after connectivity.
X_conn sd stays at the Gumbel scale pi/sqrt(6), it does not concentrate.
"""
import math
import statistics
import sys

sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp665_er_connectivity_gap import simulate, summarise


def slope(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            / sum((x - mx) ** 2 for x in xs))


def main():
    smoke = "--smoke" in sys.argv
    scale = 20 if smoke else 1
    plan = [(50, 20000), (100, 20000), (200, 20000), (400, 10000), (800, 5000)]
    rows = []
    for n, reps in plan:
        s = summarise(simulate(n, reps // scale, 666 + n))
        rows.append(s)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                       for k, v in s.items()), flush=True)
    print(f"slope_mean_gap_vs_log_n="
          f"{slope([math.log(r['n']) for r in rows], [r['gap_mean'] for r in rows]):.4f}",
          flush=True)
    s = summarise(simulate(200, 20000 // scale, 2666, want_min2=True))
    print("min2 " + " ".join(
        f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
        for k, v in s.items()), flush=True)


if __name__ == "__main__":
    main()
