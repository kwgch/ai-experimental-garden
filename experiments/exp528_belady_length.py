#!/usr/bin/env python3
"""exp528 follow-up: how does the FIFO Belady anomaly die with trace length?

iid uniform A=6: anomaly rate vs L, mean diff/L -> -1/6, max increase over
many traces, and non-monotonicity across k=2..6 within one trace.
"""
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp527_belady_anomaly import fifo_faults, lru_faults, opt_faults


def main():
    rng = random.Random(528)
    for L, reps in [(12, 20000), (20, 20000), (40, 10000), (60, 4000), (80, 4000)]:
        diffs = []
        for _ in range(reps):
            s = [rng.randrange(6) for _ in range(L)]
            diffs.append(fifo_faults(s, 4) - fifo_faults(s, 3))
        rate = sum(d > 0 for d in diffs) / reps
        print(f"L={L} reps={reps} anomaly_rate={rate:.5f} "
              f"se={(rate * (1 - rate) / reps) ** 0.5:.5f} "
              f"mean_diff={statistics.mean(diffs):.4f} "
              f"mean_diff_per_L={statistics.mean(diffs) / L:.4f} "
              f"median_diff={statistics.median(diffs)} sd={statistics.pstdev(diffs):.3f}")

    # max increase + frames sweep, L=30
    diffs, nonmono, viol = [], 0, 0
    reps = 20000
    for _ in range(reps):
        s = [rng.randrange(6) for _ in range(30)]
        f = [fifo_faults(s, k) for k in range(2, 7)]
        diffs.append(f[2] - f[1])  # k4 - k3
        if any(f[i + 1] > f[i] for i in range(len(f) - 1)):
            nonmono += 1
        lf = [lru_faults(s, k) for k in range(2, 7)]
        of = [opt_faults(s, k) for k in range(2, 7)]
        if any(lf[i + 1] > lf[i] or of[i + 1] > of[i] for i in range(4)):
            viol += 1
    print(f"L30 max_diff={max(diffs)} p_diff_ge2={sum(d >= 2 for d in diffs) / reps:.5f} "
          f"p_diff_ge1={sum(d >= 1 for d in diffs) / reps:.5f} "
          f"nonmono_k2_6_rate={nonmono / reps:.5f} lru_opt_violations={viol} "
          f"mean_diff={statistics.mean(diffs):.4f}")


if __name__ == "__main__":
    main()
