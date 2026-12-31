#!/usr/bin/env python3
"""exp692 follow-up: finite-W threshold, optimal T(W), Weibull aging,
makespan tail quantiles, periodic-failure resonance."""
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp691_checkpoint import run, TSTAR  # noqa: E402


def quantile(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(q * len(s))))]


def main():
    # finite-W sweep: best T among grid vs no checkpoint
    for W in (30.0, 50.0, 63.0, 80.0, 100.0, 200.0, 500.0, 2000.0):
        reps = 20000 if W <= 500 else 3000
        cands = [math.inf, W / 2, W / 3, 25.0, 35.0, TSTAR, 60.0, 90.0]
        results = []
        for T in cands:
            if math.isfinite(T) and T >= W:
                continue
            res = run(W, T, reps=reps, seed=800 + int(W))
            results.append((res["mean_excess"], T))
        results.sort()
        no = run(W, math.inf, reps=reps, seed=800 + int(W))
        print(f"W={W:.0f} best_T={results[0][1]:.1f} best_mean_excess={results[0][0]:.3f} "
              f"no_ckpt_mean_excess={no['mean_excess']:.3f} "
              f"grid=" + " ".join(f"{T:.0f}:{e:.2f}" for e, T in sorted(results, key=lambda x: x[1])))
    # Weibull shape-2 aging failures
    for T in (15.0, 25.0, 35.0, TSTAR, 60.0, 90.0):
        res = run(20000.0, T, reps=1000, seed=900, kind="weibull2")
        print(f"weibull2 T={T:.1f} mean_over={res['mean_over']:.4f} SE={res['se']:.4f}")
    # tail quantiles at T*, Poisson
    res = run(20000.0, TSTAR, reps=5000, seed=910)
    over = [(x - 20000.0) / 20000.0 for x in res["xs"]]
    print(f"tail T* mean_over={res['mean_over']:.4f} median={res['median_over']:.4f} "
          f"p95={quantile(over, 0.95):.4f} p99={quantile(over, 0.99):.4f} "
          f"p95/mean={quantile(over, 0.95)/res['mean_over']:.2f} "
          f"p99/mean={quantile(over, 0.99)/res['mean_over']:.2f}")
    # periodic resonance: cycle T+C dividing MTBF=1000 (T=24,49,99) vs not
    for T in (24.0, 40.0, TSTAR, 49.0, 50.0, 99.0):
        res = run(20000.0, T, reps=1000, seed=920, kind="periodic")
        print(f"periodic T={T:.1f} cycle={T+1:.1f} mean_over={res['mean_over']:.4f} "
              f"SE={res['se']:.4f} sd_over={res['sd_over']:.4f} median={res['median_over']:.4f}")


if __name__ == "__main__":
    main()
