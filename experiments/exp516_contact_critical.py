#!/usr/bin/env python3
"""exp516 (follow-up of 515): bracket lam_c, seed survival, forgetting init."""
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp515_contact_process import ring_edges, trial, summarise  # noqa: E402


def main():
    rng = random.Random(516)
    L = 1000
    edges = ring_edges(L)
    for lam in (1.2, 1.45, 1.65, 1.85, 2.1):
        rows = [trial(L, edges, lam, [100], [True] * L, rng)[0] for _ in range(16)]
        summarise(f"sweep lam={lam}", rows, [100])
    # critical decay slope
    times = [10, 20, 40, 70, 100]
    rows = [trial(L, edges, 1.65, times, [True] * L, rng)[0] for _ in range(24)]
    means = [statistics.mean(r[j] for r in rows) for j in range(len(times))]
    print("critical means", [f"{m:.4f}" for m in means], flush=True)
    xs = [math.log(t) for t in times]
    ys = [math.log(m) for m in means]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    print(f"critical decay slope={slope:.4f}", flush=True)
    # single seed survival
    for lam in (1.0, 2.5):
        surv = 0
        final = []
        for _ in range(200):
            init = [False] * L
            init[L // 2] = True
            rhos, _ = trial(L, edges, lam, [60], init, rng)
            surv += rhos[0] > 0
            final.append(rhos[0])
        print(f"seed lam={lam}: survival={surv}/200={surv/200:.3f} "
              f"mean_rho60={statistics.mean(final):.4f} "
              f"median_rho60={statistics.median(final):.4f}", flush=True)
    # sparse init forgetting
    rows = []
    for _ in range(16):
        init = [rng.random() < 0.01 for _ in range(L)]
        rows.append(trial(L, edges, 2.5, [60], init, rng)[0])
    summarise("sparse0.01 lam=2.5", rows, [60])


if __name__ == "__main__":
    main()
