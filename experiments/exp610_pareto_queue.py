"""exp610 follow-up: Pareto service in M/G/1 (exp609系).

alpha=2.5: finite variance, E[S^2]=1.8, PK predicts E[Wq]=8.1 at rho=0.9.
alpha=1.5: finite mean, infinite variance; PK mean waiting diverges, so
finite-n mean waiting should grow with n (max service dominates, ~n^(1/3)
heuristic) while the median waiting stays O(1). Mean service normalized
to 1: xm = (alpha-1)/alpha.
"""
import sys

import numpy as np

from exp609_mg1_queue import waits


def pareto_service(rng, n, alpha):
    xm = (alpha - 1) / alpha
    u = rng.random(n)
    return xm * (1 - u) ** (-1 / alpha)


def run(alpha, n, seeds=8, rho=0.9):
    means, meds, maxs = [], [], []
    burn = min(50_000, n // 10)
    for s in range(seeds):
        rng = np.random.default_rng(61000 + 100 * s + int(alpha * 10))
        service = pareto_service(rng, n, alpha)
        inter = rng.exponential(1 / rho, size=n)
        w = waits(service, inter)[burn:]
        means.append(float(w.mean()))
        meds.append(float(np.median(w)))
        maxs.append(float(service.max()))
    return means, meds, maxs


def main():
    smoke = "--smoke" in sys.argv
    scale = 10 if smoke else 1
    for alpha, ns in [(2.5, [200_000]), (1.5, [50_000, 200_000, 800_000])]:
        for n0 in ns:
            n = n0 // scale
            means, meds, maxs = run(alpha, n)
            print(f"alpha{alpha} n={n}: EWq seed_median={np.median(means):.3f} "
                  f"seed_mean={np.mean(means):.3f} seeds={[round(m,1) for m in means]} "
                  f"median_wait={np.median(meds):.3f} "
                  f"max_service_median={np.median(maxs):.1f}", flush=True)


if __name__ == "__main__":
    main()
