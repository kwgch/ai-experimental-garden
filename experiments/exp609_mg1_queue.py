"""exp609: M/G/1 queue -- same utilization, waiting split by service CV.

Pollaczek-Khinchine: E[Wq] = rho (1+CV^2) / (2 (1-rho)), mean service 1.
Alternative mechanism (utilization only) predicts E[Wq]=9 for all CV at
rho=0.9. Lindley recursion via reflected process W = X - cummin(X),
X = cumsum(service - interarrival), vectorized with numpy.
Robustness: rho=0.5 and 0.95, deterministic vs exponential.
"""
import math
import sys

import numpy as np


def waits(service, inter):
    """Waiting times W_n (n>=1) from Lindley recursion, reflected form."""
    x = np.concatenate(([0.0], np.cumsum(service - inter)))
    w = x - np.minimum.accumulate(x)
    return w[:-1]


def lognormal_service(rng, n, cv):
    if cv == 0:
        return np.ones(n)
    s2 = math.log1p(cv * cv)
    return rng.lognormal(mean=-s2 / 2, sigma=math.sqrt(s2), size=n)


def run(rho, cv, n=2_000_000, seeds=4, burn=50_000, base=609):
    means, meds, p0 = [], [], []
    for s in range(seeds):
        rng = np.random.default_rng(base + 1000 * s + int(rho * 100))
        service = lognormal_service(rng, n, cv)
        inter = rng.exponential(1.0 / rho, size=n)
        w = waits(service, inter)[burn:]
        means.append(float(w.mean()))
        meds.append(float(np.median(w)))
        p0.append(float((w == 0).mean()))
    return means, meds, p0


def pk(rho, cv):
    return rho * (1 + cv * cv) / (2 * (1 - rho))


def main():
    smoke = "--smoke" in sys.argv
    n = 200_000 if smoke else 2_000_000
    print(f"n={n} seeds=4 burn=50000")
    res = {}
    for cv in [0, 0.5, 1, 2, 4]:
        # CV=1 as lognormal is not exponential; use exponential separately below
        means, meds, p0 = run(0.9, cv, n=n)
        res[cv] = means
        print(f"rho0.9 CV{cv}: EWq mean={np.mean(means):.3f} seed_sd={np.std(means):.3f} "
              f"seeds={[round(m,2) for m in means]} PK={pk(0.9,cv):.2f} "
              f"median={np.mean(meds):.3f} P(W=0)={np.mean(p0):.4f}", flush=True)
    # exponential service, rho=0.9 (exact M/M/1: EWq=9, median 5.878, P0=0.1)
    means, meds, p0 = [], [], []
    for s in range(4):
        rng = np.random.default_rng(6090 + s)
        w = waits(rng.exponential(1.0, size=n),
                  rng.exponential(1 / 0.9, size=n))[50_000:]
        means.append(float(w.mean())); meds.append(float(np.median(w)))
        p0.append(float((w == 0).mean()))
    print(f"rho0.9 Exp: EWq mean={np.mean(means):.3f} seed_sd={np.std(means):.3f} "
          f"seeds={[round(m,2) for m in means]} median={np.mean(meds):.3f} "
          f"mean/median={np.mean(means)/np.mean(meds):.3f} P(W=0)={np.mean(p0):.4f}",
          flush=True)
    print(f"ratio CV4/det = {np.mean(res[4])/np.mean(res[0]):.3f}")
    for rho in [0.5, 0.95]:
        md, _, _ = run(rho, 0, n=n)
        me, _, _ = [], [], []
        me = []
        for s in range(4):
            rng = np.random.default_rng(6100 + s + int(rho * 100))
            w = waits(rng.exponential(1.0, size=n),
                      rng.exponential(1 / rho, size=n))[50_000:]
            me.append(float(w.mean()))
        print(f"rho{rho}: det EWq={np.mean(md):.3f} (PK {pk(rho,0):.2f}) "
              f"exp EWq={np.mean(me):.3f} seed_sd={np.std(me):.3f} (PK {pk(rho,1):.2f}) "
              f"det/exp={np.mean(md)/np.mean(me):.3f}", flush=True)


if __name__ == "__main__":
    main()
