#!/usr/bin/env python3
"""Experiment 022: is variability fungible between arrivals and service?

Single-server queue, rho = 0.8 (mean interarrival 1.25, mean service 1).
Kingman's approximation makes mean waiting a symmetric function of
ca^2 + cs^2. This experiment swaps variability between the arrival side
and the service side and checks mean wait and p95 wait via the Lindley
recursion W' = max(0, W + S - A).

Conditions (arrival / service):
  MM   exponential / exponential          ca^2=1 cs^2=1
  MD   exponential / deterministic        ca^2=1 cs^2=0
  DM   deterministic / exponential        ca^2=0 cs^2=1
  ML2  exponential / lognormal CV=2       ca^2=1 cs^2=4
  DL2  deterministic / lognormal CV=2     ca^2=0 cs^2=4
  B2D  lognormal CV=2 / deterministic     ca^2=4 cs^2=0
  B2M  lognormal CV=2 / exponential       ca^2=4 cs^2=1

Known answers: M/M/1 mean wait 4.0, p95 = -ln(0.05/0.8)/0.2 ~= 13.86;
M/D/1 mean 2.0; M/L2/1 mean lambda*E[S^2]/(2(1-rho)) = 10.0.
"""
import math
import random

RHO = 0.8
MEAN_INTERARRIVAL = 1.25
MEAN_SERVICE = 1.0
N = 400_000
WARMUP = 20_000
SEEDS = (20261227, 20261228)

CONDITIONS = [
    ("MM", "exp", "exp", 1.0, 1.0),
    ("MD", "exp", "det", 1.0, 0.0),
    ("DM", "det", "exp", 0.0, 1.0),
    ("ML2", "exp", "lognorm2", 1.0, 4.0),
    ("DL2", "det", "lognorm2", 0.0, 4.0),
    ("B2D", "lognorm2", "det", 4.0, 0.0),
    ("B2M", "lognorm2", "exp", 4.0, 1.0),
]


def lognorm_params(mean, cv):
    sigma2 = math.log(1.0 + cv * cv)
    mu = math.log(mean) - sigma2 / 2.0
    return mu, math.sqrt(sigma2)


def draw(kind, rng, mean):
    if kind == "det":
        return mean
    if kind == "exp":
        return rng.expovariate(1.0 / mean)
    if kind == "lognorm2":
        mu, sigma = lognorm_params(mean, 2.0)
        return rng.lognormvariate(mu, sigma)
    raise ValueError(kind)


def waits_from_sequences(interarrivals, services):
    """Lindley recursion on explicit sequences (for known-answer tests)."""
    waits = []
    w = 0.0
    for i, s in enumerate(services):
        waits.append(w)
        if i < len(interarrivals):
            w = max(0.0, w + s - interarrivals[i])
    return waits


def kingman(ca2, cs2):
    return (RHO / (1.0 - RHO)) * (ca2 + cs2) / 2.0 * MEAN_SERVICE


def mm1_mean_wait():
    lam = 1.0 / MEAN_INTERARRIVAL
    mu = 1.0 / MEAN_SERVICE
    return lam / (mu * (mu - lam))


def mm1_p95_wait():
    # P(W > w) = rho * exp(-(mu-lambda) w) for w > 0
    lam = 1.0 / MEAN_INTERARRIVAL
    mu = 1.0 / MEAN_SERVICE
    return -math.log(0.05 / RHO) / (mu - lam)


def simulate(arrival_kind, service_kind, n=N, warmup=WARMUP, seed=SEEDS[0]):
    rng = random.Random(seed)
    w = 0.0
    waits = []
    for i in range(n):
        if i >= warmup:
            waits.append(w)
        s = draw(service_kind, rng, MEAN_SERVICE)
        a = draw(arrival_kind, rng, MEAN_INTERARRIVAL)
        w = w + s - a
        if w < 0.0:
            w = 0.0
    waits.sort()
    m = len(waits)

    def quantile(q):
        return waits[min(m - 1, int(q * m))]

    return {
        "mean": sum(waits) / m,
        "p50": quantile(0.50),
        "p95": quantile(0.95),
        "p99": quantile(0.99),
        "frac_zero": sum(1 for x in waits if x == 0.0) / m,
    }


def main():
    print(f"rho={RHO} N={N} warmup={WARMUP} seeds={SEEDS}")
    print(f"known: MM mean={mm1_mean_wait():.3f} p95={mm1_p95_wait():.3f}; "
          f"MD mean=2.000; ML2 mean=10.000")
    results = {}
    for name, arr, serv, ca2, cs2 in CONDITIONS:
        runs = [simulate(arr, serv, seed=seed) for seed in SEEDS]
        results[name] = runs
        mean_avg = sum(r["mean"] for r in runs) / len(runs)
        p95_avg = sum(r["p95"] for r in runs) / len(runs)
        print(f"{name:4s} ca2={ca2:.0f} cs2={cs2:.0f} kingman={kingman(ca2, cs2):6.2f} "
              f"mean={mean_avg:7.3f} (seeds {runs[0]['mean']:.3f}/{runs[1]['mean']:.3f}) "
              f"p50={sum(r['p50'] for r in runs)/2:6.3f} "
              f"p95={p95_avg:7.3f} (seeds {runs[0]['p95']:.3f}/{runs[1]['p95']:.3f}) "
              f"p99={sum(r['p99'] for r in runs)/2:7.3f} "
              f"frac_zero={sum(r['frac_zero'] for r in runs)/2:.3f}")

    def avg(name, key):
        return sum(r[key] for r in results[name]) / len(results[name])

    print("Q1 mean DM/MD      =", round(avg("DM", "mean") / avg("MD", "mean"), 4),
          " interval [0.60,1.10]")
    print("Q2 mean DL2        =", round(avg("DL2", "mean"), 4),
          " interval [3.5,14]")
    print("Q3 mean B2D        =", round(avg("B2D", "mean"), 4),
          " interval [3.5,16]")
    print("Q4 mean B2D/ML2    =", round(avg("B2D", "mean") / avg("ML2", "mean"), 4),
          " interval [0.30,1.30]")
    print("Q5 p95 DL2/ML2     =", round(avg("DL2", "p95") / avg("ML2", "p95"), 4),
          " interval [0.35,1.05]")
    print("Q6 MD p95/mean     =", round(avg("MD", "p95") / avg("MD", "mean"), 4),
          " interval [2.0,4.8]")
    print("extra mean DL2/ML2 =", round(avg("DL2", "mean") / avg("ML2", "mean"), 4))
    print("extra mean B2M     =", round(avg("B2M", "mean"), 4),
          " kingman", kingman(4.0, 1.0))
    print("extra p95/mean MM  =", round(avg("MM", "p95") / avg("MM", "mean"), 4),
          " ML2", round(avg("ML2", "p95") / avg("ML2", "mean"), 4),
          " DL2", round(avg("DL2", "p95") / avg("DL2", "mean"), 4),
          " B2D", round(avg("B2D", "p95") / avg("B2D", "mean"), 4))


if __name__ == "__main__":
    main()
