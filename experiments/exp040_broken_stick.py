"""Exp040: broken-stick fragment sizes under four generators, m=10 pieces.

Generators:
  cuts        9 iid uniform cut points (Dirichlet(1,...,1) spacings)
  uniform     10 iid Uniform[0,1], normalized
  exponential 10 iid Exp(1), normalized (same law as cuts: control)
  sequential  repeatedly pick a piece uniformly among current pieces
              and split it at a uniform fraction, 9 splits
Theory anchors: E[max]=H_m/m, E[min]=1/m^2,
P(max>1/2)=m/2^(m-1), inclusion-exclusion CDF of the max.
"""
import math
import random
import statistics


def pieces_cuts(m, rng):
    cuts = sorted(rng.random() for _ in range(m - 1))
    bounds = [0.0] + cuts + [1.0]
    return [bounds[i + 1] - bounds[i] for i in range(m)]


def pieces_uniform(m, rng):
    xs = [rng.random() for _ in range(m)]
    s = sum(xs)
    return [x / s for x in xs]


def pieces_exponential(m, rng):
    xs = [rng.expovariate(1.0) for _ in range(m)]
    s = sum(xs)
    return [x / s for x in xs]


def pieces_sequential(m, rng):
    pieces = [1.0]
    while len(pieces) < m:
        i = rng.randrange(len(pieces))
        p = pieces.pop(i)
        u = rng.random()
        pieces.append(p * u)
        pieces.append(p * (1.0 - u))
    return pieces


GENERATORS = {
    "cuts": pieces_cuts,
    "uniform": pieces_uniform,
    "exponential": pieces_exponential,
    "sequential": pieces_sequential,
}


def max_cdf_cuts(m, x):
    """P(all spacings <= x) by inclusion-exclusion."""
    total = 0.0
    for k in range(m + 1):
        rest = 1.0 - k * x
        if rest <= 0:
            break
        total += (-1) ** k * math.comb(m, k) * rest ** (m - 1)
    return total


def run(name, m, trials, seed):
    rng = random.Random(seed)
    gen = GENERATORS[name]
    maxs, mins = [], []
    for _ in range(trials):
        ps = gen(m, rng)
        maxs.append(max(ps))
        mins.append(min(ps))
    mean_max = statistics.mean(maxs)
    return {
        "mean_max": mean_max,
        "se_max": statistics.pstdev(maxs) / math.sqrt(trials),
        "sd_max": statistics.pstdev(maxs),
        "median_max": statistics.median(maxs),
        "p_max_gt_half": sum(1 for v in maxs if v > 0.5) / trials,
        "mean_min": statistics.mean(mins),
        "se_min": statistics.pstdev(mins) / math.sqrt(trials),
    }


def main():
    m, trials = 10, 200000
    print(f"theory E[max]={sum(1/k for k in range(1, m+1))/m:.5f} "
          f"E[min]={1/m**2:.5f} P(max>0.5)={m/2**(m-1):.5f} "
          f"CDF(0.27)={max_cdf_cuts(m, 0.27):.4f} "
          f"CDF(0.28)={max_cdf_cuts(m, 0.28):.4f}")
    results = {}
    for i, name in enumerate(GENERATORS):
        r = run(name, m, trials, 4001 + i)
        results[name] = r
        print(name, {k: round(v, 5) for k, v in r.items()})
    # Robustness: different m for cuts vs uniform.
    for m2 in (3, 30):
        for name in ("cuts", "uniform", "sequential"):
            r = run(name, m2, 100000, 4100 + m2)
            theory = sum(1 / k for k in range(1, m2 + 1)) / m2
            print(f"robust m={m2} {name} mean_max={r['mean_max']:.5f} "
                  f"se={r['se_max']:.5f} cuts_theory={theory:.5f} "
                  f"mean_min={r['mean_min']:.5f}")


if __name__ == "__main__":
    main()
