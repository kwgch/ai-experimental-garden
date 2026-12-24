"""Exp043 (follow-up, Uncertainty 48): sequential stick breaking where the
fragment to split is chosen with probability proportional to length**alpha.

alpha=0: uniform fragment choice (exp040, max mean 0.488 at m=10).
alpha=1: length-proportional, equivalent to adding uniform cut points
         (Dirichlet(1,...,1), max mean H_m/m = 0.293 at m=10).
Question: how does the max fragment interpolate in alpha, and does
alpha=2 (hunting large fragments harder than Dirichlet) go below 0.293?
Robustness: m=30.
"""
import random
import statistics

SEED = 20261243
TRIALS = 30000


def one_trial(m, alpha, rng):
    pieces = [1.0]
    while len(pieces) < m:
        if alpha == 0:
            i = rng.randrange(len(pieces))
        else:
            weights = [p ** alpha for p in pieces]
            x = rng.random() * sum(weights)
            acc = 0.0
            i = len(pieces) - 1
            for j, w in enumerate(weights):
                acc += w
                if x <= acc:
                    i = j
                    break
        p = pieces.pop(i)
        u = rng.random()
        pieces.append(p * u)
        pieces.append(p * (1.0 - u))
    return max(pieces)


def run(m, alpha, trials=TRIALS, seed=SEED):
    rng = random.Random(seed)
    vals = [one_trial(m, alpha, rng) for _ in range(trials)]
    mean = statistics.fmean(vals)
    sd = statistics.pstdev(vals)
    return {
        "m": m, "alpha": alpha, "mean_max": mean,
        "se": sd / trials ** 0.5,
        "median_max": statistics.median(vals),
        "p_gt_half": sum(v > 0.5 for v in vals) / trials,
    }


def main():
    for alpha in (0.0, 0.5, 1.0, 2.0):
        r = run(10, alpha)
        print({k: (round(v, 4) if isinstance(v, float) else v)
               for k, v in r.items()})
    for alpha in (0.0, 0.5, 1.0, 2.0):
        r = run(30, alpha)
        print({k: (round(v, 4) if isinstance(v, float) else v)
               for k, v in r.items()})
    r = run(10, 0.5, seed=SEED + 1)
    print("alt-seed m=10 alpha=0.5 mean_max/p_gt_half =",
          round(r["mean_max"], 4), round(r["p_gt_half"], 4))


if __name__ == "__main__":
    main()
