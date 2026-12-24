"""Exp045 (follow-up, Uncertainty 51): stick breaking at large alpha.

Fragment to split chosen w.p. proportional to length**alpha (exp043:
alpha=2, m=10 max mean 0.244; m=30 ratio 0.40). Here alpha=4, 8 and
greedy (alpha=inf: always split the largest). Question: does the max
keep shrinking toward 1/m, and does the m30/m10 ratio approach 1/3?
"""
import random
import statistics

SEED = 20261245
TRIALS = 30000


def one_trial(m, alpha, rng):
    pieces = [1.0]
    while len(pieces) < m:
        if alpha is None:  # greedy: split largest
            i = max(range(len(pieces)), key=lambda j: pieces[j])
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
    return {
        "m": m,
        "alpha": alpha,
        "mean_max": statistics.fmean(vals),
        "se": statistics.pstdev(vals) / trials ** 0.5,
        "p_max_gt_2_over_m": sum(v > 2 / m for v in vals) / trials,
    }


if __name__ == "__main__":
    for m in (10, 30):
        for alpha in (4.0, 8.0, None):
            print(run(m, alpha, seed=SEED + m))
