#!/usr/bin/env python3
"""exp503: unseen species -- mass is estimable, count is not.

S=10000 species, probabilities Zipf alpha in {0,0.5,1,1.5} or lognormal
sigma=2 abundances (one fixed population). Sample n=10000.
Estimators: Good-Turing unseen mass f1/n; Chao1 (bias-corrected)
S_obs + f1(f1-1)/(2(f2+1)). Centers pre-derived by analytic sums
E[S_obs]=sum 1-(1-p)^n etc. (see journal 2026-12-30 07:06).
Alternative mechanism: uniform alpha=0, where Chao1 should be exact --
if failure were sample-size driven rather than tail driven, it would
fail there too.
"""
import math
import random
import statistics
from collections import Counter

S = 10000
N = 10000


def zipf_probs(s, alpha):
    w = [(i + 1) ** -alpha for i in range(s)]
    z = sum(w)
    return [x / z for x in w]


def lognormal_probs(s, sigma, seed):
    rng = random.Random(seed)
    w = [math.exp(sigma * rng.gauss(0.0, 1.0)) for _ in range(s)]
    z = sum(w)
    return [x / z for x in w]


def expected_stats(p, n):
    """Analytic expectations under iid sampling from p."""
    sobs = sum(1 - (1 - pi) ** n for pi in p)
    f1 = sum(n * pi * (1 - pi) ** (n - 1) for pi in p)
    f2 = sum(n * (n - 1) / 2 * pi * pi * (1 - pi) ** (n - 2) for pi in p)
    unseen = sum(pi * (1 - pi) ** n for pi in p)
    return sobs, f1, f2, unseen


def chao1(sobs, f1, f2):
    return sobs + f1 * (f1 - 1) / (2 * (f2 + 1))


def sample_stats(p, n, trials, seed):
    rng = random.Random(seed)
    cum = []
    acc = 0.0
    for pi in p:
        acc += pi
        cum.append(acc)
    out = []
    for _ in range(trials):
        counts = Counter(rng.choices(range(len(p)), cum_weights=cum, k=n))
        sobs = len(counts)
        f1 = sum(1 for c in counts.values() if c == 1)
        f2 = sum(1 for c in counts.values() if c == 2)
        out.append((sobs, f1, f2, chao1(sobs, f1, f2)))
    return out


def summarize(label, p, n, trials, seed):
    rows = sample_stats(p, n, trials, seed)
    sobs = [r[0] for r in rows]
    gt = [r[1] / n for r in rows]
    chao = sorted(r[3] for r in rows)
    e_sobs, e_f1, e_f2, unseen = expected_stats(p, n)
    print(f"{label}: trials={trials} n={n}")
    print(f"  S_obs mean={statistics.mean(sobs):.1f} sd={statistics.pstdev(sobs):.1f}"
          f" (analytic {e_sobs:.1f})")
    print(f"  f1 mean={statistics.mean([r[1] for r in rows]):.1f} (analytic {e_f1:.1f})"
          f" f2 mean={statistics.mean([r[2] for r in rows]):.1f} (analytic {e_f2:.1f})")
    print(f"  GT unseen mass mean={statistics.mean(gt):.4f} true={unseen:.4f}"
          f" ratio={statistics.mean(gt) / unseen:.4f}")
    print(f"  Chao1 median={statistics.median(chao):.1f} mean={statistics.mean(chao):.1f}"
          f" q10={chao[len(chao) // 10]:.1f} q90={chao[9 * len(chao) // 10]:.1f}"
          f" median/S={statistics.median(chao) / len(p):.3f}")
    return statistics.median(chao)


def main():
    medians = {}
    for alpha in (0.0, 0.5, 1.0, 1.5):
        medians[alpha] = summarize(f"zipf alpha={alpha}", zipf_probs(S, alpha),
                                   N, 200, seed=5030 + int(alpha * 10))
    print(f"chao median ratio alpha0/alpha1.5 = {medians[0.0] / medians[1.5]:.2f}")
    summarize("lognormal sigma=2", lognormal_probs(S, 2.0, seed=5039), N, 200, seed=5040)


if __name__ == "__main__":
    main()
