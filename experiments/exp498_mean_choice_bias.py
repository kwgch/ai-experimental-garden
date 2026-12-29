#!/usr/bin/env python3
"""exp498 follow-up: does mean-choice bias vanish with sample size?

alpha<2 (infinite variance): sample mean keeps stable-law skew, so
P(mean_A < mean_B) should not return to 0.5. Trimming / median-of-means
may perversely favour the heavy-tailed path.
"""
import math
import random
import statistics


def sample_pareto(rng, alpha, n):
    xm = (alpha - 1.0) / alpha
    inv = -1.0 / alpha
    return [xm * rng.random() ** inv for _ in range(n)]


def sample_erlang10(rng, n):
    return [rng.gammavariate(10, 0.1) for _ in range(n)]


def trimmed_mean(xs, frac=0.01):
    s = sorted(xs)
    cut = int(len(s) * frac)
    return statistics.fmean(s[: len(s) - cut] if cut else s)


def median_of_means(xs, blocks=10):
    m = len(xs) // blocks
    return statistics.median(
        [statistics.fmean(xs[i * m:(i + 1) * m]) for i in range(blocks)])


def main():
    rng = random.Random(498)
    print("== P(sample mean A < sample mean B) by n ==")
    for alpha in (1.5, 2.5):
        for n, trials in ((100, 4000), (1000, 2000), (10000, 600)):
            wins = 0
            med_means = []
            for _ in range(trials):
                ma = statistics.fmean(sample_pareto(rng, alpha, n))
                mb = statistics.fmean(sample_erlang10(rng, n))
                if ma < mb:
                    wins += 1
                med_means.append(ma)
            print(f"alpha={alpha} n={n} trials={trials} P(A wins by mean)={wins/trials:.3f} "
                  f"median(sample mean A)={statistics.median(med_means):.4f} "
                  f"mean(sample mean A)={statistics.fmean(med_means):.4f}")

    print("== robust choosers n=1000 alpha=1.5, 2000 trials ==")
    trials = 2000
    raw = trim = mom = 0
    for _ in range(trials):
        sa = sample_pareto(rng, 1.5, 1000)
        sb = sample_erlang10(rng, 1000)
        if statistics.fmean(sa) < statistics.fmean(sb):
            raw += 1
        if trimmed_mean(sa) < trimmed_mean(sb):
            trim += 1
        if median_of_means(sa) < median_of_means(sb):
            mom += 1
    print(f"P(choose A) raw mean={raw/trials:.3f} trimmed1%={trim/trials:.3f} "
          f"median-of-means={mom/trials:.3f}")
    # true q99: A=7.1814 B=1.8783 ; regret ratio of mean chooser
    p_a = raw / trials
    print(f"mean-chooser true-q99 regret ratio={1 + p_a * (7.1814/1.8783 - 1):.3f} (p_A={p_a:.3f})")


if __name__ == "__main__":
    main()
