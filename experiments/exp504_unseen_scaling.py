#!/usr/bin/env python3
"""exp504 (follow-up): unseen-species estimators vs n and S.

Zipf alpha=1. n in {100,1000,10000,100000} at S=10000; S in {1000,100000}
at n=10000. Chao1 bias-corrected, Good-Turing f1/n. Centers from analytic
sums (journal 2026-12-30 07:06): Chao plugin ratio 0.218 at n=1000,
0.983 at n=100000; unseen mass ratio n=100000/1000 = 0.0527.
Mean vs median of Chao1 at n=100 (E[f2]=5.1, small denominator).
"""
import random
import statistics
from collections import Counter


def zipf_probs(s, alpha=1.0):
    w = [(i + 1) ** -alpha for i in range(s)]
    z = sum(w)
    return [x / z for x in w]


def expected_unseen(p, n):
    return sum(pi * (1 - pi) ** n for pi in p)


def chao1(sobs, f1, f2):
    return sobs + f1 * (f1 - 1) / (2 * (f2 + 1))


def run(label, s, n, trials, seed):
    p = zipf_probs(s)
    rng = random.Random(seed)
    cum = []
    acc = 0.0
    for pi in p:
        acc += pi
        cum.append(acc)
    chao, gt, f2zero = [], [], 0
    for _ in range(trials):
        counts = Counter(rng.choices(range(s), cum_weights=cum, k=n))
        sobs = len(counts)
        f1 = sum(1 for c in counts.values() if c == 1)
        f2 = sum(1 for c in counts.values() if c == 2)
        f2zero += f2 == 0
        chao.append(chao1(sobs, f1, f2))
        gt.append(f1 / n)
    unseen = expected_unseen(p, n)
    print(f"{label}: S={s} n={n} trials={trials}")
    print(f"  Chao1 median={statistics.median(chao):.1f} median/S={statistics.median(chao) / s:.3f}"
          f" mean={statistics.mean(chao):.1f} mean/median={statistics.mean(chao) / statistics.median(chao):.3f}"
          f" f2=0 rate={f2zero / trials:.3f}")
    print(f"  GT mean={statistics.mean(gt):.4f} true unseen={unseen:.4f}"
          f" rel sd={statistics.pstdev(gt) / unseen:.4f}")
    return statistics.mean(gt)


def main():
    gt = {}
    gt[100] = run("n-scaling", 10000, 100, 2000, seed=5041)
    gt[1000] = run("n-scaling", 10000, 1000, 400, seed=5042)
    gt[10000] = run("n-scaling", 10000, 10000, 200, seed=5043)
    gt[100000] = run("n-scaling", 10000, 100000, 60, seed=5044)
    print(f"unseen mass ratio GT(n=100000)/GT(n=1000) = {gt[100000] / gt[1000]:.4f}")
    run("S-scaling", 1000, 10000, 400, seed=5045)
    run("S-scaling", 100000, 10000, 100, seed=5046)


if __name__ == "__main__":
    main()
