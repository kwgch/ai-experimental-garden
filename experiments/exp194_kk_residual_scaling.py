#!/usr/bin/env python3
"""exp194 (follow-up, Uncertainty193): KK differencing residual scaling.

exp191 found the Karmarkar-Karp residual at n=36 has median 4.26e-5,
far below the polynomial guess.  Two mechanisms: (a) power law
median ~ n^-alpha with alpha=2.81 (the single-point conversion), giving
median(64)=8.4e-6 and constant local exponent; (b) superpolynomial
-ln median = c (ln n)^2 with c=0.78 from the same point, giving
median(64)=1.3e-6 and local exponent alpha_eff=2c ln n growing with n.
Centre check: the residual distribution is skewed, so mean, median and
their ratio are reported separately; the headline uses the median.
Robustness: Exp(1) inputs, sd-normalised.
"""
import argparse
import heapq
import math
import statistics as st

import numpy as np


def kk_discrepancy(x):
    heap = [-float(v) for v in x]
    heapq.heapify(heap)
    while len(heap) > 1:
        a = -heapq.heappop(heap)
        b = -heapq.heappop(heap)
        heapq.heappush(heap, -(a - b))
    return -heap[0] if heap else 0.0


def greedy_discrepancy(x):
    sums = [0.0, 0.0]
    for v in sorted((float(v) for v in x), reverse=True):
        sums[sums[0] > sums[1]] += v
    return abs(sums[0] - sums[1])


def brute_discrepancy(x):
    x = list(x)
    total = sum(x)
    best = math.inf
    for mask in range(1 << len(x)):
        s = sum(v for i, v in enumerate(x) if mask >> i & 1)
        best = min(best, abs(total - 2.0 * s))
    return best


def run(kind, n, trials, rng):
    kk, greedy = [], []
    for _ in range(trials):
        x = rng.random(n) if kind == "uniform" else rng.exponential(1.0, n)
        kk.append(kk_discrepancy(x))
        greedy.append(greedy_discrepancy(x))
    return kk, greedy


def summarise(name, vals):
    mean, median = st.mean(vals), st.median(vals)
    # median SE via order-statistic density proxy: use log-scale sd/sqrt(N)
    logs = [math.log(v) for v in vals if v > 0]
    log_se = st.stdev(logs) / math.sqrt(len(logs))
    print(f"{name}: trials={len(vals)} mean={mean:.6g} median={median:.6g} "
          f"mean/median={mean/median:.4f} sd={st.stdev(vals):.6g} "
          f"log_median_se~{log_se:.4f} q25={sorted(vals)[len(vals)//4]:.6g} "
          f"q75={sorted(vals)[3*len(vals)//4]:.6g}")
    return mean, median


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    trials = 200 if args.smoke else 8000
    rng = np.random.default_rng(194)

    medians = {}
    for n in (20, 28, 36, 44, 52, 64):
        kk, greedy = run("uniform", n, trials, rng)
        _, medians[n] = summarise(f"KK uniform n={n}", kk)
        if n == 44:
            _, gmed = summarise("greedy uniform n=44", greedy)
            print(f"KK/greedy median ratio n=44 = {medians[44]/gmed:.6g}")
    print(f"median ratio 64/36 = {medians[64]/medians[36]:.6g}")

    def alpha(n1, n2):
        return -(math.log(medians[n2]) - math.log(medians[n1])) / (math.log(n2) - math.log(n1))

    a_low, a_high = alpha(20, 28), alpha(52, 64)
    print(f"alpha_eff 20-28 = {a_low:.4f}; alpha_eff 52-64 = {a_high:.4f}; "
          f"diff = {a_high-a_low:.4f}")
    for n1, n2 in [(20, 28), (28, 36), (36, 44), (44, 52), (52, 64)]:
        print(f"alpha_eff {n1}-{n2} = {alpha(n1, n2):.4f}")

    xs = [(math.log(n)) ** 2 for n in medians]
    ys = [-math.log(medians[n]) for n in medians]
    mx, my = st.mean(xs), st.mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    print(f"regression -ln median vs (ln n)^2: slope c = {slope:.4f}, "
          f"intercept = {my - slope*mx:.4f}")

    kk_exp, _ = run("exp", 36, trials, rng)
    _, med_exp = summarise("KK Exp(1) n=36", kk_exp)
    ratio = (med_exp / 1.0) / (medians[36] / (1.0 / math.sqrt(12.0)))
    print(f"Exp/U sd-normalised median ratio n=36 = {ratio:.4f}")


if __name__ == "__main__":
    main()
