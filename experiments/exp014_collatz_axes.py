#!/usr/bin/env python3
"""Experiment 014: do Collatz complexity axes agree, and is it just size?

For n = 1..LIMIT compute the exact Collatz trajectory (n -> n/2 if even,
3n+1 if odd, until 1) and three candidate "complexity" measures:
  steps       total steps to reach 1
  peak_ratio  max value on the trajectory / n
  log n       starting size (the latent variable candidate)
Questions (theme 2, evaluation axes, new substrate):
  - Spearman(steps, log2 peak_ratio) overall and inside a narrow size
    layer (n in 10001..20000), where log n barely moves. Experiment 009
    found axis agreement collapsing inside a latent-variable layer;
    here the climb itself generates steps, so it may survive.
  - Spearman(steps, log n): how much size alone predicts.
  - Top-decile overlap between the steps ranking and the peak ranking:
    does overall rank agreement imply agreement in the tail?
Deterministic: no seed noise. Stability is shown by recomputing at
LIMIT=5000 and by an odd/even-n split-half comparison.
"""
import json
import math

LIMIT = 20000


def trajectory_stats(n):
    """Return (steps, peak) for the Collatz trajectory starting at n."""
    steps = 0
    peak = n
    x = n
    while x != 1:
        x = x // 2 if x % 2 == 0 else 3 * x + 1
        steps += 1
        if x > peak:
            peak = x
    return steps, peak


def ranks(values):
    """Average ranks (1-based), ties share the mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = mean_rank
        i = j + 1
    return out


def pearson(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy)


def spearman(xs, ys):
    return pearson(ranks(xs), ranks(ys))


def median(values):
    s = sorted(values)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0


def analyze(limit):
    ns = list(range(1, limit + 1))
    steps, log_peak, log_n = [], [], []
    peak_ratios = []
    for n in ns:
        s, peak = trajectory_stats(n)
        steps.append(s)
        peak_ratios.append(peak / n)
        log_peak.append(math.log2(peak / n))
        log_n.append(math.log(n))

    def top_decile(values):
        k = len(values) // 10
        return set(sorted(range(len(values)),
                          key=lambda i: values[i], reverse=True)[:k])

    top_steps = top_decile(steps)
    top_peak = top_decile(log_peak)
    overlap = len(top_steps & top_peak) / len(top_steps)

    layer = [i for i, n in enumerate(ns) if limit // 2 < n <= limit]
    odd = [i for i, n in enumerate(ns) if n % 2 == 1]
    even = [i for i, n in enumerate(ns) if n % 2 == 0]

    def sub_spearman(idxs, xs, ys):
        return spearman([xs[i] for i in idxs], [ys[i] for i in idxs])

    # Post-hoc descriptive check (not a predicted quantity): the same
    # correlation inside factor-2 size bins, to see whether axis
    # agreement itself depends on scale.
    bins = {}
    lo = 100
    while lo <= limit:
        hi = min(lo * 2, limit + 1)
        idxs = [i for i, n in enumerate(ns) if lo <= n < hi]
        if len(idxs) > 2:
            bins[f"{lo}-{hi - 1}"] = round(
                sub_spearman(idxs, steps, log_peak), 3)
        lo *= 2

    max_steps_i = max(range(len(ns)), key=lambda i: steps[i])
    max_peak_i = max(range(len(ns)), key=lambda i: peak_ratios[i])
    return {
        "limit": limit,
        "spearman_steps_logpeak": spearman(steps, log_peak),
        "spearman_steps_logn": spearman(steps, log_n),
        "spearman_logpeak_logn": spearman(log_peak, log_n),
        "layer_spearman_steps_logpeak": sub_spearman(layer, steps, log_peak),
        "odd_spearman_steps_logpeak": sub_spearman(odd, steps, log_peak),
        "even_spearman_steps_logpeak": sub_spearman(even, steps, log_peak),
        "median_steps": median(steps),
        "mean_steps": sum(steps) / len(steps),
        "frac_peak_over_10n": sum(1 for r in peak_ratios if r > 10) / len(ns),
        "top_decile_overlap": overlap,
        "max_steps": steps[max_steps_i],
        "argmax_steps_n": ns[max_steps_i],
        "max_peak_ratio": peak_ratios[max_peak_i],
        "argmax_peak_n": ns[max_peak_i],
        "factor2_bin_spearman_steps_logpeak": bins,
    }


def main():
    for limit in (5000, LIMIT):
        print(json.dumps(analyze(limit), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
