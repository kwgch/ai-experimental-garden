#!/usr/bin/env python3
"""Experiment 018: are disorder axes interchangeable, or algorithm-relative?

Theme 2 (evaluation axes) on a new substrate: permutations.  "How
disordered is this input?" has several candidate axes -- inversion rate,
run rate (descents), mean displacement -- and sorting algorithms each
"see" a different projection of the input (natural mergesort sees runs,
insertion sort sees inversions exactly, first-pivot quicksort sees how
close the input is to sorted *or* reverse-sorted, heapsort is supposed
to be nearly blind to input order).

Population: n=256 permutations from four generating families, 160 each
(40 per parameter level), seed 20261225:
  noise    order by key i + sigma*N(0,1), sigma in {2, 8, 32, 128}
  swaps    k random transpositions,      k in {4, 16, 64, 256}
  block    shuffle inside blocks,        block size in {4, 16, 64, 256}
  reversal r random segment reversals,   r in {1, 4, 16, 64}

Headline quantities are Spearman correlations over the mixed population
and within families.  Noise scale: the whole computation is repeated
with a second seed and the seed-to-seed differences are reported.

Comparison counting, fixed in advance:
  natural mergesort: n-1 comparisons to detect ascending runs, plus
    standard two-way merge comparisons, merging runs pairwise in order.
  quicksort: first-element pivot, Lomuto partition, one comparison per
    non-pivot element per partition.
  heapsort: max-heap, sift-down counts one comparison to pick the larger
    child (when two children exist) and one to compare it with the node.
"""
import json
import math
import random

N = 256
PER_LEVEL = 40
SEED = 20261225
SEED2 = 20261226
FAMILIES = ("noise", "swaps", "block", "reversal")
LEVELS = {
    "noise": (2, 8, 32, 128),
    "swaps": (4, 16, 64, 256),
    "block": (4, 16, 64, 256),
    "reversal": (1, 4, 16, 64),
}


def inversions(p):
    """Count inversions with a Fenwick tree over values 0..len(p)-1."""
    n = len(p)
    bit = [0] * (n + 1)
    inv = 0
    for i, v in enumerate(p):
        # number of previous values <= v
        s, j = 0, v + 1
        while j > 0:
            s += bit[j]
            j -= j & -j
        inv += i - s
        j = v + 1
        while j <= n:
            bit[j] += 1
            j += j & -j
    return inv


def insertion_shifts(p):
    a = list(p)
    shifts = 0
    for i in range(1, len(a)):
        x, j = a[i], i - 1
        while j >= 0 and a[j] > x:
            a[j + 1] = a[j]
            shifts += 1
            j -= 1
        a[j + 1] = x
    return shifts


def natural_mergesort(p):
    """Return (comparisons, sorted list); run detection costs n-1."""
    n = len(p)
    if n <= 1:
        return 0, list(p)
    comparisons = n - 1
    runs, start = [], 0
    for i in range(1, n):
        if p[i] < p[i - 1]:
            runs.append(list(p[start:i]))
            start = i
    runs.append(list(p[start:]))
    while len(runs) > 1:
        merged = []
        for i in range(0, len(runs) - 1, 2):
            a, b = runs[i], runs[i + 1]
            out, x, y = [], 0, 0
            while x < len(a) and y < len(b):
                comparisons += 1
                if a[x] <= b[y]:
                    out.append(a[x]); x += 1
                else:
                    out.append(b[y]); y += 1
            out.extend(a[x:]); out.extend(b[y:])
            merged.append(out)
        if len(runs) % 2:
            merged.append(runs[-1])
        runs = merged
    return comparisons, runs[0]


def quicksort_first_pivot(p):
    a = list(p)
    comparisons = 0

    def qs(lo, hi):
        nonlocal comparisons
        if hi - lo < 1:
            return
        pivot = a[lo]
        i = lo
        for j in range(lo + 1, hi + 1):
            comparisons += 1
            if a[j] < pivot:
                i += 1
                a[i], a[j] = a[j], a[i]
        a[lo], a[i] = a[i], a[lo]
        qs(lo, i - 1)
        qs(i + 1, hi)

    qs(0, len(a) - 1)
    return comparisons, a


def heapsort(p):
    a = list(p)
    n = len(a)
    comparisons = 0

    def sift_down(root, end):
        nonlocal comparisons
        while True:
            left = 2 * root + 1
            if left > end:
                return
            child = left
            if left + 1 <= end:
                comparisons += 1
                if a[left + 1] > a[left]:
                    child = left + 1
            comparisons += 1
            if a[child] > a[root]:
                a[child], a[root] = a[root], a[child]
                root = child
            else:
                return

    for start in range(n // 2 - 1, -1, -1):
        sift_down(start, n - 1)
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        sift_down(0, end - 1)
    return comparisons, a


def metrics(p):
    n = len(p)
    inv = inversions(p)
    descents = sum(1 for i in range(1, n) if p[i] < p[i - 1])
    return {
        "inv_rate": inv / (n * (n - 1) / 2),
        "run_rate": (descents + 1) / n,
        "footrule": sum(abs(p[i] - i) for i in range(n)) / n / n,
        "natural": natural_mergesort(p)[0],
        "quicksort": quicksort_first_pivot(p)[0],
        "heapsort": heapsort(p)[0],
    }


def generate(family, level, rng, n=N):
    p = list(range(n))
    if family == "noise":
        keys = [i + level * rng.gauss(0.0, 1.0) for i in range(n)]
        return sorted(range(n), key=lambda i: keys[i])
    if family == "swaps":
        for _ in range(level):
            i, j = rng.randrange(n), rng.randrange(n)
            p[i], p[j] = p[j], p[i]
        return p
    if family == "block":
        for start in range(0, n, level):
            block = p[start:start + level]
            rng.shuffle(block)
            p[start:start + level] = block
        return p
    if family == "reversal":
        for _ in range(level):
            a = rng.randrange(n - 1)
            b = rng.randrange(a + 1, n)
            p[a:b + 1] = reversed(p[a:b + 1])
        return p
    raise ValueError(family)


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(xs, ys):
    rx, ry = ranks(xs), ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx)
                    * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def collect(seed):
    rng = random.Random(seed)
    rows = []
    for family in FAMILIES:
        for level in LEVELS[family]:
            for _ in range(PER_LEVEL):
                row = metrics(generate(family, level, rng))
                row["family"] = family
                row["level"] = level
                rows.append(row)
    return rows


def headline(rows):
    def col(name, subset=rows):
        return [r[name] for r in subset]

    rev = [r for r in rows if r["family"] == "reversal"]
    out = {
        "q1_inv_run_mixed": spearman(col("inv_rate"), col("run_rate")),
        "q2_inv_run_reversal": spearman(col("inv_rate", rev),
                                        col("run_rate", rev)),
        "q3_run_natural_mixed": spearman(col("run_rate"), col("natural")),
        "q4_inv_quicksort_mixed": spearman(col("inv_rate"),
                                           col("quicksort")),
        "q5_inv_heapsort_mixed": spearman(col("inv_rate"),
                                          col("heapsort")),
    }
    # Secondary, exploratory: per-family axis agreement and footrule.
    out["inv_run_by_family"] = {
        f: spearman(col("inv_rate", [r for r in rows if r["family"] == f]),
                    col("run_rate", [r for r in rows if r["family"] == f]))
        for f in FAMILIES
    }
    out["inv_footrule_mixed"] = spearman(col("inv_rate"), col("footrule"))
    out["run_footrule_mixed"] = spearman(col("run_rate"), col("footrule"))
    out["inv_natural_mixed"] = spearman(col("inv_rate"), col("natural"))
    out["run_quicksort_mixed"] = spearman(col("run_rate"),
                                          col("quicksort"))
    out["family_means"] = {
        f: {k: sum(r[k] for r in rows if r["family"] == f)
            / sum(1 for r in rows if r["family"] == f)
            for k in ("inv_rate", "run_rate", "natural", "quicksort",
                      "heapsort")}
        for f in FAMILIES
    }
    return out


def main():
    rows = collect(SEED)
    result = headline(rows)
    result2 = headline(collect(SEED2))
    result["seed2_headline"] = {k: result2[k] for k in result
                                if k.startswith("q")}
    result["seed_diff"] = {k: abs(result[k] - result2[k])
                           for k in result if k.startswith("q")}
    result["n_rows"] = len(rows)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
