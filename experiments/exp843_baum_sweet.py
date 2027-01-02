#!/usr/bin/env python3
"""exp843: Baum-Sweet sequence gaps, transfer B x J.

b_n = 1 iff the binary expansion of n has no block of consecutive 0s of
odd length (b_0 = 1). Generate {n < 2^k : b_n = 1} exactly with an
automaton DFS (states: start / even zero-run / odd zero-run), then look
at the gap distribution: mean vs median (motif B) and the maximal gap,
conjectured to be set by the forbidden prefix cylinder 101 (motif J).
Alternative mechanism: iid Bernoulli with the same density, whose gaps
are geometric. Robustness: top octave [2^(k-1), 2^k) only.
"""
import math
import statistics


def is_baum_sweet(n):
    """Direct definition check (independent of the generator)."""
    if n == 0:
        return True
    bits = bin(n)[2:]
    run = 0
    for ch in bits:
        if ch == "0":
            run += 1
        else:
            if run % 2 == 1:
                return False
            run = 0
    return run % 2 == 0


def generate(k, exempt_trailing=False):
    """All n < 2^k with no odd-length zero block, via automaton DFS.

    States: 0 = no 1 seen yet, 1 = in even-length zero run after a 1
    (run length 0, 2, 4, ...), 2 = in odd-length zero run.
    A 1 closing an odd zero run is forbidden. Accept states 0 and 1,
    plus 2 when exempt_trailing (trailing zero block not judged).
    """
    out = []
    stack = [(0, 0, 0)]  # value, state, bits placed
    while stack:
        val, state, placed = stack.pop()
        if placed == k:
            if state in (0, 1) or (exempt_trailing and state == 2):
                out.append(val)
            continue
        for bit in (0, 1):
            if state == 0:
                ns = 0 if bit == 0 else 1
            elif state == 1:
                ns = 2 if bit == 0 else 1
            else:  # state 2: odd zero run; a 1 would close an odd block
                if bit == 1:
                    continue
                ns = 1
            stack.append((val * 2 + bit, ns, placed + 1))
    out.sort()
    return out


def gap_stats(values):
    gaps = [b - a for a, b in zip(values, values[1:])]
    gaps_sorted = sorted(gaps)
    m = len(gaps_sorted)

    def quantile(q):
        # nearest-rank
        idx = min(m - 1, max(0, math.ceil(q * m) - 1))
        return gaps_sorted[idx]

    imax = max(range(m), key=lambda i: gaps[i])
    return {
        "count": len(values),
        "first": values[0],
        "last": values[-1],
        "mean_gap": statistics.fmean(gaps),
        "median_gap": statistics.median(gaps),
        "p90_gap": quantile(0.90),
        "p99_gap": quantile(0.99),
        "max_gap": gaps[imax],
        "max_gap_at": (values[imax], values[imax + 1]),
        "gap1_fraction": sum(1 for g in gaps if g == 1) / m,
        "gaps": gaps,
    }


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def main():
    k = 24
    values = generate(k)
    st = gap_stats(values)
    density = st["count"] / 2 ** k
    print(f"k={k} count={st['count']} fib(k+2)={fib(k + 2)} "
          f"density={density:.6f} first={st['first']} last={st['last']}",
          flush=True)
    print(f"mean_gap={st['mean_gap']:.4f} median_gap={st['median_gap']} "
          f"mean/median={st['mean_gap'] / st['median_gap']:.3f} "
          f"p90={st['p90_gap']} p99={st['p99_gap']} "
          f"gap1_fraction={st['gap1_fraction']:.4f}", flush=True)
    print(f"max_gap={st['max_gap']} at={st['max_gap_at']} "
          f"max/mean={st['max_gap'] / st['mean_gap']:.1f} "
          f"2^(k-3)+1={2 ** (k - 3) + 1}", flush=True)
    # iid Bernoulli alternative with the same density: geometric gaps
    iid_median = math.log(2) / density
    iid_mean = 1.0 / density
    iid_max = math.log(st["count"]) / density
    print(f"iid alternative: mean={iid_mean:.2f} median~{iid_median:.2f} "
          f"max~{iid_max:.0f} "
          f"median_ratio_bs/iid={st['median_gap'] / iid_median:.4f}",
          flush=True)
    # robustness: top octave only
    top = [v for v in values if v >= 2 ** (k - 1)]
    tst = gap_stats(top)
    print(f"top octave: count={tst['count']} mean_gap={tst['mean_gap']:.4f} "
          f"median_gap={tst['median_gap']} p90={tst['p90_gap']} "
          f"p99={tst['p99_gap']} max_gap={tst['max_gap']} "
          f"at={tst['max_gap_at']}", flush=True)
    # share of total span carried by the largest 1% of gaps (tail weight)
    gaps_sorted = sorted(st["gaps"], reverse=True)
    top1 = sum(gaps_sorted[: max(1, len(gaps_sorted) // 100)])
    print(f"largest 1% of gaps carry {top1 / sum(st['gaps']):.4f} "
          f"of total span; largest 10 gaps={gaps_sorted[:10]}", flush=True)


if __name__ == "__main__":
    main()
