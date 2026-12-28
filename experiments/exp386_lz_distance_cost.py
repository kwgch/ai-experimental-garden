#!/usr/bin/env python3
"""exp386: LZ optimal parse under distance-dependent match cost.

Follow-up to exp383 (Uncertainty385). Same text generation (phrase dict200,
Zipf). Match cost = 8 + slope*floor(log2(dist)); literal = 9; window 4096;
match length 3..18. Per position we keep the Pareto frontier of candidate
matches (max length per cost bucket) from up to 256 most recent 3-gram
candidates. Greedy = longest match, ties to most recent (as exp383).
Fixed-cost-17 greedy/optimal on the same texts as control.
"""
import math
import os
import random
import statistics

WINDOW = 4096
MINLEN, MAXLEN = 3, 18
LITERAL = 9


def gen_phrase_text(rng, n, dict_size=200):
    phrases = [bytes(rng.randrange(16) for _ in range(rng.randint(4, 12)))
               for _ in range(dict_size)]
    weights = [1.0 / (i + 1) for i in range(dict_size)]
    out = bytearray()
    while len(out) < n:
        out += rng.choices(phrases, weights=weights)[0]
    return bytes(out[:n])


def frontiers(text):
    """Per position: list of (cost_bucket_log2dist, max_len, dist_of_that)
    Pareto-kept, plus longest match (len, dist) for greedy."""
    n = len(text)
    fronts = [None] * n
    longest = [(0, 0)] * n
    chains = {}
    for i in range(n):
        if i + MINLEN <= n:
            key = text[i:i + MINLEN]
            limit = min(MAXLEN, n - i)
            best_len, best_dist = 0, 0
            per_bucket = {}
            checked = 0
            for cand in reversed(chains.get(key, ())):
                dist = i - cand
                if dist > WINDOW:
                    break
                checked += 1
                if checked > 256:
                    break
                lo, hi = MINLEN, limit
                if text[cand:cand + lo] != text[i:i + lo]:
                    continue
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if text[cand:cand + mid] == text[i:i + mid]:
                        lo = mid
                    else:
                        hi = mid - 1
                if lo > best_len:
                    best_len, best_dist = lo, dist
                bucket = dist.bit_length() - 1  # floor(log2 dist)
                if bucket not in per_bucket or lo > per_bucket[bucket][0]:
                    per_bucket[bucket] = (lo, dist)
            if best_len >= MINLEN:
                longest[i] = (best_len, best_dist)
                # Pareto: sort by bucket asc, keep strictly increasing length
                front, cur = [], 0
                for bucket in sorted(per_bucket):
                    length, dist = per_bucket[bucket]
                    if length > cur:
                        front.append((bucket, length, dist))
                        cur = length
                fronts[i] = front
            chains.setdefault(key, []).append(i)
    return fronts, longest


def match_cost(bucket, slope):
    return 8 + slope * bucket


def parse_greedy(longest, slope, fixed=None):
    i, bits, mtok, mlen, logdist = 0, 0, 0, 0, 0.0
    n = len(longest)
    while i < n:
        length, dist = longest[i]
        if length >= MINLEN:
            bits += fixed if fixed else match_cost(dist.bit_length() - 1, slope)
            mtok += 1; mlen += length; logdist += math.log2(dist)
            i += length
        else:
            bits += LITERAL; i += 1
    return bits, mtok, mlen, logdist


def parse_lazy(longest, slope):
    i, bits = 0, 0
    n = len(longest)
    while i < n:
        length, dist = longest[i]
        if length >= MINLEN and not (i + 1 < n and longest[i + 1][0] > length):
            bits += match_cost(dist.bit_length() - 1, slope)
            i += length
        else:
            bits += LITERAL; i += 1
    return bits


def parse_optimal(fronts, slope, fixed=None):
    n = len(fronts)
    dp = [0] * (n + 1)
    choice = [(1, 0)] * n  # (step, dist)
    for i in range(n - 1, -1, -1):
        best, step, dist = LITERAL + dp[i + 1], 1, 0
        if fronts[i]:
            options = [(fixed, max(l for _, l, _ in fronts[i]),
                        fronts[i][-1][2])] if fixed else [
                (match_cost(b, slope), l, d) for b, l, d in fronts[i]]
            for cost, maxlen, d in options:
                for length in range(MINLEN, min(maxlen, n - i) + 1):
                    cand = cost + dp[i + length]
                    if cand < best:
                        best, step, dist = cand, length, d
        dp[i] = best
        choice[i] = (step, dist)
    mtok = mlen = 0
    logdist = 0.0
    i = 0
    while i < n:
        step, dist = choice[i]
        if step >= MINLEN:
            mtok += 1; mlen += step; logdist += math.log2(dist)
        i += step
    return dp[0], mtok, mlen, logdist


def summarize(name, rows):
    print(f"[{name}] reps={len(rows)}")
    for key in rows[0]:
        vals = [r[key] for r in rows]
        mean = statistics.mean(vals)
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        print(f"  {key}: mean={mean:.4f} median={statistics.median(vals):.4f} "
              f"sd={sd:.4f} SE={sd / len(vals) ** 0.5:.4f}")


def main():
    scale = float(os.environ.get("SCALE", "1"))
    n = int(20000 * scale)
    reps = max(2, int(16 * scale))
    rng = random.Random(386)
    texts = [gen_phrase_text(rng, n) for _ in range(reps)]
    data = [frontiers(t) for t in texts]
    for slope, label in [(1, "main slope1"), (2, "robust slope2")]:
        rows = []
        for fronts, longest in data:
            g = parse_greedy(longest, slope)
            lz = parse_lazy(longest, slope)
            op = parse_optimal(fronts, slope)
            gap = g[0] - op[0]
            rows.append({
                "opt_greedy_ratio": op[0] / g[0],
                "lazy_gap_capture": (g[0] - lz) / gap if gap > 0 else 0.0,
                "opt_matchlen_ratio": (op[2] / op[1]) / (g[2] / g[1]),
                "logdist_diff_opt_minus_greedy": op[3] / op[1] - g[3] / g[1],
                "greedy_bits_per_sym": g[0] / n,
                "opt_bits_per_sym": op[0] / n,
                "greedy_match_len": g[2] / g[1],
                "opt_match_len": op[2] / op[1],
                "greedy_mean_log2dist": g[3] / g[1],
                "opt_mean_log2dist": op[3] / op[1],
            })
        summarize(label, rows)
    rows = []
    for fronts, longest in data:
        g_dist = parse_greedy(longest, 1)
        g_fixed = parse_greedy(longest, 1, fixed=17)
        op_fixed = parse_optimal(fronts, 1, fixed=17)
        rows.append({
            "greedy_dist_over_fixed17": g_dist[0] / g_fixed[0],
            "opt_fixed17_over_greedy_fixed17": op_fixed[0] / g_fixed[0],
            "greedy_fixed17_bits_per_sym": g_fixed[0] / n,
        })
    summarize("control fixed17 same texts", rows)


if __name__ == "__main__":
    main()
