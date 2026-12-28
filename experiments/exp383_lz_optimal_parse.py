#!/usr/bin/env python3
"""exp383: LZ77 optimal parse vs greedy vs lazy.

Text: phrase dictionary, Zipf-sampled phrases. Cost model literal=9 bits,
match=17 bits (variant 25). Window 4096, match length 3..18.
Longest previous match per position via 3-gram chains (cap 256 candidates,
most recent first); DP is optimal w.r.t. those matches.
"""
import os
import random
import statistics

WINDOW = 4096
MINLEN, MAXLEN = 3, 18
LITERAL = 9


def gen_phrase_text(rng, n, dict_size, zipf):
    phrases = []
    for _ in range(dict_size):
        length = rng.randint(4, 12)
        phrases.append(bytes(rng.randrange(16) for _ in range(length)))
    if zipf:
        weights = [1.0 / (i + 1) for i in range(dict_size)]
    else:
        weights = None
    out = bytearray()
    while len(out) < n:
        out += rng.choices(phrases, weights=weights)[0]
    return bytes(out[:n])


def gen_random_text(rng, n, alphabet=64):
    return bytes(rng.randrange(alphabet) for _ in range(n))


def longest_matches(text):
    """L[i] = longest match length (capped MAXLEN) starting at i, source
    start within WINDOW before i; 0 if < MINLEN."""
    n = len(text)
    L = [0] * n
    chains = {}
    for i in range(n):
        if i + MINLEN <= n:
            key = text[i:i + MINLEN]
            best = 0
            cands = chains.get(key, ())
            limit = min(MAXLEN, n - i)
            checked = 0
            for cand in reversed(cands):
                if i - cand > WINDOW:
                    break
                checked += 1
                if checked > 256:
                    break
                # binary search match length in [MINLEN, limit]
                lo, hi = MINLEN, limit
                if text[cand:cand + lo] != text[i:i + lo]:
                    continue
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if text[cand:cand + mid] == text[i:i + mid]:
                        lo = mid
                    else:
                        hi = mid - 1
                if lo > best:
                    best = lo
                    if best >= limit:
                        break
            L[i] = best if best >= MINLEN else 0
            chains.setdefault(key, []).append(i)
    return L


def parse_greedy(L, match_cost):
    i, bits, tokens, mtokens, mlen = 0, 0, 0, 0, 0
    n = len(L)
    while i < n:
        if L[i] >= MINLEN:
            bits += match_cost; tokens += 1; mtokens += 1; mlen += L[i]
            i += L[i]
        else:
            bits += LITERAL; tokens += 1; i += 1
    return bits, tokens, mtokens, mlen


def parse_lazy(L, match_cost):
    i, bits, tokens, mtokens, mlen = 0, 0, 0, 0, 0
    n = len(L)
    while i < n:
        if L[i] >= MINLEN and not (i + 1 < n and L[i + 1] > L[i]):
            bits += match_cost; tokens += 1; mtokens += 1; mlen += L[i]
            i += L[i]
        else:
            bits += LITERAL; tokens += 1; i += 1
    return bits, tokens, mtokens, mlen


def parse_optimal(L, match_cost):
    n = len(L)
    dp = [0] * (n + 1)
    choice = [1] * n  # step length chosen at i (1 = literal)
    for i in range(n - 1, -1, -1):
        best = LITERAL + dp[i + 1]
        step = 1
        maxl = min(L[i], n - i)
        for length in range(MINLEN, maxl + 1):
            cand = match_cost + dp[i + length]
            if cand < best:
                best = cand; step = length
        dp[i] = best
        choice[i] = step
    tokens = mtokens = mlen = 0
    i = 0
    while i < n:
        step = choice[i]
        tokens += 1
        if step >= MINLEN:
            mtokens += 1; mlen += step
        i += step
    return dp[0], tokens, mtokens, mlen


def summarize(name, rows):
    # rows: dicts per text
    def agg(key):
        vals = [r[key] for r in rows]
        mean = statistics.mean(vals)
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        return mean, statistics.median(vals), sd, sd / len(vals) ** 0.5
    print(f"[{name}] reps={len(rows)}")
    for key in rows[0]:
        mean, med, sd, se = agg(key)
        print(f"  {key}: mean={mean:.4f} median={med:.4f} sd={sd:.4f} SE={se:.4f}")


def run_condition(name, texts, match_cost=17):
    rows = []
    for text in texts:
        L = longest_matches(text)
        g = parse_greedy(L, match_cost)
        lz = parse_lazy(L, match_cost)
        op = parse_optimal(L, match_cost)
        gap = g[0] - op[0]
        rows.append({
            "opt_greedy_ratio": op[0] / g[0],
            "lazy_gap_capture": (g[0] - lz[0]) / gap if gap > 0 else 0.0,
            "opt_matchlen_ratio": (op[3] / op[2]) / (g[3] / g[2]) if op[2] and g[2] else 0.0,
            "opt_token_ratio": op[1] / g[1],
            "greedy_bits_per_sym": g[0] / len(text),
            "opt_bits_per_sym": op[0] / len(text),
            "greedy_match_len": g[3] / g[2] if g[2] else 0.0,
            "opt_match_len": op[3] / op[2] if op[2] else 0.0,
        })
    summarize(name, rows)
    return rows


def main():
    scale = float(os.environ.get("SCALE", "1"))
    n = int(20000 * scale)
    reps = max(2, int(16 * scale))
    rng = random.Random(383)
    main_texts = [gen_phrase_text(rng, n, 200, True) for _ in range(reps)]
    run_condition("main dict200 zipf cost17", main_texts, 17)
    run_condition("main dict200 zipf cost25", main_texts, 25)
    low_texts = [gen_phrase_text(rng, n, 2000, False)
                 for _ in range(max(2, reps // 2))]
    run_condition("lowrep dict2000 uniform cost17", low_texts, 17)
    rand_texts = [gen_random_text(rng, n) for _ in range(max(2, reps // 2))]
    run_condition("random iid alphabet64 cost17", rand_texts, 17)


if __name__ == "__main__":
    main()
