"""exp362 (follow-up Uncertainty361): Sunday / Boyer-Moore vs periodic collapse.

Counts character comparisons to find ALL occurrences.
Sunday (quick search), BM bad-character only, BM full (bad + good suffix),
Horspool and KMP references. Conditions: a^n vs a^19b / a^20, random
sigma2/4 m20, sigma26 m5, robustness m50 a^49b.
"""
import os, random, statistics

SCALE = float(os.environ.get("EXP362_SCALE", "1"))
N = max(2000, int(200000 * SCALE))

def naive_hits(text, pat):
    n, m = len(text), len(pat)
    return [i for i in range(n - m + 1) if text[i:i + m] == pat]

def kmp(text, pat):
    m = len(pat)
    pi = [0] * m
    k = 0
    for i in range(1, m):
        while k > 0 and pat[i] != pat[k]:
            k = pi[k - 1]
        if pat[i] == pat[k]:
            k += 1
        pi[i] = k
    comp, hits, j = 0, [], 0
    for i, ch in enumerate(text):
        while True:
            comp += 1
            if ch == pat[j]:
                j += 1
                break
            if j == 0:
                break
            j = pi[j - 1]
        if j == m:
            hits.append(i - m + 1)
            j = pi[j - 1]
    return comp, hits

def horspool(text, pat):
    n, m = len(text), len(pat)
    shift = {}
    for i in range(m - 1):
        shift[pat[i]] = m - 1 - i
    comp, hits, i = 0, [], 0
    while i <= n - m:
        j = m - 1
        while j >= 0:
            comp += 1
            if text[i + j] != pat[j]:
                break
            j -= 1
        if j < 0:
            hits.append(i)
        i += shift.get(text[i + m - 1], m)
    return comp, hits

def sunday(text, pat):
    n, m = len(text), len(pat)
    shift = {}
    for i in range(m):
        shift[pat[i]] = m - i
    comp, hits, i = 0, [], 0
    while i <= n - m:
        j = 0
        while j < m:
            comp += 1
            if text[i + j] != pat[j]:
                break
            j += 1
        if j == m:
            hits.append(i)
        if i + m >= n:
            break
        i += shift.get(text[i + m], m + 1)
    return comp, hits

def good_suffix_shifts(pat):
    """Strong good-suffix shift table gs[j] for mismatch at j (j=m-1..-1
    where j=-1 means full match). Standard preprocessing."""
    m = len(pat)
    gs = [0] * (m + 1)  # index j+1
    # suffix lengths
    suff = [0] * m
    suff[m - 1] = m
    g = m - 1
    f = 0
    for i in range(m - 2, -1, -1):
        if i > g and suff[i + m - 1 - f] < i - g:
            suff[i] = suff[i + m - 1 - f]
        else:
            if i < g:
                g = i
            f = i
            while g >= 0 and pat[g] == pat[g + m - 1 - f]:
                g -= 1
            suff[i] = f - g
    # case 2: prefix of pattern is suffix
    j = 0
    for i in range(m - 1, -1, -1):
        if suff[i] == i + 1:
            while j < m - 1 - i:
                if gs[j] == 0:
                    gs[j] = m - 1 - i
                j += 1
    # case 1
    for i in range(m - 1):
        gs[m - 1 - suff[i]] = m - 1 - i
    return gs  # gs[j] for mismatch position j in 0..m-1; gs[m] unused

def bm(text, pat, use_good):
    n, m = len(text), len(pat)
    last = {}
    for i, c in enumerate(pat):
        last[c] = i
    gs = good_suffix_shifts(pat) if use_good else None
    # full-match shift = period = m - longest proper border
    pi = [0] * m
    kk = 0
    for i in range(1, m):
        while kk > 0 and pat[i] != pat[kk]:
            kk = pi[kk - 1]
        if pat[i] == pat[kk]:
            kk += 1
        pi[i] = kk
    period = m - pi[-1] if m > 1 else 1
    comp, hits, i = 0, [], 0
    while i <= n - m:
        j = m - 1
        while j >= 0:
            comp += 1
            if text[i + j] != pat[j]:
                break
            j -= 1
        if j < 0:
            hits.append(i)
            # shift by period (good suffix for full match) or 1
            i += period if use_good else 1
        else:
            bad = j - last.get(text[i + j], -1)
            shift = max(1, bad)
            if use_good:
                shift = max(shift, gs[j])
            i += shift
    return comp, hits

def sunday_rev(text, pat):
    """Sunday shift rule but compare from the end (Horspool order)."""
    n, m = len(text), len(pat)
    shift = {}
    for i in range(m):
        shift[pat[i]] = m - i
    comp, hits, i = 0, [], 0
    while i <= n - m:
        j = m - 1
        while j >= 0:
            comp += 1
            if text[i + j] != pat[j]:
                break
            j -= 1
        if j < 0:
            hits.append(i)
        if i + m >= n:
            break
        i += shift.get(text[i + m], m + 1)
    return comp, hits

ALGOS = [("kmp", kmp), ("horspool", horspool), ("sunday", sunday),
         ("sunday_rev", sunday_rev),
         ("bm_bad", lambda t, p: bm(t, p, False)),
         ("bm_full", lambda t, p: bm(t, p, True))]

def run(label, text, pat):
    n = len(text)
    ref = naive_hits(text, pat) if n <= 300000 else None
    out = {}
    for name, fn in ALGOS:
        comp, hits = fn(text, pat)
        assert hits == ref, (label, name, len(hits), len(ref))
        out[name] = comp / n
    print(f"{label}: n={n} m={len(pat)} hits={len(ref)} " +
          " ".join(f"{k}/n={v:.4f}" for k, v in out.items()), flush=True)
    return out

def main():
    text = [0] * N
    run("periodic a^n vs a^19b", text, [0] * 19 + [1])
    run("periodic a^n vs a^20", text, [0] * 20)
    run("periodic a^n vs a^49b (m50)", text, [0] * 49 + [1])
    run("periodic a^n vs a^50 (m50)", text, [0] * 50)
    # pattern repeated in text: matches everywhere spaced
    text2 = ([0] * 19 + [1]) * (N // 20)
    run("text (a^19b)* vs a^19b", text2, [0] * 19 + [1])
    for sigma, m in [(4, 20), (2, 20), (26, 5)]:
        rows = {name: [] for name, _ in ALGOS}
        for seed in range(3):
            rng = random.Random(362000 + sigma * 100 + m + seed)
            t = [rng.randrange(sigma) for _ in range(N)]
            p = [rng.randrange(sigma) for _ in range(m)]
            r = run(f"random sigma{sigma} m{m} seed{seed}", t, p)
            for k in rows:
                rows[k].append(r[k])
        print(f"random sigma{sigma} m{m} MEAN: " + " ".join(
            f"{k}={statistics.mean(v):.4f}(sd{statistics.pstdev(v):.4f})"
            for k, v in rows.items()), flush=True)
        print(f"random sigma{sigma} m{m} ratios sunday/horspool="
              f"{statistics.mean(rows['sunday'])/statistics.mean(rows['horspool']):.4f} "
              f"bm_full/horspool={statistics.mean(rows['bm_full'])/statistics.mean(rows['horspool']):.4f}",
              flush=True)

if __name__ == "__main__":
    main()
