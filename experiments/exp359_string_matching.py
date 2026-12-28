"""exp359: naive vs KMP vs Horspool comparison counts.

Counts character comparisons to find ALL occurrences.
Conditions: random sigma=4/2/26, periodic a^n vs a^19b and a^20, m robustness.
Scale via env EXP359_SCALE (default 1).
"""
import os, random, statistics

SCALE = float(os.environ.get("EXP359_SCALE", "1"))
N = max(2000, int(200000 * SCALE))

def naive(text, pat):
    n, m, comp, hits = len(text), len(pat), 0, []
    for i in range(n - m + 1):
        j = 0
        while j < m:
            comp += 1
            if text[i + j] != pat[j]:
                break
            j += 1
        if j == m:
            hits.append(i)
    return comp, hits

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

ALGOS = [("naive", naive), ("kmp", kmp), ("horspool", horspool)]

def run(label, text, pat):
    n = len(text)
    out = {}
    ref = None
    for name, fn in ALGOS:
        comp, hits = fn(text, pat)
        if ref is None:
            ref = hits
        assert hits == ref, (label, name, len(hits), len(ref))
        out[name] = comp / n
    print(f"{label}: n={n} m={len(pat)} hits={len(ref)} " +
          " ".join(f"{k}/n={v:.4f}" for k, v in out.items()), flush=True)
    return out

def main():
    for sigma, m in [(4, 20), (2, 20), (26, 5), (26, 20), (26, 50)]:
        rows = {name: [] for name, _ in ALGOS}
        for seed in range(3):
            rng = random.Random(359000 + sigma * 100 + m + seed)
            text = [rng.randrange(sigma) for _ in range(N)]
            pat = [rng.randrange(sigma) for _ in range(m)]
            r = run(f"random sigma{sigma} m{m} seed{seed}", text, pat)
            for k in rows:
                rows[k].append(r[k])
        print(f"random sigma{sigma} m{m} MEAN: " + " ".join(
            f"{k}={statistics.mean(v):.4f}(sd{statistics.pstdev(v):.4f})"
            for k, v in rows.items()), flush=True)
    text = [0] * N
    run("periodic a^n vs a^19b", text, [0] * 19 + [1])
    run("periodic a^n vs a^20", text, [0] * 20)
    # robustness: Thue-Morse-like alternating blocks, pattern a^9b a^9b
    text2 = [(i // 10) % 2 for i in range(N)]
    run("blocks10 vs a^9b^2pat", text2, [0] * 9 + [1] + [0] * 9 + [1])

if __name__ == "__main__":
    main()
