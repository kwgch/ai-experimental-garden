"""exp417: BWT+MTF はいつ害になり、いつ順序1模型を超えるか。

iid一様/偏り、Markov持続、シャッフル対照、周期反復、sigma16、stay掃引。
指標: BWT runs/n、MTFゼロ率、MTF順序0エントロピー、H0、順序1条件付きH。
"""
import math
import os
import random
import statistics
from collections import Counter

SCALE = float(os.environ.get("SCALE", "1"))


def suffix_array(s):
    n = len(s)
    sa = list(range(n))
    rank = list(s)
    tmp = [0] * n
    k = 1
    while True:
        sa.sort(key=lambda i: (rank[i], rank[i + k] if i + k < n else -1))
        tmp[sa[0]] = 0
        for j in range(1, n):
            a, b = sa[j - 1], sa[j]
            tmp[b] = tmp[a] + ((rank[a], rank[a + k] if a + k < n else -1)
                               < (rank[b], rank[b + k] if b + k < n else -1))
        rank = tmp[:]
        if rank[sa[-1]] == n - 1:
            break
        k *= 2
    return sa


def bwt(s):
    return [s[i - 1] for i in suffix_array(s)]


def mtf(b, sigma):
    lst = list(range(sigma))
    out = []
    for c in b:
        i = lst.index(c)
        out.append(i)
        lst.pop(i)
        lst.insert(0, c)
    return out


def entropy(counter, total):
    return -sum((v / total) * math.log2(v / total) for v in counter.values())


def metrics(s, sigma):
    n = len(s)
    b = bwt(s)
    runs = 1 + sum(b[i] != b[i - 1] for i in range(1, n))
    m = mtf(b, sigma)
    pairs = Counter(zip(s, s[1:]))
    ctx = Counter(s[:-1])
    h1 = sum(ctx[a] / (n - 1) * entropy(
        {bb: pairs[(a, bb)] for bb in range(sigma) if pairs[(a, bb)]}, ctx[a])
        for a in ctx)
    return dict(runs_n=runs / n,
                mtf0=sum(1 for x in m if x == 0) / n,
                mtf_ent=entropy(Counter(m), n),
                h0=entropy(Counter(s), n), h1=h1)


def markov(n, sigma, stay, rng):
    s = [0]
    for _ in range(n - 1):
        if rng.random() < stay:
            s.append(s[-1])
        else:
            s.append(rng.choice([x for x in range(sigma) if x != s[-1]]))
    return s


def gen(kind, n, rng):
    if kind == "iid4":
        return [rng.randrange(4) for _ in range(n)], 4
    if kind == "skew4":
        return rng.choices(range(4), [0.7, 0.1, 0.1, 0.1], k=n), 4
    if kind == "markov4":
        return markov(n, 4, 0.9, rng), 4
    if kind == "markov4_shuffled":
        s = markov(n, 4, 0.9, rng)
        rng.shuffle(s)
        return s, 4
    if kind == "markov16":
        return markov(n, 16, 0.9, rng), 16
    if kind == "stay05":
        return markov(n, 4, 0.5, rng), 4
    if kind == "stay099":
        return markov(n, 4, 0.99, rng), 4
    if kind == "repeat1000":
        blk = [rng.randrange(4) for _ in range(1000)]
        return (blk * (n // 1000 + 1))[:n], 4
    raise ValueError(kind)


def main():
    n = max(2000, int(100000 * SCALE))
    reps = 4 if SCALE >= 1 else 2
    print(f"n={n} reps={reps}")
    for kind in ["iid4", "skew4", "markov4", "markov4_shuffled", "repeat1000",
                 "markov16", "stay05", "stay099"]:
        rows = []
        for rep in range(reps):
            rng = random.Random(417000 + rep * 131 + len(kind))
            s, sigma = gen(kind, n, rng)
            rows.append(metrics(s, sigma))
        out = {}
        for key in rows[0]:
            vals = [r[key] for r in rows]
            out[key] = (statistics.mean(vals),
                        statistics.pstdev(vals) if reps > 1 else 0.0)
        print(kind, " ".join(f"{k}={v[0]:.4f}(sd{v[1]:.4f})"
                              for k, v in out.items()), flush=True)


if __name__ == "__main__":
    main()
