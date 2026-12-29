"""exp420 追試(Uncertainty419): BWT+MTF残差はゼロラン符号でどこまで縮むか。

exp417のMTF列に符号方式を替えて当てる: MTF順序0エントロピー、
bzip2型ゼロラン(RUNA/RUNB二進桁+非ゼロ値の順序0トークンエントロピー)、
gamma直接、Rice最良k、前記号ゼロ/非ゼロ2文脈条件付きエントロピー。
代替機構: ゼロランでiid偏りの+0.358bit悪化(exp417)が消えてH0以下に戻る。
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


def gamma_len(x):
    return 2 * (x.bit_length() - 1) + 1


def code_lengths(m):
    n = len(m)
    c = Counter(m)
    h0 = -sum(v / n * math.log2(v / n) for v in c.values())
    toks = []
    i = 0
    while i < n:
        if m[i] == 0:
            j = i
            while j < n and m[j] == 0:
                j += 1
            length = j - i + 1
            while length > 1:
                toks.append(0 if length % 2 == 0 else 1)
                length //= 2
            i = j
        else:
            toks.append(m[i] + 1)
            i += 1
    ct = Counter(toks)
    zerorun = -sum(v * math.log2(v / len(toks)) for v in ct.values()) / n
    gamma = sum(gamma_len(v + 1) for v in m) / n
    rice = min(sum((v >> k) + 1 + k for v in m) for k in range(5)) / n
    cond = 0.0
    for prev_zero in (True, False):
        vals = [m[i] for i in range(1, n) if (m[i - 1] == 0) == prev_zero]
        if vals:
            cv = Counter(vals)
            cond += len(vals) * (-sum(v / len(vals) * math.log2(v / len(vals))
                                      for v in cv.values()))
    cond /= n
    return dict(mtf_h0=h0, zerorun=zerorun, gamma=gamma, rice=rice,
                cond2=cond, zero_rate=m.count(0) / n)


def gen(kind, n, seed):
    rng = random.Random(seed)
    if kind == "iid_unif":
        return [rng.randrange(4) for _ in range(n)], 4
    if kind == "iid_bias":
        return rng.choices(range(4), weights=[.7, .1, .1, .1], k=n), 4
    if kind == "periodic":
        block = [rng.randrange(4) for _ in range(1000)]
        return (block * ((n // 1000) + 1))[:n], 4
    sigma = 16 if kind.endswith("s16") else 4
    stay = {"markov05": 0.5, "markov09": 0.9, "markov099": 0.99,
            "markov09_s16": 0.9}[kind]
    s = [rng.randrange(sigma)]
    for _ in range(n - 1):
        if rng.random() < stay:
            s.append(s[-1])
        else:
            s.append(rng.choice([x for x in range(sigma) if x != s[-1]]))
    return s, sigma


def main():
    n = max(5000, int(100000 * SCALE))
    reps = max(1, int(4 * SCALE))
    for kind in ("iid_unif", "iid_bias", "markov09", "periodic",
                 "markov09_s16", "markov099", "markov05"):
        rows = []
        for r in range(reps):
            s, sigma = gen(kind, n, 2000 + r)
            rows.append(code_lengths(mtf(bwt(s), sigma)))
        parts = []
        for k in ("mtf_h0", "zerorun", "gamma", "rice", "cond2", "zero_rate"):
            vals = [row[k] for row in rows]
            sd = statistics.stdev(vals) if reps > 1 else 0.0
            parts.append(f"{k}={statistics.mean(vals):.4f}(sd{sd:.4f})")
        print(f"{kind} n={n} reps={reps} " + " ".join(parts), flush=True)


if __name__ == "__main__":
    main()
