"""exp419: Walker alias法はO(1)アクセスでもキャッシュmissで二分探索に負けるか。

Zipf分布からの標本抽出: alias法(列一様+コイン)対CDF二分探索対線形走査。
指標: アクセス/sample、LRUキャッシュmiss/sample(64B行・8B entry=8個/行)、
線形走査期待位置(厳密)、alias構築ペア処理回数。
代替機構: aliasはアクセス数でもmissでも常に勝つ。偏りが強いと二分探索経路が
熱い頭部に集中してmissが消え、aliasの列一様性が局所性を壊して逆転するはず。
"""
import math
import os
import random
import statistics
from collections import OrderedDict

SCALE = float(os.environ.get("SCALE", "1"))


def zipf(m, a):
    w = [(i + 1) ** -a for i in range(m)]
    s = sum(w)
    return [x / s for x in w]


def build_alias(p):
    m = len(p)
    scaled = [x * m for x in p]
    prob = [0.0] * m
    alias = list(range(m))
    small = [i for i in range(m) if scaled[i] < 1]
    large = [i for i in range(m) if scaled[i] >= 1]
    ops = 0
    while small and large:
        s = small.pop()
        l = large.pop()
        ops += 1
        prob[s] = scaled[s]
        alias[s] = l
        scaled[l] -= (1 - scaled[s])
        (small if scaled[l] < 1 else large).append(l)
    for i in small + large:
        prob[i] = 1.0
    return prob, alias, ops


class LRU:
    def __init__(self, cap):
        self.cap = cap
        self.d = OrderedDict()
        self.miss = 0
        self.acc = 0

    def touch(self, line):
        self.acc += 1
        if line in self.d:
            self.d.move_to_end(line)
        else:
            self.miss += 1
            self.d[line] = 1
            if len(self.d) > self.cap:
                self.d.popitem(last=False)


def trial(m, a, n, seed, cache_lines=512):
    rng = random.Random(seed)
    p = zipf(m, a)
    cdf = []
    s = 0.0
    for x in p:
        s += x
        cdf.append(s)
    prob, alias, ops = build_alias(p)
    cache = LRU(cache_lines)
    comps = 0
    for _ in range(n):
        u = rng.random()
        lo, hi = 0, m - 1
        while lo < hi:
            mid = (lo + hi) // 2
            comps += 1
            cache.touch(mid // 8)
            if u < cdf[mid]:
                hi = mid
            else:
                lo = mid + 1
    bin_acc, bin_miss = comps / n, cache.miss / n
    cache = LRU(cache_lines)
    for _ in range(n):
        col = rng.randrange(m)
        cache.touch(col // 8)
        if rng.random() >= prob[col]:
            cache.touch(m // 8 + alias[col] // 8)
    al_acc, al_miss = cache.acc / n, cache.miss / n
    lin = sum((i + 1) * p[i] for i in range(m))
    return dict(bin_acc=bin_acc, bin_miss=bin_miss, al_acc=al_acc,
                al_miss=al_miss, lin=lin, ops_ratio=ops / m)


def run(label, m, a, n, reps, cache_lines=512):
    rows = [trial(m, a, n, 1000 + r, cache_lines) for r in range(reps)]
    def agg(k):
        vals = [r[k] for r in rows]
        return statistics.mean(vals), (statistics.stdev(vals) if reps > 1 else 0.0)
    ba, _ = agg("bin_acc"); bm, bms = agg("bin_miss")
    aa, _ = agg("al_acc"); am, ams = agg("al_miss")
    lin, _ = agg("lin"); ops, _ = agg("ops_ratio")
    print(f"{label} m={m} alpha={a} cache={cache_lines} bin_acc={ba:.2f} "
          f"bin_miss={bm:.4f}(sd{bms:.4f}) alias_acc={aa:.4f} "
          f"alias_miss={am:.4f}(sd{ams:.4f}) lin_exp={lin:.2f} ops/m={ops:.4f}",
          flush=True)


def main():
    reps = max(1, int(4 * SCALE))
    n = max(2000, int(60000 * SCALE))
    for a in (0.0, 1.0, 2.0):
        run("main", 65536, a, n, reps)
    for a in (1.0, 2.0):
        run("big", 1048576, a, max(2000, int(40000 * SCALE)), reps)
    run("robust-cache8192", 65536, 2.0, n, reps, cache_lines=8192)
    run("robust-cache8192", 65536, 0.0, n, reps, cache_lines=8192)
    run("small", 1024, 2.0, n, reps)


if __name__ == "__main__":
    main()
