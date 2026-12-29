"""exp422: alias法の局所性は配置で取り戻せるか、heavy分離で取り戻せるか
(Uncertainty421)。

m=65536 Zipf alpha掃引、LRU 512行(64B行・8B entry)。
変種: alias通常 / alias列ソート(max確率降順に列を並べ替え) /
CDF二分探索 / Eytzinger配置CDF / hybrid(上位K heavyはCDF二分探索、
tailはalias)。
代替機構: 列ソートやEytzinger配置で局所性が回復する。
予測: 列選択が一様なので列ソートは無効、Eytzinger改善も小さい。
効くのはサンプリング分布自体を変えるheavy分離で、効きはheavy質量比例。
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
    while small and large:
        s = small.pop()
        l = large.pop()
        prob[s] = scaled[s]
        alias[s] = l
        scaled[l] -= (1 - scaled[s])
        (small if scaled[l] < 1 else large).append(l)
    for i in small + large:
        prob[i] = 1.0
    return prob, alias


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


def trial(m, a, n, seed, K=512, cache_lines=512):
    rng = random.Random(seed)
    p = zipf(m, a)
    cdf = []
    s = 0.0
    for x in p:
        s += x
        cdf.append(s)
    prob, alias = build_alias(p)
    order = sorted(range(m), key=lambda c: -max(p[c], p[alias[c]]))
    pos = {c: i for i, c in enumerate(order)}

    def alias_run(sorted_cols):
        cache = LRU(cache_lines)
        for _ in range(n):
            col = rng.randrange(m)
            cache.touch((pos[col] if sorted_cols else col) // 8)
            if rng.random() >= prob[col]:
                cache.touch(m // 8 + alias[col] // 8)
        return cache.miss / n, cache.acc / n

    am, aa = alias_run(False)
    sm, _ = alias_run(True)

    ey = [0] * (m + 1)
    it = iter(range(m))
    def build(i):
        if i > m:
            return
        build(2 * i)
        ey[i] = next(it)
        build(2 * i + 1)
    build(1)

    def cdf_run(eytz):
        cache = LRU(cache_lines)
        for _ in range(n):
            u = rng.random()
            if not eytz:
                lo, hi = 0, m - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    cache.touch(mid // 8)
                    if u < cdf[mid]:
                        hi = mid
                    else:
                        lo = mid + 1
            else:
                i = 1
                while i <= m:
                    mid = ey[i]
                    cache.touch(i // 8)
                    i = 2 * i if u < cdf[mid] else 2 * i + 1
        return cache.miss / n, cache.acc / n

    bm, ba = cdf_run(False)
    em, ea = cdf_run(True)

    ph = sum(p[:K])
    tprob, talias = build_alias([x / (1 - ph) for x in p[K:]])
    hcdf = []
    s = 0.0
    for x in p[:K]:
        s += x / ph
        hcdf.append(s)
    cache = LRU(cache_lines)
    for _ in range(n):
        if rng.random() < ph:
            u = rng.random()
            lo, hi = 0, K - 1
            while lo < hi:
                mid = (lo + hi) // 2
                cache.touch(mid // 8)
                if u < hcdf[mid]:
                    hi = mid
                else:
                    lo = mid + 1
        else:
            col = rng.randrange(m - K)
            cache.touch(K // 8 + col // 8)
            if rng.random() >= tprob[col]:
                cache.touch(K // 8 + (m - K) // 8 + talias[col] // 8)
    return dict(ph=ph, alias_miss=am, alias_acc=aa, sorted_miss=sm,
                bin_miss=bm, bin_acc=ba, eytz_miss=em, eytz_acc=ea,
                hybrid_miss=cache.miss / n, hybrid_acc=cache.acc / n)


def run(label, m, a, n, reps, K=512, cache_lines=512):
    rows = [trial(m, a, n, 3000 + r, K, cache_lines) for r in range(reps)]
    def agg(k):
        vals = [r[k] for r in rows]
        return statistics.mean(vals), (statistics.stdev(vals) if reps > 1 else 0.0)
    out = []
    for k in ("alias_miss", "sorted_miss", "bin_miss", "eytz_miss",
              "hybrid_miss"):
        mu, sd = agg(k)
        out.append(f"{k}={mu:.4f}(sd{sd:.4f})")
    print(f"{label} alpha={a} K={K} cache={cache_lines} ph={rows[0]['ph']:.4f} "
          + " ".join(out)
          + f" alias_acc={agg('alias_acc')[0]:.3f} bin_acc={agg('bin_acc')[0]:.2f}"
          + f" eytz_acc={agg('eytz_acc')[0]:.2f} hybrid_acc={agg('hybrid_acc')[0]:.3f}",
          flush=True)


def main():
    reps = max(1, int(4 * SCALE))
    n = max(2000, int(60000 * SCALE))
    for a in (0.5, 1.0, 1.5, 2.0):
        run("main", 65536, a, n, reps)
    run("robust-K4096", 65536, 1.0, n, reps, K=4096)
    run("robust-cache8192", 65536, 1.0, n, reps, cache_lines=8192)


if __name__ == "__main__":
    main()
