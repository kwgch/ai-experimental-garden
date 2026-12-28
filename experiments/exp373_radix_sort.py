"""exp373: radix sort digit width, LSD touches vs MSD adaptivity.

LSD touches per pass = 2n + B (count n, scatter n, prefix B), digit width b,
passes=ceil(32/b). Centre checks (script-verified before predicting):
n=200000 b=16: 2*(400000+65536)/n=4.655; b=8: 8.005; n=2000 b=8: 8.512,
b=16: 69.536. MSD (8bit/level, stop at singleton bucket) uniform visits/n
= 1+1+(1-exp(-3.052))+(1-exp(-0.0119)) = 2.965; top-16bit-shared cluster
= 1+1+1+0.953 = 3.953. Alternative mechanism: MSD adaptivity.
Robustness: n=2000, exponential-skew keys, early-exit LSD.
"""
import os, random, statistics
from collections import Counter

SCALE = float(os.environ.get("SCALE", "1"))

def lsd(keys, b, early_exit=False):
    a = list(keys); n = len(a); touches = 0; passes = 0
    limit = max(a).bit_length() if (early_exit and a) else 32
    shift = 0; first_stats = None
    while shift < limit:
        width = min(b, 32 - shift); B = 1 << width; mask = B - 1
        cnt = [0] * B
        for k in a:
            cnt[(k >> shift) & mask] += 1
        if first_stats is None:
            first_stats = (sum(1 for c in cnt if c == 0) / B, max(cnt))
        pos = [0] * B; s = 0
        for i in range(B):
            pos[i] = s; s += cnt[i]
        out = [0] * n; prev = None; jump = 0.0; nj = 0
        for k in a:
            d = (k >> shift) & mask; p = pos[d]; out[p] = k; pos[d] = p + 1
            if prev is not None:
                jump += abs(p - prev); nj += 1
            prev = p
        a = out; touches += 2 * n + B; passes += 1; shift += width
    return a, touches, passes, first_stats, (jump / nj / n if nj else 0.0)

def msd_visits(keys):
    """Element visited at level L iff its L-byte prefix bucket has size>1.
    Returns (visits, bucket_array_touches). Equivalent to recursive MSD."""
    n = len(keys); visits = 0; bucket_touches = 0
    for L in range(4):
        shift = 32 - 8 * L
        if L == 0:
            cnt = {0: n}
        else:
            cnt = Counter(k >> shift for k in keys)
        visits += sum(c for c in cnt.values() if c > 1)
        bucket_touches += 256 * sum(1 for c in cnt.values() if c > 1)
    return visits, bucket_touches

def gen(kind, n, rng):
    if kind == "uniform":
        return [rng.getrandbits(32) for _ in range(n)]
    if kind == "cluster":
        return [0xABCD0000 | rng.getrandbits(16) for _ in range(n)]
    if kind == "small":
        return [rng.getrandbits(16) for _ in range(n)]
    if kind == "exponential":
        return [min(int(rng.expovariate(1.0) * (1 << 28)), (1 << 32) - 1)
                for _ in range(n)]
    raise ValueError(kind)

def main():
    n = int(200000 * SCALE) or 2000
    reps = 3
    print(f"n={n} reps={reps}")
    for kind in ("uniform", "cluster", "small", "exponential"):
        for b in ((4, 8, 11, 12, 16) if kind == "uniform" else (8,)):
            touches = []
            for r in range(reps):
                keys = gen(kind, n, random.Random(1000 + r))
                out, t, p, stats, jump = lsd(keys, b)
                assert out == sorted(keys)
                touches.append(t / n)
            print(f"LSD {kind} b={b} touches/n={statistics.mean(touches):.4f} "
                  f"sd={statistics.pstdev(touches):.4f} passes={p} "
                  f"empty_frac={stats[0]:.4f} max_bucket={stats[1]} jump/n={jump:.4f}")
        if kind == "small":
            keys = gen(kind, n, random.Random(1000))
            out, t, p, _, _ = lsd(keys, 8, early_exit=True)
            assert out == sorted(keys)
            print(f"LSD small early-exit b=8 touches/n={t/n:.4f} passes={p}")
        visits = []; bt = []
        for r in range(reps):
            keys = gen(kind, n, random.Random(1000 + r))
            v, bkt = msd_visits(keys)
            visits.append(v / n); bt.append(bkt / n)
        print(f"MSD {kind} visits/n={statistics.mean(visits):.4f} "
              f"sd={statistics.pstdev(visits):.4f} bucket_touches/n={statistics.mean(bt):.2f}")
    n2 = 2000
    for b in (4, 8, 11, 16):
        keys = gen("uniform", n2, random.Random(7))
        out, t, p, _, _ = lsd(keys, b)
        assert out == sorted(keys)
        print(f"LSD uniform n={n2} b={b} touches/n={t/n2:.4f} passes={p}")
    v, bkt = msd_visits(gen("uniform", n2, random.Random(7)))
    print(f"MSD uniform n={n2} visits/n={v/n2:.4f} bucket_touches/n={bkt/n2:.2f}")

if __name__ == "__main__":
    main()
