"""exp429: FFT畳み込みは演算数364倍減でも丸め誤差が係数bit数に二次で育ち、
分割で戻るか。naive/Karatsuba/sparse対照、signed、外れ値頑健性。

厳密参照は big-int packing (係数を十分広いスロットに詰めて整数乗算)。
中心チェック: max誤差と中央値誤差、丸め失敗率を分離。reps明示。
代替機構: 誤差は最大係数に比例するだけ / 演算数が少ない手法は常時勝つ。
"""
import cmath
import math
import os
import random
import statistics

SCALE = float(os.environ.get("SCALE", "1"))
REPS = 3 if SCALE >= 1 else 2
N_MAIN = 16384 if SCALE >= 1 else 1024
N_SMALL = 4096 if SCALE >= 1 else 512


def fft(a, invert=False):
    n = len(a)
    j = 0
    a = list(a)
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = (2 if invert else -2) * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        for i in range(0, n, length):
            w = 1 + 0j
            for k in range(length // 2):
                u = a[i + k]
                v = a[i + k + length // 2] * w
                a[i + k] = u + v
                a[i + k + length // 2] = u - v
                w *= wlen
        length *= 2
    if invert:
        a = [x / n for x in a]
    return a


def conv_fft(a, b):
    n = 1
    while n < len(a) + len(b) - 1:
        n *= 2
    fa = fft([complex(x, 0) for x in a] + [0j] * (n - len(a)))
    fb = fft([complex(x, 0) for x in b] + [0j] * (n - len(b)))
    fc = fft([x * y for x, y in zip(fa, fb)], invert=True)
    return [x.real for x in fc[:len(a) + len(b) - 1]]


def conv_exact(a, b):
    """big-int packing による厳密畳み込み (非負係数専用)。"""
    assert all(x >= 0 for x in a) and all(x >= 0 for x in b)
    maxc = max(len(a), len(b)) * max(max(a), 1) * max(max(b), 1)
    slot = maxc.bit_length() + 2
    pa = sum(x << (slot * i) for i, x in enumerate(a))
    pb = sum(x << (slot * i) for i, x in enumerate(b))
    p = pa * pb
    mask = (1 << slot) - 1
    return [(p >> (slot * i)) & mask for i in range(len(a) + len(b) - 1)]


def conv_naive(a, b):
    c = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                c[i + j] += x * y
    return c


def err_stats(approx, exact):
    errs = [abs(x - y) for x, y in zip(approx, exact)]
    fail = sum(1 for x, y in zip(approx, exact) if round(x) != y)
    return max(errs), statistics.median(errs), fail / len(errs)


def trial(n, bits, signed=False, reps=REPS, seed=429):
    rng = random.Random(seed + n + bits)
    rows = []
    for _ in range(reps):
        if signed:
            a = [rng.randrange(-(1 << bits), 1 << bits) for _ in range(n)]
            b = [rng.randrange(-(1 << bits), 1 << bits) for _ in range(n)]
            exact = conv_naive(a, b) if n <= 4096 else None
        else:
            a = [rng.randrange(1 << bits) for _ in range(n)]
            b = [rng.randrange(1 << bits) for _ in range(n)]
            exact = conv_exact(a, b)
        rows.append(err_stats(conv_fft(a, b), exact))
    return rows


def split_trial(n, bits, half=9, reps=REPS, seed=999):
    rng = random.Random(seed)
    mask = (1 << half) - 1
    rows = []
    for _ in range(reps):
        a = [rng.randrange(1 << bits) for _ in range(n)]
        b = [rng.randrange(1 << bits) for _ in range(n)]
        a0 = [x & mask for x in a]
        a1 = [x >> half for x in a]
        b0 = [x & mask for x in b]
        b1 = [x >> half for x in b]
        parts = [(conv_fft(a0, b0), 0), (conv_fft(a0, b1), half),
                 (conv_fft(a1, b0), half), (conv_fft(a1, b1), 2 * half)]
        # 各部分畳み込みを先に整数へ丸めてから整数シフトで再結合する。
        # 浮動小数点のまま再結合すると相対誤差がそのまま戻る (スモークで検出)。
        approx = [0] * (2 * n - 1)
        for part, shift in parts:
            for i, v in enumerate(part):
                approx[i] += round(v) << shift
        rows.append(err_stats(approx, conv_exact(a, b)))
    return rows


def outlier_trial(n, reps=REPS):
    rng = random.Random(777)
    base, out = [], []
    for _ in range(reps):
        a = [rng.randrange(1 << 8) for _ in range(n)]
        b = [rng.randrange(1 << 8) for _ in range(n)]
        base.append(err_stats(conv_fft(a, b), conv_exact(a, b)))
        a2 = list(a)
        a2[n // 2] = 1 << 25
        out.append(err_stats(conv_fft(a2, b), conv_exact(a2, b)))
    return base, out


def karatsuba_mults(n):
    # n = 2^k のとき乗算回数 3^k
    k = int(round(math.log2(n)))
    return 3 ** k


def fft_butterflies(n):
    size = 1
    while size < 2 * n - 1:
        size *= 2
    return 3 * (size // 2) * int(round(math.log2(size))), size


def fmt(label, rows):
    mx = [r[0] for r in rows]
    md = [r[1] for r in rows]
    fl = [r[2] for r in rows]
    print(f"{label} reps={len(rows)} maxerr_med={statistics.median(mx):.3e} "
          f"maxerr_max={max(mx):.3e} mederr_med={statistics.median(md):.3e} "
          f"roundfail_med={statistics.median(fl):.4f}", flush=True)
    return statistics.median(mx)


def main():
    n = N_MAIN
    bf, size = fft_butterflies(n)
    print(f"ops n={n} naive_mults={n*n} fft_size={size} "
          f"fft_butterfly_cmults={bf} ratio_naive_fft={n*n/bf:.1f}")
    k = N_SMALL
    bf_k, _ = fft_butterflies(k)
    print(f"ops n={k} karatsuba_mults={karatsuba_mults(k)} "
          f"naive_ratio={k*k/karatsuba_mults(k):.1f} "
          f"karatsuba_over_fft={karatsuba_mults(k)/bf_k:.2f}")
    fmt(f"fft n={n} bits=12", trial(n, 12))
    fmt(f"fft n={n} bits=18", trial(n, 18))
    fmt(f"split9 n={n} bits=18", split_trial(n, 18))
    for bits in (10, 15, 20):
        fmt(f"fft n={N_SMALL} bits={bits}", trial(N_SMALL, bits))
    fmt(f"fft_signed n={N_SMALL} bits=15",
        trial(N_SMALL, 15, signed=True))
    # sparse 交差: 演算数模型
    for d in (0.01, 0.02, 0.05, 0.1, 0.2):
        sparse_ops = (d * n) ** 2
        print(f"sparse n={n} density={d} sparse_mults={sparse_ops:.0f} "
              f"sparse_over_fft={sparse_ops/bf:.2f}")
    print(f"sparse_crossover_density={math.sqrt(bf)/n:.4f}")
    base, out = outlier_trial(N_SMALL)
    mb = fmt(f"outlier_base n={N_SMALL} bits=8", base)
    mo = fmt(f"outlier_one_bits25 n={N_SMALL}", out)
    print(f"outlier_ratio={mo/mb:.1f}")


if __name__ == "__main__":
    main()
