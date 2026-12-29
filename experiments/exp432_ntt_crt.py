"""exp432 (追試, Uncertainty431): NTT+CRTはFFT丸め誤差(exp429 bits18で181.8)
を厳密0に戻すか — 必要mod数・最悪 bound とランダム実測の分離・演算数・
変換長上限・外れ値頑健性。

代替機構: 1 modで足りる / 最悪 bound を超えたらランダムでも即失敗する。
中心チェック: 係数最大値・平均係数・失敗率を分離。厳密性は bound と
標本係数の直接計算で検証。
"""
import math
import os
import random

SCALE = float(os.environ.get("SCALE", "1"))
MODS = [(998244353, 3), (1004535809, 3), (469762049, 3)]  # 2^23, 2^21, 2^26


def ntt(a, mod, g, invert=False):
    n = len(a)
    a = a[:]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    mults = 0
    while length <= n:
        wlen = pow(g, (mod - 1) // length, mod)
        if invert:
            wlen = pow(wlen, mod - 2, mod)
        for i in range(0, n, length):
            w = 1
            half = length // 2
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w % mod
                mults += 1
                a[i + k] = (u + v) % mod
                a[i + k + half] = (u - v) % mod
                w = w * wlen % mod
        length <<= 1
    if invert:
        inv_n = pow(n, mod - 2, mod)
        a = [x * inv_n % mod for x in a]
    return a, mults


def conv_mod(a, b, mod, g):
    n = 1
    while n < len(a) + len(b) - 1:
        n <<= 1
    fa, m1 = ntt([x % mod for x in a] + [0] * (n - len(a)), mod, g)
    fb, m2 = ntt([x % mod for x in b] + [0] * (n - len(b)), mod, g)
    fc = [x * y % mod for x, y in zip(fa, fb)]
    c, m3 = ntt(fc, mod, g, invert=True)
    return c[:len(a) + len(b) - 1], m1 + m2 + m3 + n


def crt(residues, mods):
    """Garner/CRT for pairwise coprime mods; returns x in [0, prod)."""
    x, m_prod = residues[0], mods[0]
    for r, m in zip(residues[1:], mods[1:]):
        t = ((r - x) * pow(m_prod, -1, m)) % m
        x += m_prod * t
        m_prod *= m
    return x


def conv_crt(a, b, nmods, signed=False):
    parts = []
    mults = 0
    for mod, g in MODS[:nmods]:
        c, mm = conv_mod(a, b, mod, g)
        parts.append(c)
        mults += mm
    mods = [m for m, _ in MODS[:nmods]]
    prod = 1
    for m in mods:
        prod *= m
    out = []
    for idx in range(len(a) + len(b) - 1):
        x = crt([p[idx] for p in parts], mods)
        if signed and x > prod // 2:
            x -= prod
        out.append(x)
    return out, mults, prod


def direct_coeff(a, b, k):
    lo = max(0, k - len(b) + 1)
    hi = min(k, len(a) - 1)
    return sum(a[i] * b[k - i] for i in range(lo, hi + 1))


def check_sampled(a, b, c, samples=60, seed=7):
    rng = random.Random(seed)
    idx = [rng.randrange(len(c)) for _ in range(samples)]
    idx += [len(c) // 2, len(c) // 3]
    errs = [abs(c[k] - direct_coeff(a, b, k)) for k in idx]
    return max(errs), sum(1 for e in errs if e) / len(errs)


def rand_vec(n, bits, rng, signed=False):
    if signed:
        lim = 1 << (bits - 1)
        return [rng.randrange(-lim, lim) for _ in range(n)]
    return [rng.randrange(1 << bits) for _ in range(n)]


def main():
    rng = random.Random(432)
    n_big = 16384 if SCALE >= 1 else 2048
    # ops accounting (exact counts, no timing)
    for n in [4096, 16384]:
        N = 2 * n
        butterfly = (N // 2) * int(math.log2(N))
        for nmods in [1, 2, 3]:
            mults = nmods * (3 * butterfly + N)
            print(f"ops n={n} N={N} fft_butterfly={butterfly} "
                  f"ntt{nmods}mod_mults={mults} ratio={mults/butterfly:.2f}",
                  flush=True)
        d = math.sqrt(2 * (3 * butterfly + N)) / n
        print(f"ops n={n} sparse_crossover_d_ntt2={d:.4f} "
              f"d_fft={math.sqrt(butterfly)/n:.4f}", flush=True)
    # transform length limits: max power of two dividing mod-1
    for mod, g in MODS:
        e = 0
        m = mod - 1
        while m % 2 == 0:
            m //= 2
            e += 1
        print(f"mod={mod} max_len=2^{e}={1<<e}", flush=True)
    cases = []
    if SCALE >= 1:
        cases = [(n_big, 18, 1, False), (n_big, 18, 2, False),
                 (n_big, 25, 2, False), (n_big, 25, 3, False),
                 (8192, 21, 2, False), (8192, 24, 2, False),
                 (8192, 25, 2, True), (8192, 25, 3, True)]
    else:
        cases = [(2048, 18, 1, False), (2048, 18, 2, False)]
    for n, bits, nmods, signed in cases:
        a = rand_vec(n, bits, rng, signed)
        b = rand_vec(n, bits, rng, signed)
        c, mults, prod = conv_crt(a, b, nmods, signed)
        maxerr, failrate = check_sampled(a, b, c)
        cmax = max(abs(x) for x in c)
        cmean = sum(abs(x) for x in c) / len(c)
        print(f"conv n={n} bits={bits} mods={nmods} signed={int(signed)} "
              f"max_sample_err={maxerr:.3e} sample_fail={failrate:.2f} "
              f"coeff_max_log2={math.log2(cmax):.1f} "
              f"coeff_mean_log2={math.log2(cmean):.1f} "
              f"prod_log2={math.log2(prod):.1f} mults={mults}", flush=True)
    # all-max worst case closed form, bits23 n8192 2 mods
    n = 8192 if SCALE >= 1 else 1024
    for bits in [22, 24]:
        v = (1 << bits) - 1
        a = [v] * n
        c, _, prod = conv_crt(a, a, 2)
        exact = [min(k + 1, 2 * n - 1 - k) * v * v for k in range(2 * n - 1)]
        errs = [abs(x - y) for x, y in zip(c, exact)]
        print(f"allmax n={n} bits={bits} mods=2 max_err={max(errs):.3e} "
              f"fail_rate={sum(1 for e in errs if e)/len(errs):.3f} "
              f"coeff_max_log2={math.log2(max(exact)):.1f} "
              f"prod_log2={math.log2(prod):.1f}", flush=True)
    # outlier robustness: one coeff bits30, rest bits8, n8192, 2 mods
    n = 8192 if SCALE >= 1 else 1024
    a = rand_vec(n, 8, rng)
    b = rand_vec(n, 8, rng)
    a[n // 2] = 1 << 30
    c, _, prod = conv_crt(a, b, 2)
    maxerr, failrate = check_sampled(a, b, c)
    print(f"outlier n={n} one_bits30_rest8 mods=2 max_sample_err={maxerr:.3e} "
          f"coeff_max_log2={math.log2(max(c)):.1f} prod_log2={math.log2(prod):.1f}",
          flush=True)


if __name__ == "__main__":
    main()
