#!/usr/bin/env python3
"""exp801 転移D×E: 臨界Galton-Watson分岐過程の生存率と条件付き分布.

pgf G_n(z)=f^{∘n}(z) をDFT格子上で評価し逆FFTで分布を得る(厳密級、
裾の折り返しは格子サイズで確認)。予測5428-5435。
"""
import cmath
import math


def fft(a, invert=False):
    n = len(a)
    j = 0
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
        ang = 2 * math.pi / length * (1 if invert else -1)
        wlen = cmath.exp(1j * ang)
        for i in range(0, n, length):
            w = 1 + 0j
            for k in range(length // 2):
                u = a[i + k]
                v = a[i + k + length // 2] * w
                a[i + k] = u + v
                a[i + k + length // 2] = u - v
                w *= wlen
        length <<= 1
    if invert:
        a = [x / n for x in a]
    return a


def distribution(f, n_gen, size):
    """P(Z_n=k), k=0..size-1。折り返し誤差は size を倍にして確認する。"""
    vals = []
    for j in range(size):
        z = cmath.exp(2j * math.pi * j / size)
        w = z
        for _ in range(n_gen):
            w = f(w)
        vals.append(w)
    # p_k = (1/N) sum_j vals[j] omega^{-jk}  -> 順方向FFT / N
    p = fft(vals[:])
    return [x.real / size for x in p]


def survival(f, n_gen):
    """eps_n = 1 - f^{∘n}(0) をスカラー漸化で厳密に。"""
    q = 0.0
    for _ in range(n_gen):
        q = f(q)
    return 1.0 - q


def cond_stats(p):
    eps = 1.0 - p[0]
    mean_all = sum(k * pk for k, pk in enumerate(p))
    cond_mean = mean_all / eps
    cum = 0.0
    median = None
    for k in range(1, len(p)):
        cum += p[k] / eps
        if median is None and cum >= 0.5:
            median = k
            break
    return eps, mean_all, cond_mean, median


def f_poisson(z, m=1.0):
    return cmath.exp(m * (z - 1)) if isinstance(z, complex) else math.exp(m * (z - 1))


def f_geometric(z):
    return 1.0 / (2.0 - z)


def main():
    # 本条件: Poisson(1), n=100
    for size in (2048, 4096):
        p = distribution(f_poisson, 100, size)
        eps, mean_all, cond_mean, median = cond_stats(p)
        tail = sum(p[101:]) / eps
        print(f"poisson n100 size{size}: eps={eps:.6f} mean_all={mean_all:.6f} "
              f"cond_mean={cond_mean:.4f} cond_median={median} "
              f"mean/median={cond_mean/median:.4f} P(Z>100|surv)={tail:.4f} "
              f"sum_p={sum(p):.9f}")
    print(f"poisson eps100 scalar={survival(f_poisson, 100):.6f} 2/n=0.02")
    # 代替機構: 幾何子孫(平均1・分散2)
    p = distribution(f_geometric, 100, 8192)
    eps, mean_all, cond_mean, median = cond_stats(p)
    print(f"geometric n100: eps={eps:.6f} (1/101={1/101:.6f}) mean_all={mean_all:.6f} "
          f"cond_mean={cond_mean:.4f} cond_median={median} mean/median={cond_mean/median:.4f}")
    # 頑健性: n=20
    p = distribution(f_poisson, 20, 1024)
    eps, mean_all, cond_mean, median = cond_stats(p)
    print(f"poisson n20: eps={eps:.6f} mean_all={mean_all:.6f} "
          f"cond_mean={cond_mean:.4f} cond_median={median} mean/median={cond_mean/median:.4f}")
    # n掃引(有限サイズ補正の形)
    for n in (10, 20, 50, 100, 200, 500):
        e = survival(f_poisson, n)
        print(f"  n={n}: eps={e:.6f} n*eps={n*e:.4f} eps/(2/n)={e*n/2:.4f}")


if __name__ == "__main__":
    main()
