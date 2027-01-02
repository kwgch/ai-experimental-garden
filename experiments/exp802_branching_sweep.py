#!/usr/bin/env python3
"""追試802: 分岐過程のm掃引・分散・初期個体数・移民(転移D×E系)。予測5436-5441。"""
import cmath
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp801_branching import distribution, survival, cond_stats, f_poisson


def f_binary(z):
    return 0.5 * (1.0 + z * z)


def f_var9(z):
    return 0.9 + 0.1 * z ** 10


def main():
    # m掃引(スカラー漸化で厳密)
    for m in (0.9, 1.0, 1.1):
        f = lambda z, m=m: f_poisson(z, m)
        row = " ".join(f"n{n}:eps={survival(f, n):.6g}" for n in (10, 50, 100))
        print(f"poisson m={m}: {row}")
    # 二値子孫(平均1・分散1) vs Poisson
    e_bin = survival(f_binary, 100)
    e_poi = survival(f_poisson, 100)
    p = distribution(f_binary, 100, 4096)
    eps, mean_all, cond_mean, median = cond_stats(p)
    print(f"binary n100: eps={e_bin:.6f} ratio_vs_poisson={e_bin/e_poi:.4f} "
          f"cond_mean={cond_mean:.4f} cond_median={median}")
    # 分散9
    e9 = survival(f_var9, 100)
    p = distribution(f_var9, 100, 32768)
    eps, mean_all, cond_mean, median = cond_stats(p)
    print(f"var9 n100: eps={e9:.6f} (2/(9*100)={2/900:.6f}) mean_all={mean_all:.6f} "
          f"cond_mean={cond_mean:.4f} cond_median={median} mean/median={cond_mean/median:.4f}")
    # 初期個体数 Z0=5
    print(f"Z0=5 poisson n100: eps={1-(1-e_poi)**5:.6f}")
    # 移民 mu/世代: P(Z_n=0)=q_n * prod_k exp(-mu*eps_k), k=0..n-1
    # (各世代の移民は独立系統。残りk世代の系統が全滅する確率が exp(-mu*eps_k))
    eps_seq = []
    q = 0.0
    for _ in range(101):
        eps_seq.append(1.0 - q)
        q = math.exp(q - 1.0)
    for mu in (0.01, 0.05, 0.2):
        log_p0 = math.log(1.0 - eps_seq[100]) - mu * sum(eps_seq[:100])
        print(f"immigration mu={mu}: P(Z100=0)={math.exp(log_p0):.4f} "
              f"(sum eps_k={sum(eps_seq[:100]):.4f})")


if __name__ == "__main__":
    main()
