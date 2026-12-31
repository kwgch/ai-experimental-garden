"""exp617: ブルウィップ効果。移動平均予測の注文方策は平滑化でなく増幅する。

需要 D (平均100, sd10)。各階層は移動平均 p 期で予測し、リード L 期分の
目標在庫 S_t = L * MA_p(D)_t を持つ。注文は
  q_t = D_t + S_t - S_{t-1} = (1+a) D_t - a D_{t-p},  a = L/p。
p=5, L=4 で a=0.8。単一階層の分散比は (1+a)^2+a^2=3.88。
階層を連鎖するとフィルタ ((1+a)-a z^-p)^k の係数二乗和が分散比で、
k=4 では 627.0。単純複利 3.88^4=226.6 より大きい (入力の自己相関の上乗せ)。
代替機構: 平滑化で分散比<1、または独立複利 226.6。
頑健性: Poisson(100) 需要、AR(1) rho=0.5 需要の単一階層。
"""
import math
from math import comb

import numpy as np

A, P, K = 0.8, 5, 4
N, SEEDS, WARM = 200_000, 8, 200


def echelon(x, a=A, p=P):
    y = (1 + a) * x.copy()
    y[p:] -= a * x[:-p]
    y[:p] -= a * x[:p]  # warmup 区間は捨てるので近似でよい
    return y


def chain(demand, a=A, p=P, k=K):
    out, x = [], demand
    for _ in range(k):
        x = echelon(x, a, p)
        out.append(x)
    return out


def analytic_var_ratio(a=A, k=K):
    cs = [comb(k, j) * (1 + a) ** (k - j) * (-a) ** j for j in range(k + 1)]
    return sum(c * c for c in cs)


def summarize(label, series_list, demand_var=100.0):
    vr = [float(np.var(s[WARM:]) / demand_var) for s in series_list]
    print(f"{label}: var_ratio={np.mean(vr):.3f} seed_sd={np.std(vr):.3f} "
          f"mean={np.mean([np.mean(s[WARM:]) for s in series_list]):.2f} "
          f"median={np.mean([np.median(s[WARM:]) for s in series_list]):.2f} "
          f"Pneg={np.mean([np.mean(s[WARM:] < 0) for s in series_list]):.4f} "
          f"sd={np.mean([np.std(s[WARM:]) for s in series_list]):.1f}")
    return float(np.mean(vr))


def main():
    print(f"analytic var ratios k=1..4: "
          f"{[round(analytic_var_ratio(k=k), 3) for k in range(1, 5)]} "
          f"naive_compound_k4={analytic_var_ratio(k=1) ** 4:.1f}")
    per_k = [[] for _ in range(K)]
    for seed in range(SEEDS):
        rng = np.random.default_rng(617_000 + seed)
        d = rng.normal(100, 10, N)
        for i, s in enumerate(chain(d)):
            per_k[i].append(s)
    for i in range(K):
        summarize(f"normal echelon{i + 1}", per_k[i])

    pois_k4 = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(617_100 + seed)
        d = rng.poisson(100, N).astype(float)
        pois_k4.append(chain(d)[-1])
    summarize("poisson echelon4", pois_k4)

    rho = 0.5
    ar1 = []
    for seed in range(4):
        rng = np.random.default_rng(617_200 + seed)
        eps = rng.normal(0, 10 * math.sqrt(1 - rho * rho), N)
        x = np.empty(N)
        acc = 0.0
        for t in range(N):
            acc = rho * acc + eps[t]
            x[t] = 100 + acc
        ar1.append(echelon(x))
    summarize("AR1 rho0.5 echelon1", ar1)


if __name__ == "__main__":
    main()
