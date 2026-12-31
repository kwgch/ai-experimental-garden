"""exp619 転移A×K: 段階導入DiDのTWFE負重み.

T=4, E群 t=2 導入 tau=(1,2,6), L群 t=4 導入 tau=(1,). 全ATT>0なのに
TWFE係数が負になるか。セル平均の加重回帰(群・時間固定効果を残差化)で
厳密に計算し、雑音MCで符号反転が標本誤差でないことを確認する。
"""
import random
import statistics

T = 4
ADOPT = {"E": 2, "L": 4, "N": None}


def cells(shares):
    return [(g, t) for g in shares for t in range(1, T + 1)]


def treated(g, t):
    a = ADOPT[g]
    return 1.0 if (a is not None and t >= a) else 0.0


def residualize(values, shares):
    """群・時間固定効果を加重平均で除去(balanced panelのwithin変換)."""
    gm = {g: sum(values[g, t] for t in range(1, T + 1)) / T for g in shares}
    tm = {t: sum(shares[g] * values[g, t] for g in shares) for t in range(1, T + 1)}
    grand = sum(shares[g] * values[g, t] for g in shares for t in range(1, T + 1)) / T
    return {c: values[c] - gm[c[0]] - tm[c[1]] + grand for c in cells(shares)}


def twfe(shares, tau, levels=None, trend=None):
    """セル平均Y = 群水準 + 時間トレンド + tau*D のTWFE係数とATT重み."""
    levels = levels or {g: 0.0 for g in shares}
    trend = trend or {t: 0.0 for t in range(1, T + 1)}
    D = {c: treated(*c) for c in cells(shares)}
    Y = {c: levels[c[0]] + trend[c[1]] + tau.get(c, 0.0) * D[c] for c in cells(shares)}
    R = residualize(D, shares)
    denom = sum(shares[g] * R[g, t] * D[g, t] for g in shares for t in range(1, T + 1))
    beta = sum(shares[g] * R[g, t] * Y[g, t] for g in shares for t in range(1, T + 1)) / denom
    weights = {c: shares[c[0]] * R[c] / denom for c in tau}
    return beta, weights


def did_2x2(Y, g_treat, g_ctrl, t0, t1):
    return (Y[g_treat, t1] - Y[g_treat, t0]) - (Y[g_ctrl, t1] - Y[g_ctrl, t0])


def main():
    tau = {("E", 2): 1.0, ("E", 3): 2.0, ("E", 4): 6.0, ("L", 4): 1.0}
    shares = {"E": 0.5, "L": 0.5}
    beta, w = twfe(shares, tau)
    print(f"main beta={beta:.6f}")
    print("weights " + " ".join(f"{g}{t}={w[g,t]:+.4f}" for g, t in sorted(w))
          + f" sum={sum(w.values()):.4f}")
    atts = sorted(tau.values())
    print(f"ATT mean={statistics.mean(atts):.4f} median={statistics.median(atts):.4f} "
          f"min={atts[0]:.1f} gap_mean_minus_beta={statistics.mean(atts)-beta:.4f}")

    Y = {c: tau.get(c, 0.0) * treated(*c) for c in cells(shares)}
    print(f"2x2 early_vs_notyet_t1t2={did_2x2(Y,'E','L',1,2):.4f} "
          f"late_vs_already_t3t4={did_2x2(Y,'L','E',3,4):.4f}")

    hom = {c: 2.0 for c in tau}
    print(f"homogeneous_tau2 beta={twfe(shares, hom)[0]:.6f}")

    shares_n = {"E": 1/3, "L": 1/3, "N": 1/3}
    bn, wn = twfe(shares_n, tau)
    print(f"with_never_equal beta={bn:.6f} wE4={wn['E',4]:+.4f}")

    for name, sh in [("E75", {"E": 0.75, "L": 0.25}), ("E25", {"E": 0.25, "L": 0.75})]:
        print(f"share_{name} beta={twfe(sh, tau)[0]:.6f}")

    b_trend, _ = twfe(shares, tau, levels={"E": 5.0, "L": -3.0},
                      trend={1: 0.0, 2: 1.0, 3: 4.0, 4: 9.0})
    b_scale, _ = twfe(shares, {c: 3 * v for c, v in tau.items()})
    print(f"levels_trend beta={b_trend:.6f} scale3 beta={b_scale:.6f}")

    # 雑音MC: N=1000 (各群500), sigma=1, balanced panel.
    # Rは群×時間のみに依存するので beta_hat = beta + sum R*eps / (N*denom_cell)
    D = {c: treated(*c) for c in cells(shares)}
    R = residualize(D, shares)
    denom_cell = sum(shares[g] * R[g, t] * D[g, t] for g in shares for t in range(1, T + 1))
    rng = random.Random(619)
    n_per = 500
    reps = 2000
    ests = []
    for _ in range(reps):
        s = 0.0
        for g in shares:
            for t in range(1, T + 1):
                # n_per個のepsの和は sqrt(n_per)*N(0,1)
                s += R[g, t] * rng.gauss(0.0, n_per ** 0.5)
        ests.append(beta + s / (2 * n_per * denom_cell))
    print(f"MC reps={reps} mean={statistics.mean(ests):.4f} "
          f"median={statistics.median(ests):.4f} sd={statistics.stdev(ests):.4f} "
          f"P_neg={sum(e < 0 for e in ests)/reps:.4f} theory_sd={2/ (2*n_per)**0.5:.4f}")


if __name__ == "__main__":
    main()
