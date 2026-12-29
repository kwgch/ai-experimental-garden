#!/usr/bin/env python3
"""exp505 transfer K x B: direction asymmetry in Jarzynski estimation.

Harmonic trap, sudden stiffness quench r=k'/k, beta=1, x~N(0,1) initial.
Work W = 0.5*(r-1)*x^2, dF = 0.5*ln r, Y = exp(-W), E[Y]=exp(-dF).
Expansion r<1: Y=exp(a x^2), a=0.5*(1-r), tail index alpha=1/(2a);
r=0.25 -> alpha=4/3 (finite mean, infinite variance).
Compression r>1: Y bounded in (0,1], CLT.
Alternative mechanism: Gaussian work with same mean/variance would give
symmetric, finite-variance estimation in both directions.
Centers pre-derived by script (chi2_1 median 0.454936) before running.
"""
import math
import random
import statistics

CHI2_1_MEDIAN = 0.4549364231195727


def analytic(r):
    dF = 0.5 * math.log(r)
    c = 0.5 * (r - 1.0)  # W = c x^2
    return dF, c, c * CHI2_1_MEDIAN  # dF, mean W, median W


def tail_alpha(r):
    a = 0.5 * (1.0 - r)
    return 1.0 / (2.0 * a) if a > 0 else None


def one_rep(rng, r, n):
    """Return (meanY, max_share, frac_W_below_dF, meanW)."""
    dF, c, _ = analytic(r)
    s = 0.0
    mx = 0.0
    below = 0
    sw = 0.0
    gauss = rng.gauss
    exp = math.exp
    for _ in range(n):
        x = gauss(0.0, 1.0)
        w = c * x * x
        y = exp(-w)
        s += y
        if y > mx:
            mx = y
        if w < dF:
            below += 1
        sw += w
    return s / n, mx / s, below / n, sw / n


def iqr(vals):
    q = statistics.quantiles(vals, n=4, method="inclusive")
    return q[2] - q[0]


def run(r, n, reps, seed):
    rng = random.Random(seed)
    mean_ys, shares, belows, mean_ws = [], [], [], []
    for _ in range(reps):
        my, sh, be, mw = one_rep(rng, r, n)
        mean_ys.append(my)
        shares.append(sh)
        belows.append(be)
        mean_ws.append(mw)
    dF, mean_w, med_w = analytic(r)
    df_hats = [-math.log(my) for my in mean_ys]
    return {
        "r": r, "n": n, "reps": reps, "dF": dF,
        "meanW_emp": statistics.mean(mean_ws), "meanW": mean_w, "medW": med_w,
        "below": statistics.mean(belows),
        "meanY_med": statistics.median(mean_ys), "EY": math.exp(-dF),
        "iqr_meanY": iqr(mean_ys),
        "df_hat_med_bias": statistics.median(df_hats) - dF,
        "max_share_med": statistics.median(shares),
        "alpha": tail_alpha(r),
    }


def main():
    for r in (0.1, 0.25, 4.0, 10.0):
        widths = {}
        for n, reps in ((100, 600), (10000, 300)):
            res = run(r, n, reps, seed=505000 + int(r * 100) + n)
            widths[n] = res["iqr_meanY"] / res["EY"]  # relative width
            print(
                f"r={r} N={n} reps={reps} alpha={res['alpha']} "
                f"meanW={res['meanW_emp']:.4f}(exact {res['meanW']:.4f}) "
                f"medW_exact={res['medW']:.4f} P(W<dF)={res['below']:.4f} "
                f"meanY_med={res['meanY_med']:.4f}(EY {res['EY']:.4f}) "
                f"relIQR={widths[n]:.4f} dFhat_med_bias={res['df_hat_med_bias']:+.4f} "
                f"max_share_med={res['max_share_med']:.5f}",
                flush=True,
            )
        print(f"r={r} relIQR ratio N10000/N100 = {widths[10000]/widths[100]:.4f}",
              flush=True)


if __name__ == "__main__":
    main()
