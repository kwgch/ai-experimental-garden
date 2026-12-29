#!/usr/bin/env python3
"""exp506 follow-up: splitting an expansion quench into m steps.

Total r=0.25 split into m equal-ratio steps with re-equilibration.
Per-step a = 0.5*(1-r**(1/m)); estimator variance finite iff a<0.25,
i.e. m>=3 (m=2 is the borderline a=0.25). Mean total work
m*0.5*(r**(1/m)-1) -> dF=-0.693 as m grows (quasistatic limit).
"""
import math
import random
import statistics

R = 0.25
DF = 0.5 * math.log(R)


def step_params(m):
    ratio = R ** (1.0 / m)
    c = 0.5 * (ratio - 1.0)
    return ratio, c, -c  # ratio, work coeff, a


def mean_work(m):
    return m * 0.5 * (R ** (1.0 / m) - 1.0)


def one_rep(rng, m, n):
    _, c, _ = step_params(m)
    s = 0.0
    below = 0
    sw = 0.0
    gauss = rng.gauss
    exp = math.exp
    for _ in range(n):
        w = 0.0
        for _ in range(m):
            x = gauss(0.0, 1.0)
            w += c * x * x
        s += exp(-w)
        if w < DF:
            below += 1
        sw += w
    return s / n, below / n, sw / n


def iqr(vals):
    q = statistics.quantiles(vals, n=4, method="inclusive")
    return q[2] - q[0]


def run(m, n=1000, reps=400, seed=506000):
    rng = random.Random(seed + m)
    mean_ys, belows, mean_ws = [], [], []
    for _ in range(reps):
        my, be, mw = one_rep(rng, m, n)
        mean_ys.append(my)
        belows.append(be)
        mean_ws.append(mw)
    # batch-sd stability: 10 batches
    batches = [mean_ys[i::10] for i in range(10)]
    sds = [statistics.pstdev(b) for b in batches]
    sd_cv = statistics.pstdev(sds) / statistics.mean(sds)
    df_hats = [-math.log(my) for my in mean_ys]
    return {
        "m": m, "a": step_params(m)[2],
        "meanW_emp": statistics.mean(mean_ws), "meanW": mean_work(m),
        "below": statistics.mean(belows),
        "relIQR": iqr(mean_ys) / math.exp(-DF),
        "sd_cv": sd_cv,
        "df_hat_med_bias": statistics.median(df_hats) - DF,
    }


def main():
    base = None
    for m in (1, 2, 3, 4, 8):
        res = run(m)
        if base is None:
            base = res["relIQR"]
        print(
            f"m={m} a={res['a']:.4f} meanW={res['meanW_emp']:.4f}"
            f"(exact {res['meanW']:.4f}) P(W<dF)={res['below']:.4f} "
            f"relIQR={res['relIQR']:.4f} ratio_vs_m1={res['relIQR']/base:.4f} "
            f"batch_sd_CV={res['sd_cv']:.3f} "
            f"dFhat_med_bias={res['df_hat_med_bias']:+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
