"""exp433: 粒子フィルタESSは次元で指数崩壊し、最適提案・tempering・
再標本化のどれが何を救うか。

模型: 事前平均 m_i ~ N(0,1)^d の粒子、観測 y (全次元 yval)。
bootstrap: x~N(m_i,1) を引いて重み N(y;x,sig^2)。
最適提案: x~N(事後平均, 事後分散) を引き、重みは周辺尤度 N(y;m_i,1+sig^2)。
ESS/N の解析比 (y=0): bootstrap は (sqrt(1+2/sig^2)/(1+1/sig^2))^d 型、
sig=1 で (sqrt3/2)^d、最適提案 sig=1 で 0.943^d。
代替機構: Nを増やせば次元崩壊は線形回復 / temperingで多様性も戻る /
低分散再標本化が祖先崩壊を止める。
中心チェック: ESS/N は平均でなく中央値と範囲 (重い裾で平均が壊れる)、
最大重み・unique粒子数・祖先数を分離。
"""
import bisect
import math
import os
import random
import statistics

SCALE = float(os.environ.get("SCALE", "1"))


def ess_ratio(logw):
    m = max(logw)
    w = [math.exp(x - m) for x in logw]
    s = sum(w)
    return s * s / sum(x * x for x in w) / len(w), max(w) / s


def ess_boot(d, n, sig, yval, seed):
    rng = random.Random(seed)
    lw = [sum(-(yval - rng.gauss(0, 1)) ** 2 / (2 * sig * sig)
              for _ in range(d)) for _ in range(n)]
    return ess_ratio(lw)


def ess_optimal(d, n, sig, yval, seed):
    rng = random.Random(seed)
    var = 1.0 + sig * sig
    lw = [sum(-(yval - rng.gauss(0, 1)) ** 2 / (2 * var)
              for _ in range(d)) for _ in range(n)]
    return ess_ratio(lw)


def analytic_ratio(sig, optimal):
    """(E w)^2/E w^2 per dimension at y=0, x~N(0,1), w=exp(-x^2/(2 v))."""
    v = 1.0 + sig * sig if optimal else sig * sig
    ew = 1.0 / math.sqrt(1.0 + 1.0 / v)
    ew2 = 1.0 / math.sqrt(1.0 + 2.0 / v)
    return ew * ew / ew2


def offspring(weights, method, rng):
    n = len(weights)
    cum = []
    s = 0.0
    for w in weights:
        s += w
        cum.append(s)
    if method == "multinomial":
        pts = [rng.random() for _ in range(n)]
    elif method == "systematic":
        u = rng.random() / n
        pts = [u + i / n for i in range(n)]
    elif method == "stratified":
        pts = [(i + rng.random()) / n for i in range(n)]
    else:
        raise ValueError(method)
    counts = [0] * n
    for p in pts:
        counts[min(bisect.bisect_left(cum, p), n - 1)] += 1
    return counts


def offspring_mse(sigma, n, trials, seed=0):
    rng = random.Random(seed)
    w = [math.exp(rng.gauss(0, sigma)) for _ in range(n)]
    sw = sum(w)
    w = [x / sw for x in w]
    out = {}
    for method in ("multinomial", "systematic", "stratified"):
        mses = []
        for t in range(trials):
            c = offspring(w, method, random.Random(1000 + t))
            mses.append(sum((c[i] - n * w[i]) ** 2 for i in range(n)) / n)
        out[method] = statistics.mean(mses)
    return out


def ancestors(n, steps, method, seed, sigma=1.0):
    rng = random.Random(seed)
    anc = list(range(n))
    for _ in range(steps):
        w = [math.exp(rng.gauss(0, sigma)) for _ in range(n)]
        sw = sum(w)
        w = [x / sw for x in w]
        c = offspring(w, method, rng)
        anc = [anc[i] for i, ci in enumerate(c) for _ in range(ci)]
    return len(set(anc))


def temper(d, n, k_steps, seed, sig=1.0):
    """Likelihood tempering with resampling but no move step."""
    rng = random.Random(seed)
    xs = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
    ll = [sum(-x * x / (2 * sig * sig) for x in row) for row in xs]
    idx = list(range(n))
    prev = 0.0
    min_ess = 1.0
    for k in range(1, k_steps + 1):
        beta = k / k_steps
        lw = [(beta - prev) * ll[i] for i in idx]
        e, _ = ess_ratio(lw)
        min_ess = min(min_ess, e)
        m = max(lw)
        w = [math.exp(x - m) for x in lw]
        sw = sum(w)
        w = [x / sw for x in w]
        c = offspring(w, "systematic", rng)
        idx = [idx[i] for i, ci in enumerate(c) for _ in range(ci)]
        prev = beta
    return min_ess, len(set(idx))


def med(vals):
    return statistics.median(vals)


def main():
    reps = 4 if SCALE >= 1 else 2
    n_big = 50000 if SCALE >= 1 else 5000
    for d in (1, 10, 30):
        for name, fn, opt in (("boot", ess_boot, False),
                              ("optimal", ess_optimal, True)):
            vals = [fn(d, n_big, 1.0, 0.0, s) for s in range(reps)]
            print(f"ess {name} d={d} N={n_big} sig=1 y=0 "
                  f"med={med([v[0] for v in vals]):.5f} "
                  f"range=[{min(v[0] for v in vals):.5f},"
                  f"{max(v[0] for v in vals):.5f}] "
                  f"maxw_med={med([v[1] for v in vals]):.4f} "
                  f"analytic={analytic_ratio(1.0, opt) ** d:.5f}", flush=True)
    for sig in (0.5, 2.0):
        for name, fn, opt in (("boot", ess_boot, False),
                              ("optimal", ess_optimal, True)):
            vals = [fn(20, n_big, sig, 0.0, s) for s in range(reps)]
            print(f"ess {name} d=20 N={n_big} sig={sig} y=0 "
                  f"med={med([v[0] for v in vals]):.6f} "
                  f"maxw_med={med([v[1] for v in vals]):.4f} "
                  f"analytic={analytic_ratio(sig, opt) ** 20:.6f}", flush=True)
    vals = [ess_boot(20, n_big, 1.0, 2.0, s) for s in range(reps)]
    print(f"ess boot d=20 N={n_big} sig=1 y=2 "
          f"med={med([v[0] for v in vals]):.6f} "
          f"maxw_med={med([v[1] for v in vals]):.4f}", flush=True)
    vals = [ess_optimal(20, n_big, 1.0, 2.0, s) for s in range(reps)]
    print(f"ess optimal d=20 N={n_big} sig=1 y=2 "
          f"med={med([v[0] for v in vals]):.6f} "
          f"maxw_med={med([v[1] for v in vals]):.4f}", flush=True)
    # N scaling at fixed d: ESS count grows, ratio does not
    for n in (1000, 10000, 100000) if SCALE >= 1 else (1000, 10000):
        vals = [ess_boot(20, n, 1.0, 0.0, s)[0] for s in range(reps)]
        print(f"ess boot d=20 N={n} ratio_med={med(vals):.5f} "
              f"ess_count_med={med(vals) * n:.1f}", flush=True)
    mse = offspring_mse(1.5, 1000, 200 if SCALE >= 1 else 50)
    print(f"offspring_mse sigma=1.5 N=1000 "
          + " ".join(f"{k}={v:.4f}" for k, v in mse.items())
          + f" sys/multi={mse['systematic'] / mse['multinomial']:.4f} "
          f"strat/multi={mse['stratified'] / mse['multinomial']:.4f}",
          flush=True)
    steps = 100 if SCALE >= 1 else 30
    for method in ("multinomial", "systematic", "stratified"):
        vals = [ancestors(2000, steps, method, s) for s in range(reps)]
        print(f"ancestors {method} N=2000 T={steps} med={med(vals):.0f} "
              f"vals={vals} frac={med(vals) / 2000:.4f}", flush=True)
    n_t = 10000 if SCALE >= 1 else 2000
    for k in (1, 5, 10, 20):
        vals = [temper(30, n_t, k, s) for s in range(reps)]
        print(f"temper d=30 N={n_t} K={k} "
              f"min_ess_med={med([v[0] for v in vals]):.4f} "
              f"unique_med={med([v[1] for v in vals]):.0f}", flush=True)


if __name__ == "__main__":
    main()
