#!/usr/bin/env python3
"""exp660 follow-up: ratio deficit c/n, unequal samples sqrt(1+n/m),
W2 squared ratio, Pareto heavy tail."""
import math
import random
import statistics


def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def betainc(x, a, b):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1 - bt * _betacf(b, a, 1 - x) / b


def exact_ratio(n, grid=600):
    """E W1 emp-emp and emp-true for Uniform[0,1] by quadrature.
    emp-emp: (1/n) sum_i int 2 F_i(1-F_i), F_i = I_t(i, n+1-i).
    emp-true: int E|Bin(n,t)/n - t| dt, Bin CDF via betainc identity
    for the mean absolute deviation computed by direct sum (n<=500,
    grid 600: 300k terms, fine)."""
    ee = 0.0
    for i in range(1, n + 1):
        s = 0.0
        for g in range(grid + 1):
            t = g / grid
            F = betainc(t, i, n + 1 - i)
            w = 0.5 if g in (0, grid) else 1.0
            s += w * 2 * F * (1 - F)
        ee += s / grid
    ee /= n
    et = 0.0
    for g in range(grid + 1):
        t = g / grid
        w = 0.5 if g in (0, grid) else 1.0
        # E|Bin(n,t)-nt|/n via pmf recurrence
        if t in (0.0, 1.0):
            e = 0.0
        else:
            e = 0.0
            for k in range(n + 1):
                logpmf = (math.lgamma(n + 1) - math.lgamma(k + 1)
                          - math.lgamma(n - k + 1)
                          + k * math.log(t) + (n - k) * math.log(1 - t))
                e += math.exp(logpmf) * abs(k / n - t)
        et += w * e
    et /= grid
    return ee, et, ee / et


def w1_unequal(xs, ys):
    """W1 between empirical measures of sizes n, m via CDF integral
    over merged sorted points (uniform support)."""
    xs, ys = sorted(xs), sorted(ys)
    n, m = len(xs), len(ys)
    pts = sorted(set(xs + ys + [0.0, 1.0]))
    i = j = 0
    tot = 0.0
    for a, b in zip(pts, pts[1:]):
        while i < n and xs[i] <= a:
            i += 1
        while j < m and ys[j] <= a:
            j += 1
        tot += abs(i / n - j / m) * (b - a)
    return tot


def sim_unequal(n=100, m=25, reps=8000, seed=661):
    rng = random.Random(seed)
    ee, et = [], []
    for _ in range(reps):
        xs = [rng.random() for _ in range(n)]
        ys = [rng.random() for _ in range(m)]
        ee.append(w1_unequal(xs, ys))
        # emp-true via quantile integral (uniform)
        sxs = sorted(xs)
        tot = 0.0
        for i, x in enumerate(sxs):
            lo, hi = i / n, (i + 1) / n
            if x <= lo:
                tot += (lo + hi) / 2 * (hi - lo) - x * (hi - lo)
            elif x >= hi:
                tot += x * (hi - lo) - (lo + hi) / 2 * (hi - lo)
            else:
                tot += ((x - lo) ** 2 + (hi - x) ** 2) / 2
        et.append(tot)
    return statistics.fmean(ee) / statistics.fmean(et)


def sim_w2(n=100, reps=20000, seed=662):
    rng = random.Random(seed)
    ee2, et2 = [], []
    for _ in range(reps):
        xs = sorted(rng.random() for _ in range(n))
        ys = sorted(rng.random() for _ in range(n))
        ee2.append(statistics.fmean((a - b) ** 2 for a, b in zip(xs, ys)))
        tot = 0.0
        for i, x in enumerate(xs):
            lo, hi = i / n, (i + 1) / n
            tot += ((x - lo) ** 3 - (x - hi) ** 3) / 3
        et2.append(tot)
    return {"sq_ratio": statistics.fmean(ee2) / statistics.fmean(et2),
            "w2_ratio": statistics.fmean(math.sqrt(v) for v in ee2) /
                        statistics.fmean(math.sqrt(v) for v in et2),
            "ee2_mean": statistics.fmean(ee2), "et2_mean": statistics.fmean(et2)}


def sim_pareto(n=100, alpha=1.5, reps=4000, seed=663):
    rng = random.Random(seed)
    ee, et = [], []
    for _ in range(reps):
        xs = [(1 - rng.random()) ** (-1 / alpha) for _ in range(n)]
        ys = [(1 - rng.random()) ** (-1 / alpha) for _ in range(n)]
        ee.append(statistics.fmean(abs(a - b)
                                   for a, b in zip(sorted(xs), sorted(ys))))
        # emp-true: integral |F_n - F| dx on log grid 1..1e6
        sxs = sorted(xs)
        tot, prev_x, prev_v, j = 0.0, 1.0, 0.0, 0
        grid = 800
        for g in range(grid + 1):
            x = math.exp(math.log(1e6) * g / grid)
            while j < n and sxs[j] <= x:
                j += 1
            v = abs(j / n - (1 - x ** (-alpha)))
            if g:
                tot += (prev_v + v) / 2 * (x - prev_x)
            prev_x, prev_v = x, v
        et.append(tot)
    return {"ratio": statistics.fmean(ee) / statistics.fmean(et),
            "ee_mean": statistics.fmean(ee), "ee_median": statistics.median(ee),
            "et_mean": statistics.fmean(et)}


if __name__ == "__main__":
    print("exact sweep:")
    pts = []
    for n in (5, 10, 20, 50, 100, 200, 500):
        ee, et, r = exact_ratio(n)
        deficit = math.sqrt(2) - r
        pts.append((n, deficit))
        print(f"n={n} ee={ee:.6f} et={et:.6f} ratio={r:.5f} "
              f"deficit={deficit:.5f} n*deficit={n*deficit:.4f}")
    xs = [math.log(n) for n, d in pts]
    ys = [math.log(d) for n, d in pts]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / \
        sum((x - mx) ** 2 for x in xs)
    print(f"deficit log-log slope={slope:.3f}")
    for m in (25, 100, 400):
        print(f"unequal n=100 m={m} ratio={sim_unequal(m=m):.4f} "
              f"asymp={math.sqrt(1 + 100 / m):.4f}")
    print("W2", {k: round(v, 5) for k, v in sim_w2().items()})
    p = sim_pareto()
    print(f"Pareto a=1.5 ratio={p['ratio']:.4f} ee_mean={p['ee_mean']:.4f} "
          f"median/mean={p['ee_median']/p['ee_mean']:.4f} et={p['et_mean']:.4f}")
