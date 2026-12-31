#!/usr/bin/env python3
"""exp659 transfer D x K: empirical W1 two-sample vs one-sample.
Ratio E W1(emp,emp)/E W1(emp,true): 1 at n=1, -> sqrt(2).
Finite-size corrections have opposite signs around the asymptotes
sqrt(2*pi)/8*... emp-emp 0.4431/sqrt(n), emp-true 0.3133/sqrt(n).
"""
import math
import random
import statistics


def w1_emp_emp(xs, ys):
    xs, ys = sorted(xs), sorted(ys)
    return statistics.fmean(abs(a - b) for a, b in zip(xs, ys))


def w1_emp_true_uniform2(xs):
    xs = sorted(xs)
    n = len(xs)
    tot = 0.0
    for i, x in enumerate(xs):
        lo, hi = i / n, (i + 1) / n
        # integral_lo^hi |x-u| du
        if x <= lo:
            tot += (lo + hi) / 2 * (hi - lo) - x * (hi - lo)
        elif x >= hi:
            tot += x * (hi - lo) - (lo + hi) / 2 * (hi - lo)
        else:
            tot += ((x - lo) ** 2 + (hi - x) ** 2) / 2
    return tot


def w1_emp_true_exp(xs, xmax=10.0, grid=1000):
    xs = sorted(xs)
    n = len(xs)
    tot = 0.0
    j = 0
    prev_x, prev_v = 0.0, 0.0
    for g in range(grid + 1):
        x = xmax * g / grid
        while j < n and xs[j] <= x:
            j += 1
        v = abs(j / n - (1 - math.exp(-x)))
        if g:
            tot += (prev_v + v) / 2 * (x - prev_x)
        prev_x, prev_v = x, v
    return tot


def sim_uniform(n=100, reps=20000, seed=659):
    rng = random.Random(seed)
    ee, et, sh = [], [], []
    for _ in range(reps):
        xs = [rng.random() for _ in range(n)]
        ys = [rng.random() for _ in range(n)]
        ee.append(w1_emp_emp(xs, ys))
        et.append(w1_emp_true_uniform2(xs))
        sh.append(statistics.fmean(abs(a - b) for a, b in zip(xs, ys)))
    return {"n": n, "reps": reps,
            "ee_mean": statistics.fmean(ee), "ee_median": statistics.median(ee),
            "ee_sd": statistics.pstdev(ee),
            "et_mean": statistics.fmean(et), "et_median": statistics.median(et),
            "ratio": statistics.fmean(ee) / statistics.fmean(et),
            "shuffle_mean": statistics.fmean(sh)}


def sim_exp(n=100, reps=4000, seed=660):
    rng = random.Random(seed)
    ee, et = [], []
    for _ in range(reps):
        xs = [rng.expovariate(1.0) for _ in range(n)]
        ys = [rng.expovariate(1.0) for _ in range(n)]
        ee.append(w1_emp_emp(xs, ys))
        et.append(w1_emp_true_exp(xs))
    return {"n": n, "reps": reps, "ee_mean": statistics.fmean(ee),
            "ee_median": statistics.median(ee),
            "et_mean": statistics.fmean(et),
            "ratio": statistics.fmean(ee) / statistics.fmean(et)}


if __name__ == "__main__":
    for n in (1, 10, 100):
        r = sim_uniform(n=n, reps=20000 if n > 1 else 40000)
        print(f"uniform n={n} ee={r['ee_mean']:.6f} et={r['et_mean']:.6f} "
              f"ratio={r['ratio']:.4f} ee*sqrt(n)={r['ee_mean']*math.sqrt(n):.4f} "
              f"et*sqrt(n)={r['et_mean']*math.sqrt(n):.4f} "
              f"median/mean={r['ee_median']/r['ee_mean']:.4f} "
              f"sd/mean={r['ee_sd']/r['ee_mean']:.4f} shuffle={r['shuffle_mean']:.4f}")
    print(f"asymp ee*sqrt(n)={math.sqrt(2*math.pi)/8*math.sqrt(2):.4f} "
          f"et*sqrt(n)={math.sqrt(2*math.pi)/8:.4f}")
    r = sim_exp()
    print(f"exp n=100 ee={r['ee_mean']:.6f} et={r['et_mean']:.6f} "
          f"ratio={r['ratio']:.4f} median/mean={r['ee_median']/r['ee_mean']:.4f}")
