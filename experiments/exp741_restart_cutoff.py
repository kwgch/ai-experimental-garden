#!/usr/bin/env python3
"""exp741 転移E×I: 重い裾実行時間への再起動カットオフ。

Pareto(xm=1, alpha=1.5) の実行時間 X に対し、t で打ち切って再描画する
再起動戦略の総時間。厳密平均 E(t)=E[min(X,t)]/P(X<=t) と sim の
平均/中央値/p90/p99。代替機構=指数(無記憶)、頑健性=対数正規・決定論。
"""
import math
import random
import statistics


def pareto_emin(t, alpha):
    if alpha == 1.0:
        return 1.0 + math.log(t)
    return 1.0 + (1.0 - t ** (1.0 - alpha)) / (alpha - 1.0)


def pareto_E(t, alpha=1.5, restart_cost=0.0):
    p = 1.0 - t ** (-alpha)
    return pareto_emin(t, alpha) / p + restart_cost * (1.0 - p) / p


def optimal(alpha=1.5, restart_cost=0.0):
    # golden-section on log t in [log 1.001, log 500]
    lo, hi = math.log(1.001), math.log(500.0)
    gr = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(200):
        if pareto_E(math.exp(c), alpha, restart_cost) < pareto_E(math.exp(d), alpha, restart_cost):
            b, d = d, c
            c = b - gr * (b - a)
        else:
            a, c = c, d
            d = a + gr * (b - a)
    t = math.exp((a + b) / 2)
    return t, pareto_E(t, alpha, restart_cost)


def flat_width(alpha=1.5, tol=0.05):
    t_star, e_star = optimal(alpha)
    lo, hi = 1.001, 500.0
    # lower boundary: E decreasing on (1, t*]
    a, b = lo, t_star
    for _ in range(100):
        m = (a + b) / 2
        if pareto_E(m, alpha) > e_star * (1 + tol):
            a = m
        else:
            b = m
    lower = (a + b) / 2
    a, b = t_star, hi
    for _ in range(100):
        m = (a + b) / 2
        if pareto_E(m, alpha) > e_star * (1 + tol):
            b = m
        else:
            a = m
    upper = (a + b) / 2
    return lower, upper


def quantile(sorted_vals, q):
    i = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[i]


def sim_restart(t, reps=200000, seed=741, alpha=1.5):
    rng = random.Random(seed)
    totals, attempts = [], []
    for _ in range(reps):
        total, k = 0.0, 0
        while True:
            k += 1
            x = rng.random() ** (-1.0 / alpha)  # Pareto xm=1
            if x <= t:
                total += x
                break
            total += t
        totals.append(total)
        attempts.append(k)
    totals.sort()
    return {
        "mean": statistics.fmean(totals),
        "se": statistics.pstdev(totals) / math.sqrt(reps),
        "median": quantile(totals, 0.5),
        "p90": quantile(totals, 0.9),
        "p99": quantile(totals, 0.99),
        "mean_attempts": statistics.fmean(attempts),
    }


def sim_no_restart(reps=200000, seed=742, alpha=1.5):
    rng = random.Random(seed)
    vals = sorted(rng.random() ** (-1.0 / alpha) for _ in range(reps))
    return {
        "mean": statistics.fmean(vals),
        "median": quantile(vals, 0.5),
        "p90": quantile(vals, 0.9),
        "p99": quantile(vals, 0.99),
    }


def exp_E(t, mean=3.0):
    emin = mean * (1 - math.exp(-t / mean))
    p = 1 - math.exp(-t / mean)
    return emin / p


def _norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def lognorm_E(t, mu, sigma):
    # E[min(X,t)] = int_0^t S(x) dx, Simpson in log space
    n = 4000
    a, b = -10.0, math.log(t)
    h = (b - a) / n
    s = 0.0
    for i in range(n + 1):
        u = a + i * h
        w = 1 if i in (0, n) else (4 if i % 2 else 2)
        s += w * _norm_sf((u - mu) / sigma) * math.exp(u)
    emin = s * h / 3
    p = 1 - _norm_sf((math.log(t) - mu) / sigma)
    return emin / p


def lognorm_optimal(mu, sigma):
    lo, hi = math.log(0.05), math.log(200.0)
    gr = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(160):
        if lognorm_E(math.exp(c), mu, sigma) < lognorm_E(math.exp(d), mu, sigma):
            b, d = d, c
            c = b - gr * (b - a)
        else:
            a, c = c, d
            d = a + gr * (b - a)
    t = math.exp((a + b) / 2)
    return t, lognorm_E(t, mu, sigma)


def main():
    t_star, e_star = optimal(1.5)
    p_star = 1 - t_star ** (-1.5)
    print(f"pareto a1.5 t*={t_star:.4f} E*={e_star:.4f} p={p_star:.4f} "
          f"mean_attempts={1/p_star:.4f} rescue={3.0/e_star:.4f}")
    lo, hi = flat_width(1.5, 0.05)
    print(f"flat5% t in [{lo:.3f},{hi:.3f}] ratio={hi/lo:.3f}")
    lo1, hi1 = flat_width(1.5, 0.01)
    print(f"flat1% t in [{lo1:.3f},{hi1:.3f}] ratio={hi1/lo1:.3f}")
    for t in (1.5, 2.0, 3.42, 5.0, 8.0, 20.0):
        print(f"  E(t={t})={pareto_E(t):.4f}")
    sim = sim_restart(t_star)
    print("sim restart " + " ".join(f"{k}={v:.4f}" for k, v in sim.items()))
    base = sim_no_restart()
    print("sim no-restart " + " ".join(f"{k}={v:.4f}" for k, v in base.items()))
    print(f"exact no-restart mean=3 median={2**(2/3):.4f} p90={10**(2/3):.4f} p99={100**(2/3):.4f}")
    for t in (0.5, 1.0, 2.0, 5.0, 20.0):
        print(f"  exp E(t={t})={exp_E(t):.6f}")
    print("deterministic X=3: t<3 success p=0 (never), t>=3 E=3")
    mu = math.log(2 ** (2 / 3))
    sigma = math.sqrt(2 * math.log(3.0 / math.exp(mu)))
    lt, le = lognorm_optimal(mu, sigma)
    print(f"lognormal mu={mu:.4f} sigma={sigma:.4f} mean=3 median={math.exp(mu):.4f} "
          f"t*={lt:.4f} E*={le:.4f} rescue={3.0/le:.4f}")


if __name__ == "__main__":
    main()
