#!/usr/bin/env python3
"""exp742 追試: 再起動救済の alpha 依存・再起動コスト・期限・試行間相関。"""
import math
import random
import statistics


def pareto_emin(t, alpha):
    if alpha == 1.0:
        return 1.0 + math.log(t)
    return 1.0 + (1.0 - t ** (1.0 - alpha)) / (alpha - 1.0)


def pareto_E(t, alpha, restart_cost=0.0):
    p = 1.0 - t ** (-alpha)
    return pareto_emin(t, alpha) / p + restart_cost * (1.0 - p) / p


def optimal(alpha, restart_cost=0.0):
    lo, hi = math.log(1.001), math.log(2000.0)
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


def deadline_success(t, deadline=10.0, alpha=1.5):
    """P(total <= deadline) exact: full failed attempts of length t, then a
    final attempt that must finish within the remaining time."""
    p = 1.0 - t ** (-alpha)
    q = 1.0 - p
    prob = 0.0
    k = 0  # number of failed attempts before success
    while k * t < deadline:
        remain = deadline - k * t
        # success attempt finishes within min(remain, t); if remain>=t, prob p
        if remain >= t:
            prob += (q ** k) * p
        else:
            # P(X <= remain), remain may be <1 -> 0
            prob += (q ** k) * (1.0 - remain ** (-alpha) if remain > 1 else 0.0)
        k += 1
    return prob


def sim_frailty(t=3.42, reps=100000, seed=743, alpha=1.5,
                hard_prob=0.2, hard_scale=10.0):
    """Shared frailty: instance scale fixed across attempts (1 or 10).
    Restart cutoff t chosen without knowing the instance type."""
    rng = random.Random(seed)
    totals, base = [], []
    unfinished = 0
    max_attempts = 1000
    for _ in range(reps):
        scale = hard_scale if rng.random() < hard_prob else 1.0
        total = 0.0
        done = False
        for _attempt in range(max_attempts):
            x = scale * rng.random() ** (-1.0 / alpha)
            if x <= t:
                total += x
                done = True
                break
            total += t
        if not done:
            unfinished += 1
        totals.append(total)
        base.append(scale * rng.random() ** (-1.0 / alpha))
    totals.sort()
    base.sort()
    n = len(totals)
    return {
        "mean": statistics.fmean(totals),
        "se": statistics.pstdev(totals) / math.sqrt(n),
        "median": totals[n // 2],
        "p90": totals[int(0.9 * n)],
        "base_mean": statistics.fmean(base),
        "base_median": base[n // 2],
        "unfinished_frac": unfinished / reps,
    }


def sim_independent_mixture(t=3.42, reps=100000, seed=744, alpha=1.5,
                            hard_prob=0.2, hard_scale=10.0):
    """Same marginal mixture but scale redrawn every attempt (independent)."""
    rng = random.Random(seed)
    totals = []
    for _ in range(reps):
        total = 0.0
        while True:
            scale = hard_scale if rng.random() < hard_prob else 1.0
            x = scale * rng.random() ** (-1.0 / alpha)
            if x <= t:
                total += x
                break
            total += t
        totals.append(total)
    return statistics.fmean(totals), statistics.pstdev(totals) / math.sqrt(reps)


def main():
    for alpha in (1.1, 1.3, 1.5, 2.0, 2.5, 3.0):
        t, e = optimal(alpha)
        mean = alpha / (alpha - 1)
        print(f"alpha={alpha} mean={mean:.4f} t*={t:.3f} E*={e:.4f} rescue={mean/e:.4f}")
    for c in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0):
        t, e = optimal(1.5, restart_cost=c)
        print(f"restart_cost={c} t*={t:.3f} E*={e:.4f} vs_mean3={e/3:.4f}")
    t_star, _ = optimal(1.5)
    ds = deadline_success(t_star, 10.0)
    print(f"deadline10 restart t*={t_star:.3f} success={ds:.5f} fail={1-ds:.5f}")
    print(f"deadline10 no-restart success={1-10**(-1.5):.5f} fail={10**(-1.5):.5f}")
    for d in (5.0, 20.0):
        ds = deadline_success(t_star, d)
        print(f"deadline{d} restart success={ds:.5f} no-restart={1-d**(-1.5):.5f}")
    fr = sim_frailty()
    print("frailty(shared scale) " + " ".join(f"{k}={v:.4f}" for k, v in fr.items())
          + f" rescue_vs_exact_base8.4={8.4/fr['mean']:.4f}")
    fr15 = sim_frailty(t=15.0, seed=745)
    print("frailty t=15 " + " ".join(f"{k}={v:.4f}" for k, v in fr15.items())
          + f" rescue_vs_exact_base8.4={8.4/fr15['mean']:.4f}")
    im, ise = sim_independent_mixture()
    print(f"independent mixture mean={im:.4f} se={ise:.4f} rescue_vs_8.4={8.4/im:.4f}")


if __name__ == "__main__":
    main()
