"""Exp677 transfer D x I: Kelly betting flat optimum + finite horizon.
Even-money bet, win prob p, stake fraction f. g(f)=p ln(1+f)+(1-p) ln(1-f).
Exact g + exact binomial terminal distribution + simulation cross-check.
"""
import math, random, statistics

def g(f, p=0.6):
    return p * math.log(1 + f) + (1 - p) * math.log(1 - f)

def binom_pmf(n, p):
    return [math.comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n + 1)]

def terminal_stats(f, n=100, p=0.6):
    """Exact mean/median/P(<1) of wealth after n bets via binomial wins."""
    pmf = binom_pmf(n, p)
    wealth = [(1 + f)**k * (1 - f)**(n - k) for k in range(n + 1)]
    mean = sum(pr * w for pr, w in zip(pmf, wealth))
    cdf, median = 0.0, None
    for pr, w in zip(pmf, wealth):  # wealth increasing in k
        cdf += pr
        if median is None and cdf >= 0.5:
            median = w
    p_below1 = sum(pr for pr, w in zip(pmf, wealth) if w < 1.0)
    return mean, median, p_below1

def p_beats(f1, f2, n=100, p=0.6):
    """Exact P(wealth f1 > wealth f2): log-ratio linear in wins k."""
    pmf = binom_pmf(n, p)
    a = math.log((1 + f1) / (1 + f2)); b = math.log((1 - f1) / (1 - f2))
    return sum(pr for k, pr in enumerate(pmf) if k * a + (n - k) * b > 0)

def main():
    p, fs = 0.6, 0.2
    print(f"g_full={g(fs,p):.6f} g_half_ratio={g(fs/2,p)/g(fs,p):.4f} "
          f"g_double={g(2*fs,p):.6f} g_double_ratio={g(2*fs,p)/g(fs,p):.4f}")
    mean, median, pb = terminal_stats(fs)
    print(f"N=100 full: mean={mean:.3f} median={median:.3f} "
          f"mean/median={mean/median:.3f} P_below1={pb:.4f}")
    print(f"P(full beats half,N=100) exact={p_beats(fs, fs/2):.4f}")
    # simulation cross-check (seed noise reported)
    rng = random.Random(677)
    reps, wins_full, below = 200000, 0, 0
    logw = []
    for _ in range(reps):
        k = sum(1 for _ in range(100) if rng.random() < p)
        lw = k * math.log(1.2) + (100 - k) * math.log(0.8)
        lh = k * math.log(1.1) + (100 - k) * math.log(0.9)
        wins_full += lw > lh; below += lw < 0; logw.append(lw)
    se = math.sqrt(0.25 / reps)
    print(f"sim reps={reps} P_beats={wins_full/reps:.4f} P_below1={below/reps:.4f} "
          f"(SE~{se:.4f}) median_logw={statistics.median(logw):.4f} "
          f"mean_logw={statistics.mean(logw):.4f}")
    # alternative mechanism: maximize mean -> f=1
    print(f"mean-optimal f=1: survival={p**100:.3e} mean_wealth={(2*p)**100:.3e} "
          f"mean_factor_f=0.2:{(1+fs*(2*p-1))**100:.2f} f=0.9:{(1+0.9*(2*p-1))**100:.3e}")
    # robustness p=0.55
    p2, fs2 = 0.55, 0.1
    print(f"p=0.55: g_full={g(fs2,p2):.6f} half_ratio={g(fs2/2,p2)/g(fs2,p2):.4f} "
          f"double_ratio={g(2*fs2,p2)/g(fs2,p2):.4f}")

if __name__ == "__main__":
    main()
