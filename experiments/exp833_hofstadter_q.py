"""exp833 transfer D x F: Hofstadter Q-sequence fluctuations.

Q(1)=Q(2)=1, Q(n)=Q(n-Q(n-1))+Q(n-Q(n-2)).
Linearisation around Q(n)=n/2: eps_n + (eps_{n-1}+eps_{n-2})/2 = eta_n,
eta = eps at two half-scale indices.  Stationary approx gives lag-1
autocorrelation -1/3; variance balance (2/3)s(n)^2 = 2 s(n/2)^2 gives
s(n) ~ n^beta, beta = log2(3)/2 = 0.792.
Alternative mechanism: iid normal eps with matched sd (rho1 ~ 0).
"""
import math
import random
import statistics


def q_sequence(n_max):
    """Q[1..n_max] as a list with Q[0] unused (0)."""
    q = [0] * (n_max + 1)
    if n_max >= 1:
        q[1] = 1
    if n_max >= 2:
        q[2] = 1
    for n in range(3, n_max + 1):
        q[n] = q[n - q[n - 1]] + q[n - q[n - 2]]
    return q


def q_bruteforce(n_max):
    """Independent recursive implementation with memo dict."""
    memo = {1: 1, 2: 1}

    def q(n):
        if n not in memo:
            memo[n] = q(n - q(n - 1)) + q(n - q(n - 2))
        return memo[n]

    return [0] + [q(n) for n in range(1, n_max + 1)]


def block_stats(q, lo, hi):
    """Stats for n in (lo, hi]."""
    ratios = [q[n] / n for n in range(lo + 1, hi + 1)]
    eps = [q[n] - n / 2 for n in range(lo + 1, hi + 1)]
    m = statistics.fmean(eps)
    sd = statistics.pstdev(eps)
    rho1 = (sum((eps[i] - m) * (eps[i + 1] - m) for i in range(len(eps) - 1))
            / sum((e - m) ** 2 for e in eps))
    skew = statistics.fmean([(e - m) ** 3 for e in eps]) / sd ** 3
    kurt = statistics.fmean([(e - m) ** 4 for e in eps]) / sd ** 4 - 3
    return {
        "lo": lo, "hi": hi, "count": len(eps),
        "mean_ratio": statistics.fmean(ratios),
        "median_ratio": statistics.median(ratios),
        "mean_eps": m, "median_eps": statistics.median(eps),
        "sd_eps": sd, "rho1": rho1, "skew": skew, "excess_kurt": kurt,
        "frac_pos": sum(1 for e in eps if e > 0) / len(eps),
        "max_abs_eps": max(abs(e) for e in eps),
        "max_over_sd": max(abs(e) for e in eps) / sd,
        "frac_far": sum(1 for n in range(lo + 1, hi + 1)
                        if abs(q[n] - n / 2) > 0.05 * n) / len(eps),
        "min_ratio": min(ratios), "max_ratio": max(ratios),
    }


def iid_alternative(sd, count=100000, seed=833):
    rng = random.Random(seed)
    eps = [rng.gauss(0, sd) for _ in range(count)]
    m = statistics.fmean(eps)
    s = statistics.pstdev(eps)
    rho1 = (sum((eps[i] - m) * (eps[i + 1] - m) for i in range(count - 1))
            / sum((e - m) ** 2 for e in eps))
    return {"rho1": rho1, "max_over_sd": max(abs(e) for e in eps) / s,
            "sd": s}


def summarize(n_max=200000):
    q = q_sequence(n_max)
    half = n_max // 2
    main = block_stats(q, half, n_max)
    quarters = [block_stats(q, half + i * (n_max - half) // 4,
                            half + (i + 1) * (n_max - half) // 4)
                for i in range(4)]
    alt = iid_alternative(main["sd_eps"])
    return {"main": main, "quarters": quarters, "alt": alt,
            "quarter_mean_range": (max(x["mean_ratio"] for x in quarters)
                                   - min(x["mean_ratio"] for x in quarters))}


if __name__ == "__main__":
    r = summarize()
    m = r["main"]
    print(f"block (100000,200000] mean_ratio={m['mean_ratio']:.6f} "
          f"median_ratio={m['median_ratio']:.6f}")
    print(f"eps mean={m['mean_eps']:.3f} median={m['median_eps']:.3f} "
          f"sd={m['sd_eps']:.3f} rho1={m['rho1']:.4f} skew={m['skew']:.4f} "
          f"excess_kurt={m['excess_kurt']:.4f}")
    print(f"frac_pos={m['frac_pos']:.4f} max_abs={m['max_abs_eps']:.1f} "
          f"max/sd={m['max_over_sd']:.3f} frac_far={m['frac_far']:.6f}")
    print(f"ratio range [{m['min_ratio']:.6f},{m['max_ratio']:.6f}]")
    for i, qq in enumerate(r["quarters"]):
        print(f"quarter{i} mean_ratio={qq['mean_ratio']:.6f} "
              f"sd_eps={qq['sd_eps']:.2f} rho1={qq['rho1']:.4f}")
    print(f"quarter_mean_range={r['quarter_mean_range']:.6f}")
    a = r["alt"]
    print(f"iid alt rho1={a['rho1']:.4f} max/sd={a['max_over_sd']:.3f} "
          f"sd={a['sd']:.3f}")
    print(f"beta_linearised={math.log2(3)/2:.4f}")
