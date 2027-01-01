#!/usr/bin/env python3
"""exp795: large-deviation tail of Bin(100, 0.5) at a=0.7.

Chernoff bound exp(-n D(a||p)) gets the log-rate right but misses a
Bahadur-Rao prefactor ~ sqrt(2 pi n a(1-a)) / (geometric tail sum).
Conditional on the rare event, the median excess is pinned at 0 (atom at
the threshold) while the mean excess is geometric-scale < 1.
Alternative mechanisms: Hoeffding bound, Gaussian (continuity-corrected),
exponential-tilting importance sampling vs naive Monte Carlo.
Robustness: p=0.1, a=0.3.
"""
import math
import random
import statistics


def logpmf(n, p, k):
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log(1 - p))


def tail_exact(n, p, kmin):
    """P(S >= kmin) for S ~ Bin(n, p), via log-sum-exp. Also conditional stats."""
    logs = [logpmf(n, p, k) for k in range(kmin, n + 1)]
    m = max(logs)
    weights = [math.exp(x - m) for x in logs]
    total = sum(weights)
    prob = math.exp(m) * total
    cond_mean_excess = sum(w * i for i, w in enumerate(weights)) / total
    atom = weights[0] / total
    cum = 0.0
    cond_median_excess = 0
    for i, w in enumerate(weights):
        cum += w / total
        if cum >= 0.5:
            cond_median_excess = i
            break
    return prob, cond_mean_excess, cond_median_excess, atom


def rel_entropy(a, p):
    return a * math.log(a / p) + (1 - a) * math.log((1 - a) / (1 - p))


def chernoff(n, p, a):
    return math.exp(-n * rel_entropy(a, p))


def hoeffding(n, p, a):
    return math.exp(-2 * n * (a - p) ** 2)


def gauss_cc(n, p, a):
    mu, sd = n * p, math.sqrt(n * p * (1 - p))
    z = (a * n - 0.5 - mu) / sd
    return 0.5 * math.erfc(z / math.sqrt(2))


def mc_naive_and_is(n=100, p=0.5, a=0.7, reps=200000, seed=795):
    rng = random.Random(seed)
    kmin = int(round(a * n))
    hits = sum(1 for _ in range(reps)
               if rng.binomialvariate(n, p) >= kmin)
    # exponential tilting to q=a: estimator = 1{S>=kmin} * LR(S)
    q = a
    log_lr_per = math.log(p / q) - math.log((1 - p) / (1 - q))
    log_lr0 = n * math.log((1 - p) / (1 - q))
    ests = []
    for _ in range(reps):
        s = rng.binomialvariate(n, q)
        ests.append(math.exp(log_lr0 + s * log_lr_per) if s >= kmin else 0.0)
    is_mean = statistics.fmean(ests)
    is_sd = statistics.pstdev(ests)
    return hits, is_mean, is_sd / is_mean


def main():
    for a in (0.6, 0.7, 0.8, 0.9):
        prob, cmean, cmed, atom = tail_exact(100, 0.5, int(round(a * 100)))
        ch, ho, ga = chernoff(100, 0.5, a), hoeffding(100, 0.5, a), gauss_cc(100, 0.5, a)
        print(f"a={a} exact={prob:.6g} chernoff={ch:.6g} ratio={ch/prob:.3f} "
              f"hoeffding/exact={ho/prob:.3f} gauss/exact={ga/prob:.3f} "
              f"cond_mean_excess={cmean:.4f} cond_median_excess={cmed} atom={atom:.4f} "
              f"-lnP/n={-math.log(prob)/100:.5f} D={rel_entropy(a,0.5):.5f}")
    prob, cmean, cmed, atom = tail_exact(100, 0.1, 30)
    ch = chernoff(100, 0.1, 0.3)
    print(f"robust p=0.1 a=0.3 exact={prob:.6g} chernoff={ch:.6g} ratio={ch/prob:.3f} "
          f"cond_mean_excess={cmean:.4f} cond_median_excess={cmed} atom={atom:.4f}")
    hits, is_mean, is_cv = mc_naive_and_is()
    exact = tail_exact(100, 0.5, 70)[0]
    print(f"mc reps=200000 naive_hits={hits} naive_est={hits/200000:.6g} "
          f"is_est={is_mean:.6g} is_cv={is_cv:.3f} is_rel_err={is_mean/exact-1:+.4f} "
          f"is_rel_se={is_cv/math.sqrt(200000):.5f}")


if __name__ == "__main__":
    main()
