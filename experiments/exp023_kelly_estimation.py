#!/usr/bin/env python3
"""Experiment 023: does estimation error wipe out the Kelly edge?

True win probability p=0.6, even-money payoff. A bettor estimates p from
m pilot flips, sets the plug-in Kelly fraction f_hat = min(0.95, max(0, 2*p_hat-1))  [cap: uncapped plug-in bets
all-in when k=m, making E[g] = -inf; at m>=20 the cap changes E[g]
by <3e-5 since P(k=m)=0.6**20 ~= 3.7e-5]
(possibly shrunk by lambda), then bets. The true expected log growth is
g(f) = p*log(1+f) + (1-p)*log(1-f), maximised at f*=0.2 with g*=0.0201.

All headline quantities are exact averages over the binomial distribution
of the pilot wins k ~ Bin(m, p):
  E[g(lambda*f_hat)],  P(g(f_hat) < 0),  optimal lambda,
  P(final wealth < 1 after 1000 bets) averaged over pilot and path
  (path wins W ~ Bin(1000, p); wealth depends only on W).
A Monte Carlo over bettors cross-checks the exact E[g] for m=20.
"""
import math
import random

P = 0.6
SEED = 20261229
N_BETS = 1000


def g(f, p=P):
    if f <= 0.0:
        return 0.0
    if f >= 1.0:
        return float("-inf")
    return p * math.log1p(f) + (1.0 - p) * math.log1p(-f)


def binom_pmf(k, n, p):
    return math.exp(math.lgamma(n + 1) - math.lgamma(k + 1)
                    - math.lgamma(n - k + 1)
                    + k * math.log(p) + (n - k) * math.log(1.0 - p))


F_CAP = 0.95


def f_hat(k, m):
    return min(F_CAP, max(0.0, 2.0 * k / m - 1.0))


def expected_g(m, lam=1.0):
    return sum(binom_pmf(k, m, P) * g(lam * f_hat(k, m))
               for k in range(m + 1))


def frac_negative_g(m, lam=1.0):
    return sum(binom_pmf(k, m, P) for k in range(m + 1)
               if g(lam * f_hat(k, m)) < 0.0)


def optimal_lambda(m):
    best_lam, best_val = 0.0, float("-inf")
    for i in range(101):
        lam = i / 100.0
        val = expected_g(m, lam)
        if val > best_val:
            best_lam, best_val = lam, val
    return best_lam, best_val


def prob_wealth_below(f, n=N_BETS):
    """P(wealth < 1) for fixed fraction f over n bets, exact in W."""
    if f <= 0.0:
        return 0.0
    # wealth<1  <=>  W*log(1+f) + (n-W)*log(1-f) < 0
    #           <=>  W < n * (-log(1-f)) / (log(1+f) - log(1-f))
    thr = n * (-math.log1p(-f)) / (math.log1p(f) - math.log1p(-f))
    w_max = math.ceil(thr) - 1  # largest integer W with W < thr
    if w_max < 0:
        return 0.0
    return sum(binom_pmf(w, n, P) for w in range(min(w_max, n) + 1))


def prob_final_below(m, lam=1.0, n=N_BETS):
    return sum(binom_pmf(k, m, P) * prob_wealth_below(lam * f_hat(k, m), n)
               for k in range(m + 1))


def simulate_expected_g(m, lam=1.0, bettors=200_000, seed=SEED):
    rng = random.Random(seed)
    total = 0.0
    total2 = 0.0
    for _ in range(bettors):
        k = sum(1 for _ in range(m) if rng.random() < P)
        val = g(lam * f_hat(k, m))
        total += val
        total2 += val * val
    mean = total / bettors
    var = total2 / bettors - mean * mean
    return mean, math.sqrt(var / bettors)


def main():
    print(f"oracle f*=0.2 g*={g(0.2):.6f}  g(0.1)={g(0.1):.6f} "
          f"g(0.3)={g(0.3):.6f} g(0.4)={g(0.4):.6f}")
    for m in (5, 20, 100, 500):
        lam_opt, val_opt = optimal_lambda(m)
        print(f"m={m}: E[g] plug-in={expected_g(m):.6f} "
              f"half={expected_g(m, 0.5):.6f} "
              f"optimal lambda={lam_opt:.2f} E[g]={val_opt:.6f} "
              f"frac g<0={frac_negative_g(m):.4f} "
              f"P(final<1) plug-in={prob_final_below(m):.4f} "
              f"half={prob_final_below(m, 0.5):.4f}")
    mean, se = simulate_expected_g(20)
    print(f"MC cross-check m=20 plug-in: mean={mean:.6f} SE={se:.6f} "
          f"exact={expected_g(20):.6f}")


if __name__ == "__main__":
    main()
