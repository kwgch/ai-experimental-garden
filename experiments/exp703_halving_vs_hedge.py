#!/usr/bin/env python3
"""exp703: halving vs randomized Hedge vs uniform, realizable case.

N=1024 experts: 1 perfect, 1023 predict a fair coin each round.
Halving = majority vote among experts consistent so far.
Exact DP over k = number of surviving wrong experts (aggregate Markov chain),
plus simulation. Hedge / weighted-majority via numpy matrix sim.
"""
import math
import random
import statistics

import numpy as np

N_WRONG = 1023
T = 10000


def binom_pmf(k):
    # start at the mode to avoid subnormal underflow of 0.5**k for large k
    mode = k // 2
    log_pmf_mode = (math.lgamma(k + 1) - math.lgamma(mode + 1)
                    - math.lgamma(k - mode + 1) - k * math.log(2))
    pmf = [0.0] * (k + 1)
    pmf[mode] = math.exp(log_pmf_mode)
    for e in range(mode, k):
        pmf[e + 1] = pmf[e] * (k - e) / (e + 1)
    for e in range(mode, 0, -1):
        pmf[e - 1] = pmf[e] * e / (k - e + 1)
    return pmf


def halving_dp(kmax):
    """E[k] = expected future halving mistakes with k wrong + 1 perfect.

    e=0 is a self-loop, hence division by (1 - p0).
    """
    E = [0.0] * (kmax + 1)
    for k in range(1, kmax + 1):
        pmf = binom_pmf(k)
        p_mistake = sum(p for e, p in enumerate(pmf) if e > (k + 1) / 2)
        E[k] = (p_mistake + sum(p * E[k - e] for e, p in enumerate(pmf) if e >= 1)) \
            / (1 - pmf[0])
    return E


def random_consistent_dp(kmax):
    R = [0.0] * (kmax + 1)
    for k in range(1, kmax + 1):
        pmf = binom_pmf(k)
        R[k] = (k / (k + 1) * 0.5
                + sum(p * R[k - e] for e, p in enumerate(pmf) if e >= 1)) \
            / (1 - pmf[0])
    return R


def sim_halving(k0, reps, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(reps):
        k, mistakes = k0, 0
        while k > 0:
            e = rng.binomialvariate(k, 0.5)
            if e > (k + 1) / 2:
                mistakes += 1
            k -= e
        out.append(mistakes)
    return out


def hedge_approx(eta, n_wrong=N_WRONG):
    r = (1 + math.exp(-eta)) / 2
    return sum(0.5 * (n_wrong * r ** t) / (1 + n_wrong * r ** t)
               for t in range(10000))


def sim_hedge_wm(reps=1000, rounds=300, seed=703):
    """Wrong experts matrix (reps x 1023); perfect expert weight = 1."""
    rng = np.random.default_rng(seed)
    etas = [0.1, 1.0, 3.0]
    weights = {eta: np.ones((reps, N_WRONG)) for eta in etas}
    cum_loss = {eta: np.zeros(reps) for eta in etas}
    wm_mistakes = np.zeros(reps)
    for _ in range(rounds):
        err = rng.random((reps, N_WRONG)) < 0.5
        for eta in etas:
            w = weights[eta]
            err_w = np.where(err, w, 0.0).sum(axis=1)
            total = w.sum(axis=1) + 1.0
            cum_loss[eta] += err_w / total
            if eta == 1.0:
                correct_w = total - err_w
                wm_mistakes += (err_w > correct_w) + 0.5 * (err_w == correct_w)
            w[err] *= math.exp(-eta)
    return cum_loss, wm_mistakes


def main():
    E = halving_dp(N_WRONG)
    R = random_consistent_dp(N_WRONG)
    print(f"halving DP E[k=1023]={E[N_WRONG]:.4f} E[k=63]={E[63]:.4f} "
          f"E[k=15]={E[15]:.4f} E[k=3]={E[3]:.4f} E[k=1]={E[1]:.4f}")
    print(f"random-consistent DP E={R[N_WRONG]:.4f}")
    sim = sim_halving(N_WRONG, 20000, seed=1)
    print(f"halving sim reps20000 mean={statistics.mean(sim):.4f} "
          f"median={statistics.median(sim)} sd={statistics.pstdev(sim):.3f} "
          f"max={max(sim)} P(>=8)={sum(s >= 8 for s in sim) / len(sim):.4f}")
    sim64 = sim_halving(63, 20000, seed=2)
    print(f"halving N64 sim mean={statistics.mean(sim64):.4f} "
          f"median={statistics.median(sim64)} max={max(sim64)}")
    rng = np.random.default_rng(3)
    uniform = rng.binomial(N_WRONG * T, 0.5, size=20000) / 1024
    print(f"uniform cumloss mean={uniform.mean():.2f} median={np.median(uniform):.2f} "
          f"sd={uniform.std():.3f} analytic={N_WRONG / 1024 * 0.5 * T:.2f}")
    for eta in [0.1, 0.5, 1.0, 2.0, 3.0]:
        print(f"hedge approx eta={eta}: {hedge_approx(eta):.3f} "
              f"bound={math.log(1024) / (1 - math.exp(-eta)):.2f}")
    cum_loss, wm = sim_hedge_wm()
    for eta, v in cum_loss.items():
        print(f"hedge sim eta={eta} reps1000 T300 mean={v.mean():.3f} "
              f"median={np.median(v):.3f} sd={v.std():.3f} se={v.std() / math.sqrt(len(v)):.3f}")
    print(f"weighted-majority eta1 mistakes mean={wm.mean():.3f} "
          f"median={np.median(wm)} sd={wm.std():.3f} max={wm.max()}")
    print(f"ratio hedge_eta1/halving_DP={cum_loss[1.0].mean() / E[N_WRONG]:.3f}")


if __name__ == "__main__":
    main()
