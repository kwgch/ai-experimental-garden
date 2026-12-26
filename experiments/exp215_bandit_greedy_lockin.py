"""exp215: multi-armed bandit, pure greedy lock-in vs Thompson/UCB/eps.

Centre check: K arms, T pulls per trial; regret = sum over pulls of
(best mean - chosen arm mean), a sum of bounded per-step gaps, so the
mean across trials is the right summary, but greedy regret is bimodal
(locked trials ~0.1*T, others ~0) so median and lock rate are reported
separately. SE across independent trials.
Alternatives: (i) greedy regret is logarithmic like the others,
(ii) UCB1 beats Thompson (its bonus constant is not costly),
(iii) eps-greedy regret is dominated by estimation error not the
exploration rate.
Robustness: K=10 Thompson; Gaussian arms with known-variance Thompson.
"""
import sys

import numpy as np


def run_bernoulli(policy, p, T, trials, rng, eps=0.1, checkpoints=(1000,)):
    """Vectorised over trials. p: arm means, arm 0 is best.
    Returns dict with regret at checkpoints, final suboptimal-pull
    fraction in second half, total regret per trial."""
    K = len(p)
    p = np.asarray(p, dtype=float)
    counts = np.zeros((trials, K))
    sums = np.zeros((trials, K))
    regret = np.zeros(trials)
    regret_at = {}
    sub_second = np.zeros(trials)
    rows = np.arange(trials)
    # initialisation: pull each arm once (counts toward regret)
    t = 0
    for a in range(K):
        r = (rng.random(trials) < p[a]).astype(float)
        counts[:, a] += 1
        sums[:, a] += r
        regret += p[0] - p[a]
        t += 1
    alpha = 1.0 + sums
    beta = 1.0 + counts - sums
    while t < T:
        means = sums / counts
        if policy == "greedy":
            # random tie-break via tiny jitter
            choice = np.argmax(means + rng.random((trials, K)) * 1e-9, axis=1)
        elif policy == "eps":
            choice = np.argmax(means + rng.random((trials, K)) * 1e-9, axis=1)
            explore = rng.random(trials) < eps
            choice = np.where(explore, rng.integers(0, K, trials), choice)
        elif policy == "ucb":
            bonus = np.sqrt(2.0 * np.log(t) / counts)
            choice = np.argmax(means + bonus, axis=1)
        elif policy == "thompson":
            samples = rng.beta(alpha, beta)
            choice = np.argmax(samples, axis=1)
        else:
            raise ValueError(policy)
        r = (rng.random(trials) < p[choice]).astype(float)
        counts[rows, choice] += 1
        sums[rows, choice] += r
        alpha[rows, choice] += r
        beta[rows, choice] += 1.0 - r
        regret += p[0] - p[choice]
        if t >= T // 2:
            sub_second += (choice != 0)
        t += 1
        if t in checkpoints:
            regret_at[t] = regret.copy()
    return {"regret": regret, "regret_at": regret_at,
            "sub_frac_second": sub_second / (T - T // 2),
            "counts": counts}


def run_gaussian_thompson(mu, sigma, T, trials, rng):
    K = len(mu)
    mu = np.asarray(mu, dtype=float)
    counts = np.zeros((trials, K))
    sums = np.zeros((trials, K))
    regret = np.zeros(trials)
    rows = np.arange(trials)
    t = 0
    for a in range(K):
        r = rng.normal(mu[a], sigma, trials)
        counts[:, a] += 1
        sums[:, a] += r
        regret += mu[0] - mu[a]
        t += 1
    while t < T:
        # prior N(0,1), known variance sigma^2
        post_var = 1.0 / (1.0 + counts / sigma**2)
        post_mean = post_var * (sums / sigma**2)
        samples = rng.normal(post_mean, np.sqrt(post_var))
        choice = np.argmax(samples, axis=1)
        r = rng.normal(mu[choice], sigma)
        counts[rows, choice] += 1
        sums[rows, choice] += r
        regret += mu[0] - mu[choice]
        t += 1
    return regret


def summ(name, regret):
    se = regret.std(ddof=1) / np.sqrt(len(regret))
    print(f"{name}: regret mean={regret.mean():.2f} SE={se:.2f} "
          f"median={np.median(regret):.2f} sd={regret.std(ddof=1):.2f}",
          flush=True)
    return regret.mean()


def main():
    smoke = "--smoke" in sys.argv
    T = 1000 if smoke else 10000
    trials = 400 if smoke else 4000
    p = [0.6, 0.5]
    for policy in ["greedy", "eps", "ucb", "thompson"]:
        rng = np.random.default_rng(215001)
        out = run_bernoulli(policy, p, T, trials, rng,
                            checkpoints=(1000,))
        summ(policy, out["regret"])
        if policy == "greedy":
            lock = (out["sub_frac_second"] > 0.95).mean()
            lock_best = (out["sub_frac_second"] < 0.05).mean()
            print(f"greedy lock_sub={lock:.4f} lock_best={lock_best:.4f} "
                  f"regret1000={out['regret_at'][1000].mean():.2f} "
                  f"ratio={out['regret'].mean()/out['regret_at'][1000].mean():.3f}",
                  flush=True)
        if policy == "thompson":
            print(f"thompson regret1000={out['regret_at'][1000].mean():.2f} "
                  f"ratio={out['regret'].mean()/out['regret_at'][1000].mean():.3f}",
                  flush=True)
            rng2 = np.random.default_rng(215002)
            out2 = run_bernoulli(policy, p, T, trials // 2, rng2)
            summ("thompson seed2", out2["regret"])
    # robustness K=10 Thompson
    rng = np.random.default_rng(215003)
    out = run_bernoulli("thompson", [0.6] + [0.5] * 9, T,
                        trials // 2, rng)
    summ("thompson K10", out["regret"])
    # robustness Gaussian Thompson
    rng = np.random.default_rng(215004)
    reg = run_gaussian_thompson([0.1, 0.0], 1.0, T, trials // 2, rng)
    summ("thompson gaussian", reg)


if __name__ == "__main__":
    main()
