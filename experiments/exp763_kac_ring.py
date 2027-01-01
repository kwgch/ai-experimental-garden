#!/usr/bin/env python3
"""exp763: Kac ring magnetization -- ensemble mean decays as lambda^t,
but typical |m| sits on a correlation floor and revives to +-1 at t=N.

Model: N sites on a ring, each edge independently a "flipper" with
probability mu (quenched). Balls all rotate one site per step; crossing
a flipper edge inverts color. Start all white (sigma=+1).
m(t) = mean_i (-1)^{#flippers in the length-t window behind site i}.
lambda = 1-2mu. E[m(t)] = lambda^t (Stosszahlansatz), but neighbouring
balls share flipper history: Cov(s_i,s_k) = lambda^{2d} - lambda^{2t}
for shift d<t, so Var(m) saturates instead of falling to 1/N.
Exactly: m(N) = (-1)^M, M = total flippers.
Annealed alternative: each ball flips iid with prob mu each step;
s_i(t) iid with P(+1)=(1+lambda^t)/2, no revival.
"""
import math
import random
import statistics


def magnetizations(flippers, ts, init=None):
    """m(t) for each t in ts, given flipper flags per edge (len N).

    Ball at site i at time t started at site i-t and crossed the t edges
    with indices i-t .. i-1 (mod N). Prefix parity makes each window O(1).
    """
    n = len(flippers)
    if init is None:
        init = [1] * n
    # parity prefix over tripled ring (window start in [0,n), length <2n)
    pref = [0] * (3 * n + 1)
    for j in range(3 * n):
        pref[j + 1] = pref[j] + (1 if flippers[j % n] else 0)
    out = {}
    for t in ts:
        tt = t % (2 * n) if t else 0
        total = 0
        for i in range(n):
            start = (i - t) % n
            flips = pref[start + tt] - pref[start]
            s = -1 if flips % 2 else 1
            total += init[(i - t) % n] * s
        out[t] = total / n
    return out


def analytic_sd(n, mu, t):
    """sd of m(t) over iid flipper placements, t < n/2, all-white init."""
    lam = 1 - 2 * mu
    var = (1 - lam ** (2 * t)) + 2 * sum(
        lam ** (2 * d) - lam ** (2 * t) for d in range(1, t))
    return math.sqrt(var / n)


def simulate(n, mu, reps, ts, seed):
    rng = random.Random(seed)
    acc = {t: [] for t in ts}
    m_even = 0
    for _ in range(reps):
        flippers = [rng.random() < mu for _ in range(n)]
        if sum(flippers) % 2 == 0:
            m_even += 1
        ms = magnetizations(flippers, ts)
        for t in ts:
            acc[t].append(ms[t])
    return acc, m_even / reps


def annealed(n, mu, reps, ts, seed):
    """Annealed alternative marginals: s_i(t) iid, P(+1)=(1+lambda^t)/2."""
    rng = random.Random(seed)
    lam = 1 - 2 * mu
    acc = {}
    for t in ts:
        p = (1 + lam ** t) / 2
        acc[t] = [(2 * sum(1 for _ in range(n) if rng.random() < p) - n) / n
                  for _ in range(reps)]
    return acc


def summarize(label, vals):
    mean = statistics.fmean(vals)
    sd = statistics.pstdev(vals)
    med_abs = statistics.median(abs(v) for v in vals)
    se = sd / math.sqrt(len(vals))
    print(f"{label}: mean={mean:.4f} (SE {se:.4f}) sd={sd:.4f} "
          f"median|m|={med_abs:.4f} mean|m|={statistics.fmean(abs(v) for v in vals):.4f}")
    return mean, sd, med_abs


def main():
    n, mu, reps = 200, 0.1, 2000
    ts = [5, 10, 20, 40, 190, 200]
    acc, frac_even = simulate(n, mu, reps, ts, seed=763)
    print(f"quenched N={n} mu={mu} reps={reps} frac M even={frac_even:.4f}")
    for t in ts:
        summarize(f"  t={t} (lambda^t={0.8 ** t:.4f}, analytic sd="
                  f"{analytic_sd(n, mu, min(t, n - t)):.4f})", acc[t])
    print(f"  |m(200)| all exactly 1: {all(abs(v) == 1.0 for v in acc[200])}")
    ann = annealed(n, mu, reps, [20, 200], seed=764)
    print("annealed alternative:")
    for t in (20, 200):
        summarize(f"  t={t}", ann[t])
    sd_q = statistics.pstdev(acc[20])
    sd_a = statistics.pstdev(ann[20])
    print(f"  sd ratio quenched/annealed t=20: {sd_q / sd_a:.3f}")
    acc25, _ = simulate(n, 0.25, reps, [20, 200], seed=765)
    print("robustness mu=0.25:")
    summarize("  t=20", acc25[20])
    print(f"  |m(200)| all exactly 1: {all(abs(v) == 1.0 for v in acc25[200])}")


if __name__ == "__main__":
    main()
