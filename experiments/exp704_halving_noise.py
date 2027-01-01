#!/usr/bin/env python3
"""exp704 (follow-up): 5% label noise breaks hard elimination.

Perfect expert errs w.p. 0.05; 1023 wrong experts err w.p. 0.5.
Halving pool can empty -> uniform fallback (analytic) or restart.
Hedge / weighted-majority: matrix sim 300 rounds + analytic tail
(loss rate -> 0.05 once weights concentrate; wrong-weight fraction printed).
Also halving N-sweep in the realizable case.
"""
import math
import random
import statistics

import numpy as np

N_WRONG = 1023
T = 10000
NOISE = 0.05
FALLBACK_RATE = N_WRONG / 1024 * 0.5  # uniform over all experts


def halving_cycle(rng, k0=N_WRONG, noise=NOISE):
    """One halving run until pool empties. Returns (mistakes, rounds)."""
    k, perfect_alive, mistakes, rounds = k0, True, 0, 0
    while True:
        rounds += 1
        e = rng.binomialvariate(k, 0.5) if k > 0 else 0
        perfect_err = perfect_alive and rng.random() < noise
        wrong_votes = e + (1 if perfect_err else 0)
        correct_votes = (k - e) + (1 if perfect_alive and not perfect_err else 0)
        if wrong_votes > correct_votes:
            mistakes += 1
        elif wrong_votes == correct_votes:
            mistakes += 0.5
        k -= e
        if perfect_err:
            perfect_alive = False
        if k == 0 and not perfect_alive:
            return mistakes, rounds


def sim_fallback(reps=20000, seed=4):
    rng = random.Random(seed)
    losses, empty_times = [], []
    for _ in range(reps):
        mistakes, rounds = halving_cycle(rng)
        empty_times.append(rounds)
        losses.append(mistakes + FALLBACK_RATE * (T - rounds))
    return losses, empty_times


def sim_restart(reps=500, seed=5):
    rng = random.Random(seed)
    totals = []
    for _ in range(reps):
        total_mistakes, total_rounds = 0.0, 0
        while total_rounds < T:
            mistakes, rounds = halving_cycle(rng)
            total_mistakes += mistakes
            total_rounds += rounds
        # last cycle may overshoot T by <1 cycle (<0.3% of T); noted, not trimmed
        totals.append(total_mistakes * T / total_rounds)
    return totals


def sim_hedge_wm_noise(reps=1000, rounds=300, seed=704):
    rng = np.random.default_rng(seed)
    etas = [0.1, 1.0]
    weights = {eta: np.ones((reps, N_WRONG)) for eta in etas}
    perfect_w = {eta: np.ones(reps) for eta in etas}
    cum_loss = {eta: np.zeros(reps) for eta in etas}
    wm_mistakes = np.zeros(reps)
    for _ in range(rounds):
        err = rng.random((reps, N_WRONG)) < 0.5
        perfect_err = rng.random(reps) < NOISE
        for eta in etas:
            w, pw = weights[eta], perfect_w[eta]
            err_w = np.where(err, w, 0.0).sum(axis=1) + pw * perfect_err
            total = w.sum(axis=1) + pw
            cum_loss[eta] += err_w / total
            if eta == 1.0:
                wm_mistakes += (err_w > total - err_w) + 0.5 * (err_w == total - err_w)
            w[err] *= math.exp(-eta)
            perfect_w[eta] = pw * np.where(perfect_err, math.exp(-eta), 1.0)
    wrong_frac = {eta: float(np.median(weights[eta].sum(axis=1) /
                                        (weights[eta].sum(axis=1) + perfect_w[eta])))
                  for eta in etas}
    return cum_loss, wm_mistakes, wrong_frac, rounds


def sim_halving_realizable(k0, reps, seed):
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
    return statistics.mean(out)


def main():
    losses, empty = sim_fallback()
    print(f"halving+fallback reps20000 cumloss mean={statistics.mean(losses):.1f} "
          f"median={statistics.median(losses):.1f} sd={statistics.pstdev(losses):.1f}")
    print(f"pool-empty time mean={statistics.mean(empty):.2f} "
          f"median={statistics.median(empty)} p90={sorted(empty)[int(0.9 * len(empty))]}")
    restart = sim_restart()
    print(f"restart halving reps500 cumloss mean={statistics.mean(restart):.1f} "
          f"median={statistics.median(restart):.1f} sd={statistics.pstdev(restart):.1f}")
    cum_loss, wm, wrong_frac, rounds = sim_hedge_wm_noise()
    tail = NOISE * (T - rounds)
    for eta, v in cum_loss.items():
        print(f"hedge noise eta={eta} sim{rounds} mean={v.mean():.2f} "
              f"+tail{tail:.0f} total={v.mean() + tail:.1f} median_total={np.median(v) + tail:.1f} "
              f"sd={v.std():.2f} wrong_weight_frac_median={wrong_frac[eta]:.2e}")
    print(f"weighted-majority noise sim{rounds} mistakes mean={wm.mean():.2f} "
          f"+tail{tail:.0f} total={wm.mean() + tail:.1f} median_total={np.median(wm) + tail:.1f}")
    prev = None
    for n in [16, 64, 256, 1024, 4096, 16384, 65536]:
        mean = sim_halving_realizable(n - 1, 20000, seed=100 + n)
        inc = "" if prev is None else f" inc_per_doubling={(mean - prev) / 2:.3f}"
        print(f"halving realizable N={n} mean_mistakes={mean:.3f}{inc}")
        prev = mean


if __name__ == "__main__":
    main()
