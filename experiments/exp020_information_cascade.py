#!/usr/bin/env python3
"""Experiment 020: can a minority of strong signals break an information cascade?

Sequential Bayesian agents observe only previous actions, not private signals
or (in the mixed condition) signal strength. Classic condition: everyone has
signal accuracy q=0.6. Mixed condition: 90% weak (q=0.6), 10% strong
(q=0.9); each agent knows only its own type, observers know the mixture and
update the public log-odds exactly.

Metrics per condition: fraction whose 200th action matches the true state,
mean number of agents whose action depends on their private signal, and
(mixed) recovery rate after a wrong cascade (public log-odds for the true
state first reaching -0.81).
"""
import math
import random

N_AGENTS = 200
TRIALS = 8000
SEEDS = (20261227, 20261228)
EPS = 1e-12

CLASSIC = ((1.0, 0.6),)
MIXED = ((0.9, 0.6), (0.1, 0.9))


def _prepare(types):
    """(weight, q, log-likelihood-ratio of a signal) per type."""
    return tuple((w, q, math.log(q / (1.0 - q))) for w, q in types)


def _acts_one(log_odds, signal, llr):
    """True if an agent with this public log-odds and signal acts 1.

    Ties follow the private signal.
    """
    score = log_odds + signal * llr
    if score > EPS:
        return True
    if score < -EPS:
        return False
    return signal > 0


def action_probs(log_odds, types):
    """(P(action=1|theta=1), P(action=1|theta=0)) at public log_odds."""
    p1 = p0 = 0.0
    for w, q, llr in _prepare(types):
        if _acts_one(log_odds, +1, llr):
            p1 += w * q
            p0 += w * (1.0 - q)
        if _acts_one(log_odds, -1, llr):
            p1 += w * (1.0 - q)
            p0 += w * q
    return p1, p0


def is_informative(log_odds, q):
    """True if this agent's action would flip with its private signal."""
    llr = math.log(q / (1.0 - q))
    return _acts_one(log_odds, +1, llr) != _acts_one(log_odds, -1, llr)


def simulate(rng, types, n_agents=N_AGENTS):
    """One run. Returns (final_action_correct, informative_count, wrong_cascade)."""
    prepared = _prepare(types)
    theta = 1 if rng.random() < 0.5 else 0
    log_odds = 0.0  # public log P(theta=1)/P(theta=0)
    informative = 0
    wrong_cascade = False
    action = theta
    for _ in range(n_agents):
        # Draw this agent's type and private signal.
        r = rng.random()
        acc = 0.0
        q = llr = None
        for w, tq, tllr in prepared:
            acc += w
            if r < acc:
                q, llr = tq, tllr
                break
        if q is None:  # floating-point tail
            _, q, llr = prepared[-1]
        signal = theta if rng.random() < q else 1 - theta
        s = 1 if signal == 1 else -1
        if _acts_one(log_odds, +1, llr) != _acts_one(log_odds, -1, llr):
            informative += 1
        action = 1 if _acts_one(log_odds, s, llr) else 0
        # Observers update public log-odds from the action alone.
        p1 = p0 = 0.0
        for w, tq, tllr in prepared:
            if _acts_one(log_odds, +1, tllr):
                p1 += w * tq
                p0 += w * (1.0 - tq)
            if _acts_one(log_odds, -1, tllr):
                p1 += w * (1.0 - tq)
                p0 += w * tq
        if action == 0:
            p1, p0 = 1.0 - p1, 1.0 - p0
        log_odds += math.log(max(p1, 1e-300) / max(p0, 1e-300))
        log_odds_true = log_odds if theta == 1 else -log_odds
        if log_odds_true <= -0.81:
            wrong_cascade = True
    return action == theta, informative, wrong_cascade


def run_condition(types, trials, seed):
    rng = random.Random(seed)
    correct = informative = wrong = recovered = 0
    informative_sq = 0
    for _ in range(trials):
        ok, inf, wc = simulate(rng, types)
        correct += ok
        informative += inf
        informative_sq += inf * inf
        if wc:
            wrong += 1
            recovered += ok
    mean_inf = informative / trials
    var_inf = informative_sq / trials - mean_inf ** 2
    return {
        "final_correct": correct / trials,
        "final_correct_se": math.sqrt(
            (correct / trials) * (1 - correct / trials) / trials),
        "informative_mean": mean_inf,
        "informative_se": math.sqrt(max(var_inf, 0.0) / trials),
        "wrong_cascade_rate": wrong / trials,
        "recovery_rate": (recovered / wrong) if wrong else None,
        "recovery_se": (math.sqrt((recovered / wrong)
                                  * (1 - recovered / wrong) / wrong)
                        if wrong else None),
        "wrong_n": wrong,
    }


def main():
    for name, types in (("classic q=0.6", CLASSIC),
                        ("mixed weak0.6/strong0.9", MIXED)):
        for seed in SEEDS:
            r = run_condition(types, TRIALS, seed)
            print(f"{name} seed={seed} trials={TRIALS}")
            print(f"  final_correct={r['final_correct']:.4f} "
                  f"(SE {r['final_correct_se']:.4f})")
            print(f"  informative_mean={r['informative_mean']:.3f} "
                  f"(SE {r['informative_se']:.3f})")
            print(f"  wrong_cascade_rate={r['wrong_cascade_rate']:.4f} "
                  f"(n={r['wrong_n']})")
            if r["recovery_rate"] is not None:
                print(f"  recovery_rate={r['recovery_rate']:.4f} "
                      f"(SE {r['recovery_se']:.4f})")


if __name__ == "__main__":
    main()
