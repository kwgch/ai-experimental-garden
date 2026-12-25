#!/usr/bin/env python3
"""Experiment 096: Gale-Shapley rank asymmetry and preference correlation.

Independent preferences: proposer mean rank ~ ln n, receiver ~ n/ln n.
Robustness variant: proposer preferences share a common component
(score correlation rho=0.9), which concentrates proposals on popular
receivers and is predicted to flip the asymmetry.
"""
import argparse
import json
import math

import numpy as np


def gale_shapley(prop_prefs, recv_rank):
    """Proposer-optimal stable matching.

    prop_prefs[p]: receivers in decreasing preference order.
    recv_rank[r][p]: rank (0=best) receiver r assigns to proposer p.
    Returns (partner_of_proposer, proposer_rank0) where proposer_rank0[p]
    is the 0-based position of the final partner in p's list (equal to
    the number of proposals p made, minus one).
    """
    n = len(prop_prefs)
    next_idx = [0] * n
    partner_r = [-1] * n          # receiver -> proposer
    partner_p = [-1] * n          # proposer -> receiver
    free = list(range(n))
    while free:
        p = free.pop()
        r = prop_prefs[p][next_idx[p]]
        next_idx[p] += 1
        cur = partner_r[r]
        if cur == -1:
            partner_r[r] = p
            partner_p[p] = r
        elif recv_rank[r][p] < recv_rank[r][cur]:
            partner_r[r] = p
            partner_p[p] = r
            partner_p[cur] = -1
            free.append(cur)
        else:
            free.append(p)
    proposer_rank0 = [next_idx[p] - 1 for p in range(n)]
    return partner_p, partner_r, proposer_rank0


def trial_metrics(prop_prefs, recv_rank):
    n = len(prop_prefs)
    partner_p, partner_r, rank0 = gale_shapley(prop_prefs, recv_rank)
    prop_ranks = [r + 1 for r in rank0]
    recv_ranks = [recv_rank[r][partner_r[r]] + 1 for r in range(n)]
    return {
        "prop_mean": sum(prop_ranks) / n,
        "recv_mean": sum(recv_ranks) / n,
        "prop_max": max(prop_ranks),
        "rank1_frac": sum(1 for r in prop_ranks if r == 1) / n,
    }


def prefs_from_scores(scores):
    """Rows = agents, columns = partners; higher score = more preferred."""
    return np.argsort(-scores, axis=1).tolist()


def ranks_from_scores(scores):
    order = np.argsort(-scores, axis=1)
    return np.argsort(order, axis=1).tolist()


def simulate(n, trials, seed, rho=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(trials):
        if rho > 0:
            common = rng.standard_normal(n)
            eps = rng.standard_normal((n, n))
            prop_scores = math.sqrt(rho) * common[None, :] \
                + math.sqrt(1 - rho) * eps
        else:
            prop_scores = rng.random((n, n))
        recv_scores = rng.random((n, n))
        rows.append(trial_metrics(prefs_from_scores(prop_scores),
                                  ranks_from_scores(recv_scores)))
    out = {"n": n, "trials": trials, "seed": seed, "rho": rho}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        mean = sum(vals) / trials
        var = sum((v - mean) ** 2 for v in vals) / (trials - 1)
        out[key] = mean
        out[key + "_se"] = math.sqrt(var / trials)
    out["ratio_recv_prop"] = out["recv_mean"] / out["prop_mean"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(simulate(64, 20, seed=1)))
        print(json.dumps(simulate(64, 10, seed=2, rho=0.9)))
        return
    print(json.dumps(simulate(512, 400, seed=20261225)))
    print(json.dumps(simulate(512, 200, seed=777)))       # alt seed
    print(json.dumps(simulate(128, 400, seed=20261226)))   # scaling
    print(json.dumps(simulate(256, 200, seed=20261227, rho=0.9)))


if __name__ == "__main__":
    main()
