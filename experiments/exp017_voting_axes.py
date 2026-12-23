#!/usr/bin/env python3
"""Experiment 017: do voting aggregation axes separate with signal strength?

Cross-domain step (theme 2, evaluation axes; theme 1 flavour): Borda,
Copeland, Plurality and Condorcet are four "evaluation axes" over the
same ballots. Earlier Garden results say axis agreement is a property
of the population / projection, not of the axes alone (exp002/004/009).
Here the population knob is signal-to-noise: candidate qualities
q_i = -0.3*i (i=0..6), 51 voters with utility q_i + N(0, sigma),
sigma in {0.3, 1.0, 3.0}, 3000 trials each, seed 20261224.
Winner ties break to the lowest index (highest quality) -- a stated
bias, identical for every axis. Rates carry binomial standard errors
(trials are independent), which is the noise scale for headline claims.
"""
import json
import math
import random

M = 7
VOTERS = 51
SPACING = 0.3
SIGMAS = (0.3, 1.0, 3.0)
TRIALS = 3000
SEED = 20261224


def argmax_lowest(scores):
    best = max(scores)
    return scores.index(best)


def analyze_ballots(ballots, m):
    """ballots: list of rankings, each a permutation of range(m),
    best first. Returns dict of winners and Condorcet winner/None."""
    borda = [0] * m
    plurality = [0] * m
    # pairwise[i][j] = voters preferring i over j
    pairwise = [[0] * m for _ in range(m)]
    for ranking in ballots:
        plurality[ranking[0]] += 1
        pos = [0] * m
        for rank, cand in enumerate(ranking):
            borda[cand] += m - 1 - rank
            pos[cand] = rank
        for i in range(m):
            for j in range(m):
                if i != j and pos[i] < pos[j]:
                    pairwise[i][j] += 1
    copeland = [0] * m
    condorcet = None
    for i in range(m):
        wins = sum(1 for j in range(m)
                   if j != i and pairwise[i][j] > pairwise[j][i])
        losses = sum(1 for j in range(m)
                     if j != i and pairwise[i][j] < pairwise[j][i])
        copeland[i] = wins - losses
        if wins == m - 1:
            condorcet = i
    return {
        "borda": argmax_lowest(borda),
        "copeland": argmax_lowest(copeland),
        "plurality": argmax_lowest(plurality),
        "condorcet": condorcet,
    }


def simulate(sigma, trials=TRIALS, seed=SEED, m=M, voters=VOTERS,
             spacing=SPACING):
    rng = random.Random(seed)
    counts = {"agree_borda_copeland": 0, "agree_plurality_borda": 0,
              "no_condorcet": 0, "top_wins_borda": 0}
    for _ in range(trials):
        ballots = []
        for _ in range(voters):
            utils = [rng.gauss(-spacing * i, sigma) for i in range(m)]
            ballots.append(sorted(range(m), key=lambda i: -utils[i]))
        res = analyze_ballots(ballots, m)
        counts["agree_borda_copeland"] += res["borda"] == res["copeland"]
        counts["agree_plurality_borda"] += res["plurality"] == res["borda"]
        counts["no_condorcet"] += res["condorcet"] is None
        counts["top_wins_borda"] += res["borda"] == 0
    out = {"sigma": sigma, "trials": trials}
    for key, c in counts.items():
        p = c / trials
        out[key] = p
        out[key + "_se"] = math.sqrt(p * (1 - p) / trials)
    return out


def main():
    results = [simulate(sigma) for sigma in SIGMAS]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
