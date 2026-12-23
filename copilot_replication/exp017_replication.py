#!/usr/bin/env python3
"""Independently reproduce experiment 017 using only the standard library."""

import math
import random


N_CANDIDATES = 7
N_VOTERS = 51
N_TRIALS = 3000
SIGMAS = (0.3, 1.0, 3.0)
SEED = 17


def winners(rankings, n_candidates=N_CANDIDATES):
    """Return Borda, Copeland, plurality, and optional Condorcet winners."""
    borda = [0] * n_candidates
    plurality = [0] * n_candidates
    pairwise = [[0] * n_candidates for _ in range(n_candidates)]

    for ranking in rankings:
        plurality[ranking[0]] += 1
        for position, candidate in enumerate(ranking):
            borda[candidate] += n_candidates - 1 - position
            for opponent in ranking[position + 1:]:
                pairwise[candidate][opponent] += 1

    wins = [
        sum(pairwise[i][j] > pairwise[j][i]
            for j in range(n_candidates) if i != j)
        for i in range(n_candidates)
    ]
    # max returns the first candidate in case of a tie.
    borda_winner = max(range(n_candidates), key=borda.__getitem__)
    copeland_winner = max(range(n_candidates), key=wins.__getitem__)
    plurality_winner = max(range(n_candidates), key=plurality.__getitem__)
    condorcet_winner = next(
        (i for i in range(n_candidates) if wins[i] == n_candidates - 1),
        None,
    )
    return borda_winner, copeland_winner, plurality_winner, condorcet_winner


def run():
    rng = random.Random(SEED)
    for sigma in SIGMAS:
        counts = [0, 0, 0, 0]
        for _ in range(N_TRIALS):
            rankings = []
            for _ in range(N_VOTERS):
                utilities = [
                    -0.3 * i + rng.gauss(0.0, sigma)
                    for i in range(N_CANDIDATES)
                ]
                rankings.append(sorted(
                    range(N_CANDIDATES), key=lambda i: (-utilities[i], i)
                ))
            borda, copeland, plurality, condorcet = winners(rankings)
            counts[0] += borda == copeland
            counts[1] += plurality == borda
            counts[2] += condorcet is None
            counts[3] += borda == 0

        print(f"sigma={sigma:g}")
        for name, count in zip(
            ("Borda-Copeland", "Plurality-Borda", "No Condorcet", "Borda candidate 0"),
            counts,
        ):
            rate = count / N_TRIALS
            se = math.sqrt(rate * (1 - rate) / N_TRIALS)
            print(f"  {name}: {count}/{N_TRIALS} = {rate:.6f} (SE {se:.6f})")


if __name__ == "__main__":
    run()
