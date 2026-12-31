"""exp653: doubling (martingale) betting: mean vs median vs sd.

Fair coin, bet 1,2,4,... stop on first win or after K bets.
Profit = +1 with prob 1-2^-K, -(2^K-1) otherwise.
Alternative mechanism: flat 1-unit bets for 2^K-1 rounds (same mean/sd).
"""
import math
import random
import statistics


def exact(K=10, p=0.5, payoff=1.0):
    q = 1 - p
    succ = 1 - q ** K
    # profit if win at stage t (bet 2^t): payoff*2^t - (2^t - 1)
    mean = sum(p * q ** t * (payoff * 2 ** t - (2 ** t - 1)) for t in range(K)) \
        + q ** K * (-(2 ** K - 1))
    wager = sum((2 * q) ** t for t in range(K))
    var = None
    if payoff == 1.0:
        var = succ + q ** K * (2 ** K - 1) ** 2 - mean ** 2
    p_profit = sum(p * q ** t for t in range(K)
                   if payoff * 2 ** t - (2 ** t - 1) > 0)
    return {"succ": succ, "mean": mean, "wager": wager,
            "sd": math.sqrt(var) if var is not None else None,
            "p_profit": p_profit}


def simulate(reps=200000, seed=653, K=10, p=0.5, payoff=1.0):
    rng = random.Random(seed)
    profits, durations, maxbets, wagers = [], [], [], []
    succ = 0
    for _ in range(reps):
        bet, spent, won = 1, 0, False
        for t in range(K):
            spent += bet
            if rng.random() < p:
                profits.append(payoff * bet - (spent - bet))
                durations.append(t + 1)
                maxbets.append(bet)
                won = True
                break
            bet *= 2
        if not won:
            profits.append(-spent)
            durations.append(K)
            maxbets.append(2 ** (K - 1))
        succ += won
        wagers.append(spent)
    return {
        "succ_rate": succ / reps,
        "mean": statistics.fmean(profits),
        "median": statistics.median(profits),
        "sd": statistics.pstdev(profits),
        "p_profit": sum(1 for x in profits if x > 0) / reps,
        "dur_mean": statistics.fmean(durations),
        "dur_median": statistics.median(durations),
        "maxbet_mean": statistics.fmean(maxbets),
        "maxbet_median": statistics.median(maxbets),
        "wager_mean": statistics.fmean(wagers),
    }


def simulate_flat(reps=200000, seed=654, rounds=1023, p=0.5):
    rng = random.Random(seed)
    profits = []
    for _ in range(reps):
        wins = sum(1 for _ in range(rounds) if rng.random() < p)
        profits.append(2 * wins - rounds)
    return {"mean": statistics.fmean(profits),
            "median": statistics.median(profits),
            "sd": statistics.pstdev(profits),
            "p_profit": sum(1 for x in profits if x > 0) / reps}


if __name__ == "__main__":
    print("exact K10:", exact())
    print("sim K10:", simulate())
    print("flat 1023:", simulate_flat())
    print("exact p.49:", exact(p=0.49))
    print("sim p.49:", simulate(seed=655, p=0.49))
    print("exact payoff.95:", exact(payoff=0.95))
    print("sim payoff.95:", simulate(seed=656, payoff=0.95))
