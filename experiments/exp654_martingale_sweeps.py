"""exp654 follow-up: K/p sweeps, batch sd invisibility, session accumulation."""
import math
import random
import statistics


def session_profit(rng, K=10, p=0.5):
    bet, spent = 1, 0
    for t in range(K):
        spent += bet
        if rng.random() < p:
            return 1, t + 1, bet
        bet *= 2
    return -spent, K, 2 ** (K - 1)


def sweep_K(reps=200000, seed=657):
    out = {}
    for K in (5, 10, 15):
        rng = random.Random(seed + K)
        profits, durs, maxbets = [], [], []
        for _ in range(reps):
            pr, d, mb = session_profit(rng, K=K)
            profits.append(pr); durs.append(d); maxbets.append(mb)
        out[K] = {"succ": sum(1 for x in profits if x > 0) / reps,
                  "mean": statistics.fmean(profits),
                  "median": statistics.median(profits),
                  "sd": statistics.pstdev(profits),
                  "sd_exact": math.sqrt((1 - 2 ** -K)
                                        + 2 ** -K * (2 ** K - 1) ** 2),
                  "dur_mean": statistics.fmean(durs),
                  "maxbet_mean": statistics.fmean(maxbets),
                  "maxbet_median": statistics.median(maxbets)}
    return out


def batch_sd(batches=20000, batch=1000, K=15, seed=658):
    rng = random.Random(seed)
    zero, means = 0, []
    for _ in range(batches):
        profits = [session_profit(rng, K=K)[0] for _ in range(batch)]
        zero += statistics.pstdev(profits) == 0
        means.append(statistics.fmean(profits))
    return {"frac_sd_zero": zero / batches,
            "batch_mean_median": statistics.median(means),
            "batch_mean_mean": statistics.fmean(means)}


def accumulate(sessions=1000, trials=20000, K=10, seed=659):
    rng = random.Random(seed)
    totals, ruins_any = [], 0
    for _ in range(trials):
        total, ruins = 0, 0
        for _ in range(sessions):
            pr, _, _ = session_profit(rng, K=K)
            total += pr
            ruins += pr < 0
        totals.append(total)
        ruins_any += ruins > 0
    return {"mean": statistics.fmean(totals),
            "median": statistics.median(totals),
            "p_any_ruin": ruins_any / trials}


def sweep_p(reps=200000, seed=660):
    out = {}
    for p in (0.45, 0.49, 0.5, 0.51, 0.55):
        rng = random.Random(seed + int(p * 100))
        profits = [session_profit(rng, p=p)[0] for _ in range(reps)]
        q = 1 - p
        wager = sum((2 * q) ** t for t in range(10))
        out[p] = {"succ": sum(1 for x in profits if x > 0) / reps,
                  "mean": statistics.fmean(profits),
                  "mean_exact": (2 * p - 1) * wager}
    return out


if __name__ == "__main__":
    print("K sweep:", sweep_K())
    print("batch sd K15:", batch_sd())
    print("accumulate 1000 sessions:", accumulate())
    print("p sweep:", sweep_p())
