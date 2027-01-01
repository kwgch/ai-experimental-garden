"""exp759: Transfer LxK -- Monty Hall under biased / ignorant / selective hosts.

Motif L (selection/conditioning, exp749 publication bias, exp729 max-party
conditioning) bet on a new substrate: conditioning on which door the host
opens splits the switch win rate while the unconditional rate is invariant.
Pick is door 0. Biased host: when the pick is correct, opens door 2 with
prob q, door 1 otherwise. q=1 is the extreme.
"""
import random
import statistics


def biased_host(q, reps, seed):
    rng = random.Random(seed)
    # counts[opened] = [games, switch_wins]
    counts = {1: [0, 0], 2: [0, 0]}
    stay_wins = 0
    for _ in range(reps):
        car = rng.randrange(3)
        if car == 0:
            stay_wins += 1
            opened = 2 if rng.random() < q else 1
        elif car == 1:
            opened = 2
        else:
            opened = 1
        switch_door = 3 - opened  # doors 1,2 -> the other one
        counts[opened][0] += 1
        if switch_door == car:
            counts[opened][1] += 1
    cond = {d: (w / n if n else 0.0) for d, (n, w) in counts.items()}
    # game-level conditional switch prob: value cond[opened] with weight n/reps
    vals = sorted((cond[d], counts[d][0]) for d in counts)
    cum, median = 0, vals[-1][0]
    for v, n in vals:
        cum += n
        if cum >= reps / 2:
            median = v
            break
    mean_cond = sum(cond[d] * counts[d][0] for d in counts) / reps
    switch = sum(w for _, w in counts.values()) / reps
    return {"q": q, "switch": switch, "stay": stay_wins / reps,
            "cond_open1": cond[1], "cond_open2": cond[2],
            "p_open2": counts[2][0] / reps,
            "median_cond": median, "mean_cond": mean_cond}


def ignorant_host(reps, seed):
    rng = random.Random(seed)
    goat_games = switch_wins = car_revealed = 0
    for _ in range(reps):
        car = rng.randrange(3)
        opened = rng.choice([1, 2])
        if opened == car:
            car_revealed += 1
            continue
        goat_games += 1
        if 3 - opened == car:
            switch_wins += 1
    return {"switch_given_goat": switch_wins / goat_games,
            "p_car_revealed": car_revealed / reps, "goat_games": goat_games}


def n_doors(n, k_open, reps, seed):
    """Host opens k_open goat doors; player switches to a uniform remaining door."""
    rng = random.Random(seed)
    switch_wins = stay_wins = 0
    for _ in range(reps):
        car = rng.randrange(n)
        if car == 0:
            stay_wins += 1
        goats = [d for d in range(1, n) if d != car]
        opened = set(rng.sample(goats, k_open))
        pool = [d for d in range(1, n) if d not in opened]
        if rng.choice(pool) == car:
            switch_wins += 1
    return {"n": n, "k": k_open, "switch": switch_wins / reps,
            "stay": stay_wins / reps}


def selective_host(mode, reps, seed):
    """Host offers switch only when pick correct ('adversarial') or only
    when pick wrong ('generous'). Unbiased knowledgeable host otherwise."""
    rng = random.Random(seed)
    offers = switch_wins = 0
    for _ in range(reps):
        car = rng.randrange(3)
        offer = (car == 0) if mode == "adversarial" else (car != 0)
        if offer:
            offers += 1
            if car != 0:  # switching wins iff pick was wrong
                switch_wins += 1
    return {"mode": mode, "offer_rate": offers / reps,
            "switch_given_offer": switch_wins / offers if offers else 0.0}


def main():
    reps = 300000
    for q in (1.0, 0.5):
        print("biased", biased_host(q, reps, seed=7590 + int(q * 10)))
    print("ignorant", ignorant_host(reps, seed=7592))
    for n, k in [(10, 8), (10, 1), (100, 1), (4, 2), (5, 3)]:
        r = n_doors(n, k, reps, seed=7593 + n)
        r["ratio"] = r["switch"] / r["stay"]
        print("n_doors", r)
    for mode in ("adversarial", "generous"):
        print("selective", selective_host(mode, reps, seed=7594))


if __name__ == "__main__":
    main()
