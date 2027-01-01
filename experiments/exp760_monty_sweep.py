"""exp760: follow-up sweep for exp759 (transfer LxK, Monty Hall).

Independent implementation: q sweep by exact weighted enumeration plus a
separate simulation; k-open sweep at n=20; n=4 leave-bias; partial
selective host; non-uniform car prior.
"""
import random
from fractions import Fraction


def q_exact(q):
    """Exact conditional switch rates via enumeration of (car, opened) weights."""
    q = Fraction(q).limit_denominator(1000)
    # weights: car0 open2: q/3, car0 open1: (1-q)/3, car1 open2: 1/3, car2 open1: 1/3
    w = {(0, 2): q / 3, (0, 1): (1 - q) / 3, (1, 2): Fraction(1, 3), (2, 1): Fraction(1, 3)}
    out = {}
    for opened in (1, 2):
        tot = sum(v for (c, o), v in w.items() if o == opened)
        win = sum(v for (c, o), v in w.items() if o == opened and c == 3 - opened)
        out[opened] = float(win / tot)
    out["switch"] = float(sum(v for (c, o), v in w.items() if c == 3 - o))
    return out


def q_sim(q, reps, seed):
    rng = random.Random(seed)
    games = {1: 0, 2: 0}
    wins = {1: 0, 2: 0}
    for _ in range(reps):
        car = rng.randrange(3)
        if car == 0:
            opened = 2 if rng.random() < q else 1
        else:
            opened = 2 if car == 1 else 1
        games[opened] += 1
        if 3 - opened == car:
            wins[opened] += 1
    return {d: wins[d] / games[d] for d in games}


def k_sweep(n, ks, reps, seed):
    rng = random.Random(seed)
    out = {}
    for k in ks:
        wins = 0
        for _ in range(reps):
            car = rng.randrange(n)
            goats = [d for d in range(1, n) if d != car]
            opened = set(rng.sample(goats, k))
            pool = [d for d in range(1, n) if d not in opened]
            if rng.choice(pool) == car:
                wins += 1
        out[k] = wins / reps
    return out


def leave_bias_n4(bias, reps, seed):
    """n=4, host opens 2 goats leaving one door; if pick correct, leaves
    door d (1..3) with prob bias[d-1]."""
    rng = random.Random(seed)
    games = {1: 0, 2: 0, 3: 0}
    wins = {1: 0, 2: 0, 3: 0}
    for _ in range(reps):
        car = rng.randrange(4)
        if car == 0:
            r = rng.random()
            left = 1 if r < bias[0] else (2 if r < bias[0] + bias[1] else 3)
        else:
            left = car
        games[left] += 1
        if left == car:
            wins[left] += 1
    cond = {d: wins[d] / games[d] for d in games}
    vals = sorted((cond[d], games[d]) for d in games)
    cum, median = 0, vals[-1][0]
    for v, cnt in vals:
        cum += cnt
        if cum >= reps / 2:
            median = v
            break
    return {"cond": cond, "switch": sum(wins.values()) / reps,
            "median_cond": median,
            "p_left": {d: games[d] / reps for d in games}}


def partial_selective(s, t, reps, seed):
    rng = random.Random(seed)
    offers = wins = 0
    for _ in range(reps):
        car = rng.randrange(3)
        p_offer = s if car == 0 else t
        if rng.random() < p_offer:
            offers += 1
            if car != 0:
                wins += 1
    return {"s": s, "t": t, "offer_rate": offers / reps,
            "switch_given_offer": wins / offers}


def nonuniform_prior(p_pick, reps, seed):
    rng = random.Random(seed)
    stay = switch = 0
    for _ in range(reps):
        r = rng.random()
        car = 0 if r < p_pick else (1 if r < p_pick + (1 - p_pick) / 2 else 2)
        if car == 0:
            stay += 1
        else:
            switch += 1  # knowledgeable host leaves the car as switch target
    return {"stay": stay / reps, "switch": switch / reps}


def main():
    reps = 200000
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        print("q", q, "exact", q_exact(q), "sim", q_sim(q, reps, seed=7600))
    print("k_sweep n20", k_sweep(20, [1, 9, 17, 18], reps, seed=7601))
    print("leave_bias", leave_bias_n4([0.7, 0.2, 0.1], reps, seed=7602))
    print("partial", partial_selective(1.0, 0.5, reps, seed=7603))
    print("partial", partial_selective(0.5, 1.0, reps, seed=7604))
    print("nonuniform", nonuniform_prior(0.5, reps, seed=7605))


if __name__ == "__main__":
    main()
