#!/usr/bin/env python3
"""exp729: apportionment bias conditioned on the largest party (transfer K x L).

Vote shares ~ Dirichlet(alpha x parties). Methods: D'Hondt (divisors 1,2,3..),
Sainte-Lague (1,3,5..), Hare largest remainder, modified Sainte-Lague
(first divisor 1.4, robustness), multinomial seat draw (alternative mechanism,
unbiased in expectation but noisy). Bonus = seats - H * vote share.
"""
import math
import random
import statistics


def divisor_allocate(votes, seats, first=1.0, step=1.0):
    """Allocate by highest quotients votes[i] / (first + step*s_i)."""
    alloc = [0] * len(votes)
    for _ in range(seats):
        best = max(range(len(votes)),
                   key=lambda i: votes[i] / (first + step * alloc[i]))
        alloc[best] += 1
    return alloc


def dhondt(votes, seats):
    return divisor_allocate(votes, seats, first=1.0, step=1.0)


def sainte_lague(votes, seats):
    return divisor_allocate(votes, seats, first=1.0, step=2.0)


def modified_sainte_lague(votes, seats):
    return divisor_allocate(votes, seats, first=1.4, step=2.0)


def hare_lr(votes, seats):
    quota = [v * seats for v in votes]
    alloc = [int(math.floor(q)) for q in quota]
    leftover = seats - sum(alloc)
    order = sorted(range(len(votes)),
                   key=lambda i: quota[i] - alloc[i], reverse=True)
    for i in order[:leftover]:
        alloc[i] += 1
    return alloc


def multinomial_allocate(votes, seats, rng):
    alloc = [0] * len(votes)
    cum = []
    s = 0.0
    for v in votes:
        s += v
        cum.append(s)
    for _ in range(seats):
        u = rng.random() * s
        for i, c in enumerate(cum):
            if u <= c:
                alloc[i] += 1
                break
    return alloc


METHODS = ("dhondt", "sainte_lague", "hare", "modified_sl", "multinomial")


def allocate(method, votes, seats, rng):
    if method == "dhondt":
        return dhondt(votes, seats)
    if method == "sainte_lague":
        return sainte_lague(votes, seats)
    if method == "hare":
        return hare_lr(votes, seats)
    if method == "modified_sl":
        return modified_sainte_lague(votes, seats)
    if method == "multinomial":
        return multinomial_allocate(votes, seats, rng)
    raise ValueError(method)


def gallagher(votes, alloc, seats):
    return math.sqrt(0.5 * sum((a / seats - v) ** 2
                               for a, v in zip(alloc, votes)))


def simulate(reps=60000, parties=5, seats=10, alpha=1.0, seed=729,
             methods=METHODS, threshold=0.0):
    rng = random.Random(seed)
    largest_share, smallest_share = [], []
    stats = {m: {"largest_bonus": [], "smallest_bonus": [],
                 "smallest_zero": 0, "gallagher": [],
                 "largest_bonus_pos": 0} for m in methods}
    for _ in range(reps):
        xs = [rng.gammavariate(alpha, 1.0) for _ in range(parties)]
        total = sum(xs)
        votes = [x / total for x in xs]
        imax = max(range(parties), key=lambda i: votes[i])
        imin = min(range(parties), key=lambda i: votes[i])
        largest_share.append(votes[imax])
        smallest_share.append(votes[imin])
        for m in methods:
            if threshold > 0.0 and m == "dhondt":
                elig = [i for i, v in enumerate(votes) if v >= threshold]
                sub = dhondt([votes[i] for i in elig], seats)
                alloc = [0] * parties
                for i, a in zip(elig, sub):
                    alloc[i] = a
            else:
                alloc = allocate(m, votes, seats, rng)
            lb = alloc[imax] - seats * votes[imax]
            sb = alloc[imin] - seats * votes[imin]
            st = stats[m]
            st["largest_bonus"].append(lb)
            st["smallest_bonus"].append(sb)
            st["smallest_zero"] += 1 if alloc[imin] == 0 else 0
            st["largest_bonus_pos"] += 1 if lb > 0 else 0
            st["gallagher"].append(gallagher(votes, alloc, seats))
    out = {
        "reps": reps, "parties": parties, "seats": seats, "alpha": alpha,
        "threshold": threshold,
        "largest_share_mean": statistics.mean(largest_share),
        "largest_share_median": statistics.median(largest_share),
        "smallest_share_mean": statistics.mean(smallest_share),
        "smallest_share_median": statistics.median(smallest_share),
        "methods": {},
    }
    for m in methods:
        st = stats[m]
        lb, g = st["largest_bonus"], st["gallagher"]
        out["methods"][m] = {
            "largest_bonus_mean": statistics.mean(lb),
            "largest_bonus_median": statistics.median(lb),
            "largest_bonus_se": statistics.pstdev(lb) / math.sqrt(reps),
            "smallest_bonus_mean": statistics.mean(st["smallest_bonus"]),
            "smallest_zero_rate": st["smallest_zero"] / reps,
            "largest_bonus_pos_rate": st["largest_bonus_pos"] / reps,
            "gallagher_mean": statistics.mean(g),
            "gallagher_median": statistics.median(g),
        }
    return out


if __name__ == "__main__":
    r = simulate()
    print(f"reps={r['reps']} parties={r['parties']} H={r['seats']} alpha={r['alpha']}")
    print(f"largest_share mean={r['largest_share_mean']:.4f} "
          f"median={r['largest_share_median']:.4f}")
    print(f"smallest_share mean={r['smallest_share_mean']:.4f} "
          f"median={r['smallest_share_median']:.4f}")
    for m, s in r["methods"].items():
        print(f"{m}: largest_bonus mean={s['largest_bonus_mean']:+.4f} "
              f"(SE {s['largest_bonus_se']:.4f}) median={s['largest_bonus_median']:+.4f} "
              f"P(bonus>0)={s['largest_bonus_pos_rate']:.3f} "
              f"smallest_bonus_mean={s['smallest_bonus_mean']:+.4f} "
              f"P(smallest=0)={s['smallest_zero_rate']:.3f} "
              f"gallagher mean={s['gallagher_mean']:.4f} median={s['gallagher_median']:.4f}")
