"""exp649 transfer LxA: 'at least one boy born on Tuesday' - the same sentence
gives 1/3, 13/27 or 1/2 depending on the conditioning protocol (filter
families vs pick a child), and the gap scales as q/(2(4-q)) with trait
rarity q. Motif L (conditioning creates appearance) x A (protocol/definition
decides the conclusion)."""
import random
import statistics


def exact_filter(p, q):
    """P(both boys | >=1 trait-boy), 2 children, boy prob p, trait prob q|boy."""
    return p * (2.0 - q) / (2.0 - p * q)


def simulate_filter(reps, seed, p=0.5, q=1.0 / 7.0):
    rng = random.Random(seed)
    accepted = both = boys_total = 0
    boys_counts = []
    for _ in range(reps):
        boys = [rng.random() < p for _ in range(2)]
        trait_boy = [b and rng.random() < q for b in boys]
        if any(trait_boy):
            accepted += 1
            both += all(boys)
            nb = sum(boys)
            boys_total += nb
            boys_counts.append(nb)
    return {
        "accepted": accepted,
        "p_both": both / accepted,
        "mean_boys": boys_total / accepted,
        "median_boys": statistics.median(boys_counts),
    }


def simulate_picked(reps, seed, p=0.5, q=1.0 / 7.0):
    """Pick one child at random; condition on it being a trait-boy."""
    rng = random.Random(seed)
    accepted = other_boy = 0
    for _ in range(reps):
        boys = [rng.random() < p for _ in range(2)]
        i = rng.randrange(2)
        if boys[i] and rng.random() < q:
            accepted += 1
            other_boy += boys[1 - i]
    return {"accepted": accepted, "p_other_boy": other_boy / accepted}


def run(reps=2000000, seed=649):
    out = {}
    out["filter_q1"] = simulate_filter(reps, seed + 1, q=1.0)
    out["filter_q7"] = simulate_filter(reps, seed + 2, q=1.0 / 7.0)
    out["filter_p51"] = simulate_filter(reps, seed + 3, p=0.51, q=1.0 / 7.0)
    out["picked_q7"] = simulate_picked(reps, seed + 4, q=1.0 / 7.0)
    return out


def main():
    for name, r in run().items():
        print(name, {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in r.items()})
    print("exact filter q=1:", exact_filter(0.5, 1.0),
          "q=1/7:", exact_filter(0.5, 1.0 / 7.0),
          "p=0.51 q=1/7:", exact_filter(0.51, 1.0 / 7.0))
    print("gap q=1/7 exact:", 0.5 - exact_filter(0.5, 1.0 / 7.0),
          "formula q/(2(4-q)):", (1.0 / 7.0) / (2.0 * (4.0 - 1.0 / 7.0)))


if __name__ == "__main__":
    main()
