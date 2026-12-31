"""exp650 follow-up to exp649: n children, trait-rarity sweep, and sibling
trait sharing (rho mixture). Full sharing (rho=1) should kill the rarity
effect entirely and return the filter probability to 1/3 for any q."""
import random


def exact_filter_n(n, q, p=0.5):
    """P(all boys | >=1 trait-boy) for n children."""
    return p ** n * (1.0 - (1.0 - q) ** n) / (1.0 - (1.0 - p * q) ** n)


def exact_shared(rho, q):
    """2 children; with prob rho the trait draw is shared between siblings."""
    return (rho + (1.0 - rho) * (2.0 - q)) / (3.0 * rho + (1.0 - rho) * (4.0 - q))


def simulate_filter_n(reps, seed, n, q, p=0.5):
    rng = random.Random(seed)
    accepted = all_boys = 0
    for _ in range(reps):
        boys = [rng.random() < p for _ in range(n)]
        if any(b and rng.random() < q for b in boys):
            accepted += 1
            all_boys += all(boys)
    return {"accepted": accepted, "p_all_boys": all_boys / accepted}


def simulate_shared(reps, seed, rho, q=1.0 / 7.0, p=0.5):
    rng = random.Random(seed)
    accepted = both = 0
    for _ in range(reps):
        boys = [rng.random() < p for _ in range(2)]
        if rng.random() < rho:
            shared = rng.random() < q
            traits = [shared, shared]
        else:
            traits = [rng.random() < q for _ in range(2)]
        if any(b and t for b, t in zip(boys, traits)):
            accepted += 1
            both += all(boys)
    return {"accepted": accepted, "p_both": both / accepted}


def run(reps=1000000, seed=650):
    return {
        "n3_q7": simulate_filter_n(reps, seed + 1, 3, 1.0 / 7.0),
        "n4_q7": simulate_filter_n(reps, seed + 2, 4, 1.0 / 7.0),
        "n2_q30": simulate_filter_n(2 * reps, seed + 3, 2, 1.0 / 30.0),
        "rho05_q7": simulate_shared(reps, seed + 4, 0.5),
        "rho1_q7": simulate_shared(reps, seed + 5, 1.0),
    }


def main():
    for name, r in run().items():
        print(name, {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in r.items()})
    print("exact n3 q=1/7:", exact_filter_n(3, 1.0 / 7.0),
          "n4 q=1/7:", exact_filter_n(4, 1.0 / 7.0),
          "n2 q=1/30:", exact_filter_n(2, 1.0 / 30.0))
    print("exact rho=0.5:", exact_shared(0.5, 1.0 / 7.0),
          "rho=1:", exact_shared(1.0, 1.0 / 7.0),
          "rho=1 q=1/365:", exact_shared(1.0, 1.0 / 365.0))
    for n in (2, 3, 4, 5):
        print(f"n={n} q=1 {exact_filter_n(n, 1.0):.4f} "
              f"q=1/7 {exact_filter_n(n, 1.0/7.0):.4f} "
              f"q=1/365 {exact_filter_n(n, 1.0/365.0):.4f} "
              f"limit {0.5 ** (n - 1):.4f}")


if __name__ == "__main__":
    main()
