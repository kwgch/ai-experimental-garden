"""exp648: Bertrand sweeps - threshold crossing at sqrt2, and dimension
amplifies the definition-dependence (midpoint 2^-n vs endpoint vs radius 1/2)."""
import math
import random


def p_threshold(method, t):
    if method == "endpoint":
        return 1.0 - 2.0 / math.pi * math.asin(t / 2.0)
    if method == "radius":
        return math.sqrt(max(0.0, 1.0 - t * t / 4.0))
    if method == "midpoint":
        return 1.0 - t * t / 4.0
    raise ValueError(method)


def mc_threshold(method, t, reps=200000, seed=648):
    rng = random.Random(seed)
    hits = 0
    for _ in range(reps):
        if method == "endpoint":
            length = 2.0 * abs(math.sin(rng.uniform(0, 2 * math.pi) / 2.0))
        elif method == "radius":
            d = rng.random()
            length = 2.0 * math.sqrt(1.0 - d * d)
        else:
            d = math.sqrt(rng.random())
            length = 2.0 * math.sqrt(1.0 - d * d)
        hits += length > t
    return hits / reps


def mc_ball(method, n, reps=200000, seed=648):
    """P(chord > sqrt3) in unit n-ball under three methods."""
    rng = random.Random(seed + n)
    hits = 0
    for _ in range(reps):
        if method == "radius":
            d = rng.random()
            hits += d < 0.5
        elif method == "midpoint":
            d = rng.random() ** (1.0 / n)  # uniform in n-ball: radial CDF d^n
            hits += d < 0.5
        elif method == "endpoint":
            # two random points on S^(n-1): cos angle from normalized gaussians
            a = [rng.gauss(0, 1) for _ in range(n)]
            b = [rng.gauss(0, 1) for _ in range(n)]
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(x * x for x in b))
            cosang = sum(x * y for x, y in zip(a, b)) / (na * nb)
            hits += cosang < -0.5
        else:
            raise ValueError(method)
    return hits / reps


def main():
    for t in (0.5, 1.0, math.sqrt(2), SQRT3 := math.sqrt(3), 1.9):
        row = []
        for m in ("endpoint", "radius", "midpoint"):
            row.append(f"{m} mc={mc_threshold(m, t):.4f} exact={p_threshold(m, t):.4f}")
        print(f"t={t:.4f} " + " | ".join(row))
    for n in (2, 3, 5, 10, 20):
        reps = 200000 if n <= 10 else 100000
        print(f"n={n} radius={mc_ball('radius', n, reps):.5f} "
              f"endpoint={mc_ball('endpoint', n, reps):.5f} "
              f"midpoint={mc_ball('midpoint', n, reps):.6f} (2^-n={2.0**-n:.6f})")


if __name__ == "__main__":
    main()
