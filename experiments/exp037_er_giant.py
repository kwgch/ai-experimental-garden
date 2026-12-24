"""Exp037: Erdos-Renyi giant component across c=1.

n=20000, mean degree c in {0.8,1.0,1.2,1.5,2.0}, 120 trials each,
union-find over m=c*n/2 random edges (multi-edges/self-loops allowed,
negligible at this n). Robustness: n=5000 at c=1.0/1.5.
Theory anchor: giant fraction s solves s = 1 - exp(-c s).
"""
import math
import random
import statistics


def giant_fraction_theory(c):
    if c <= 1.0:
        return 0.0
    s = 0.5
    for _ in range(10000):
        nxt = 1.0 - math.exp(-c * s)
        if abs(nxt - s) < 1e-15:
            return nxt
        s = nxt
    return s


def component_sizes(n, edges):
    parent = list(range(n))
    size = [1] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            size[ra] += size[rb]
    return sorted((size[i] for i in range(n) if parent[i] == i),
                  reverse=True)


def trial(n, c, rng):
    m = int(round(c * n / 2))
    edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(m)]
    sizes = component_sizes(n, edges)
    largest = sizes[0]
    second = sizes[1] if len(sizes) > 1 else 0
    return largest / n, second


def run(n, c, trials, seed):
    rng = random.Random(seed)
    fracs, seconds = [], []
    for _ in range(trials):
        f, s2 = trial(n, c, rng)
        fracs.append(f)
        seconds.append(s2)
    mean = statistics.mean(fracs)
    return {
        "mean_frac": mean,
        "sd_frac": statistics.pstdev(fracs),
        "se_mean": statistics.pstdev(fracs) / math.sqrt(trials),
        "median_frac": statistics.median(fracs),
        "mean_second": statistics.mean(seconds),
        "ratio_largest_second": (mean * n) / statistics.mean(seconds),
    }


def main():
    results = {}
    for c in (0.8, 1.0, 1.2, 1.5, 2.0):
        r = run(20000, c, 120, 3701)
        results[c] = r
        print(f"n=20000 c={c} theory={giant_fraction_theory(c):.4f}",
              {k: round(v, 5) for k, v in r.items()})
    for c in (1.0, 1.5):
        r = run(5000, c, 120, 3702)
        print(f"n=5000 c={c} theory={giant_fraction_theory(c):.4f}",
              {k: round(v, 5) for k, v in r.items()})
        if c == 1.0:
            print("critical frac ratio n5000/n20000 =",
                  round(r["mean_frac"] / results[1.0]["mean_frac"], 4))
    print("sd ratio c1.2/c2.0 =",
          round(results[1.2]["sd_frac"] / results[2.0]["sd_frac"], 4))


if __name__ == "__main__":
    main()
