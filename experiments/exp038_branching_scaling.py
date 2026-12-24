"""Exp038 (follow-up, Uncertainty 43): does the extinction separation
at fixed mean and variance collapse like (m-1)^2?

Family (variance 2m - m^2 for all m):
  A {0,2}:   p = (1-m/2, 0, m/2)
  B {0,1,3}: p = (1-2m/3, m/2, 0, m/6)
  C {0,1,4}: p = (1-3m/4, 2m/3, 0, 0, m/12)
Exact q = smallest PGF fixed point; simulation check at m=1.1.
"""


def family(m):
    return {
        "A{0,2}": [1 - m / 2, 0.0, m / 2],
        "B{0,1,3}": [1 - 2 * m / 3, m / 2, 0.0, m / 6],
        "C{0,1,4}": [1 - 3 * m / 4, 2 * m / 3, 0.0, 0.0, m / 12],
    }


def moments(probs):
    mean = sum(k * p for k, p in enumerate(probs))
    var = sum(k * k * p for k, p in enumerate(probs)) - mean * mean
    return mean, var


def pgf(probs, q):
    return sum(p * q ** k for k, p in enumerate(probs))


def extinction(probs):
    q = 0.0
    for _ in range(100000):
        nxt = pgf(probs, q)
        if abs(nxt - q) < 1e-15:
            return nxt
        q = nxt
    return q


def simulate(probs, trials, seed, max_gen=300, cap=500):
    import random
    rng = random.Random(seed)
    cum, acc = [], 0.0
    for p in probs:
        acc += p
        cum.append(acc)

    def draw():
        u = rng.random()
        for k, c in enumerate(cum):
            if u < c:
                return k
        return len(cum) - 1

    extinct = 0
    for _ in range(trials):
        pop = 1
        for _gen in range(max_gen):
            pop = sum(draw() for _ in range(pop))
            if pop == 0:
                extinct += 1
                break
            if pop > cap:
                break
    return extinct / trials


def separation(m):
    qs = {name: extinction(p) for name, p in family(m).items()}
    return qs, qs["A{0,2}"] - qs["C{0,1,4}"]


def main():
    import math
    points = []
    for m in (1.05, 1.1, 1.2, 1.3):
        qs, sep = separation(m)
        print(f"m={m} " + " ".join(f"{k} q={v:.5f}" for k, v in qs.items())
              + f" sepA-C={sep:.5f} sepA-B={qs['A{0,2}'] - qs['B{0,1,3}']:.5f}")
        if m in (1.05, 1.1, 1.2):
            points.append((math.log(m - 1), math.log(sep)))
    # Least-squares slope of log(sep) vs log(m-1), 3 points.
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    xm, ym = sum(xs) / 3, sum(ys) / 3
    slope = (sum((x - xm) * (y - ym) for x, y in points)
             / sum((x - xm) ** 2 for x in xs))
    print(f"log-log slope (m=1.05/1.1/1.2) = {slope:.4f}")
    for name, probs in family(1.1).items():
        sim = simulate(probs, 20000, 3801)
        print(f"sim m=1.1 {name} sim={sim:.4f} exact={extinction(probs):.4f}"
              f" diff={sim - extinction(probs):+.4f}")


if __name__ == "__main__":
    main()
