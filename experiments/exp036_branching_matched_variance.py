"""Exp036 (follow-up, Uncertainty 42): extinction at fixed mean AND variance.

Offspring distributions with m=1.2, var=0.96 but different P(0):
  A {0,2}:   p=(0.4, 0, 0.6)
  B {0,1,3}: p=(0.2, 0.6, 0, 0.2)
  C {0,1,4}: p=(0.1, 0.8, 0, 0, 0.1)
Exact q = smallest PGF fixed point; simulation to generation 200.
Robustness: m=1.05, var~0.9975 matched the same way.
"""


def moments(probs):
    m = sum(k * p for k, p in enumerate(probs))
    var = sum(k * k * p for k, p in enumerate(probs)) - m * m
    return m, var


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


def simulate(probs, trials, seed, max_gen=200, cap=500):
    # cap: q**500 ~ 0, so reaching cap counts as survival.
    import random
    rng = random.Random(seed)
    cum = []
    acc = 0.0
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


DISTS_12 = {
    "A{0,2}": [0.4, 0.0, 0.6],
    "B{0,1,3}": [0.2, 0.6, 0.0, 0.2],
    "C{0,1,4}": [0.1, 0.8, 0.0, 0.0, 0.1],
}
DISTS_105 = {
    "A{0,2}": [0.475, 0.0, 0.525],
    "B{0,1,3}": [0.3, 0.525, 0.0, 0.175],
    "C{0,1,4}": [0.2125, 0.7, 0.0, 0.0, 0.0875],
}


def main():
    for label, dists in [("m=1.2", DISTS_12), ("m=1.05", DISTS_105)]:
        for name, probs in dists.items():
            m, var = moments(probs)
            q = extinction(probs)
            line = f"{label} {name} mean={m:.4f} var={var:.4f} P0={probs[0]} q={q:.5f}"
            if label == "m=1.2":
                sim = simulate(probs, 20000, 3601)
                line += f" sim={sim:.4f} diff={sim - q:+.4f}"
            print(line)


if __name__ == "__main__":
    main()
