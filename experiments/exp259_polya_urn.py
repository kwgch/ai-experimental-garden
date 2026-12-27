"""exp259: Polya's urn - does the red fraction concentrate or stay Beta?

Start with a red, b black; draw, return, add c of the same colour.
Limit fraction ~ Beta(a/c, b/c). Vectorised sequential simulation.
"""
import numpy as np


def simulate(rng, a, b, c, n, trials):
    """Return final red fractions and first-draw-was-red mask."""
    red = np.full(trials, float(a))
    total = float(a + b)
    first_red = None
    for step in range(n):
        p = red / total
        draw_red = rng.random(trials) < p
        if step == 0:
            first_red = draw_red.copy()
        red += c * draw_red
        total += c
    return red / total, first_red


def beta_sd(alpha, beta):
    return np.sqrt(alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1)))


def report(name, frac):
    se = frac.std(ddof=1) / np.sqrt(len(frac))
    extreme = np.mean((frac > 0.9) | (frac < 0.1))
    print(f"{name}: mean={frac.mean():.4f} (SE={se:.4f}) median={np.median(frac):.4f} "
          f"sd={frac.std(ddof=1):.4f} q10={np.quantile(frac,0.1):.4f} "
          f"q90={np.quantile(frac,0.9):.4f} P(extreme0.1)={extreme:.4f} "
          f"min={frac.min():.4f} max={frac.max():.4f}")
    return frac


def main():
    rng = np.random.default_rng(259)
    trials = 20000
    frac, first_red = simulate(rng, 1, 1, 1.0, 10000, trials)
    report("c=1 n=10000", frac)
    print(f"c=1 first-red subgroup: mean={frac[first_red].mean():.4f} "
          f"(k={first_red.sum()}) first-black mean={frac[~first_red].mean():.4f}")
    rng2 = np.random.default_rng(1259)
    frac2, _ = simulate(rng2, 1, 1, 1.0, 10000, trials)
    report("c=1 n=10000 seed2", frac2)
    frac100, _ = simulate(rng, 1, 1, 1.0, 100, trials)
    report("c=1 n=100", frac100)
    print(f"sd ratio n100/n10000={frac100.std(ddof=1)/frac.std(ddof=1):.4f}")
    for c in (2.0, 0.5):
        f, _ = simulate(rng, 1, 1, c, 10000, trials)
        report(f"c={c} n=10000", f)
        print(f"  theory Beta({1/c},{1/c}) sd={beta_sd(1/c,1/c):.4f}")
    f, _ = simulate(rng, 9, 1, 1.0, 10000, trials)
    report("initial 9R1B c=1", f)
    print(f"  theory Beta(9,1) mean=0.9 median={0.5**(1/9):.4f} sd={beta_sd(9,1):.4f}")
    # iid contrast: binomial fraction
    iid = rng.binomial(10000, 0.5, trials) / 10000
    report("iid binomial n=10000", iid)
    print(f"sd ratio polya/iid={frac.std(ddof=1)/iid.std(ddof=1):.2f}")


if __name__ == "__main__":
    main()
