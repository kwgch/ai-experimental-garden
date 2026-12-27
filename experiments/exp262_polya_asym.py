"""exp262 (follow-up, Uncertainty261): asymmetric / 3-colour Polya urn.

Red reinforced by cR, black by cB. Symmetric case -> Beta(a/c,b/c).
Asymmetric: does stronger reinforcement take all, or stay interior?
Centre check: initial amounts, cR/cB, draws n, mean/median/sd separated.
"""
import numpy as np


def simulate_asym(rng, a, b, cr, cb, checkpoints, trials):
    red = np.full(trials, float(a))
    black = np.full(trials, float(b))
    out = {}
    step = 0
    for cp in checkpoints:
        while step < cp:
            p = red / (red + black)
            draw_red = rng.random(trials) < p
            red += cr * draw_red
            black += cb * (~draw_red)
            step += 1
        out[cp] = red / (red + black)
    return out


def simulate_k(rng, init, c, n, trials):
    amounts = np.tile(np.array(init, dtype=float), (trials, 1))
    for _ in range(n):
        p = amounts / amounts.sum(axis=1, keepdims=True)
        u = rng.random(trials)
        cum = np.cumsum(p, axis=1)
        choice = (u[:, None] > cum).sum(axis=1)
        amounts[np.arange(trials), choice] += c
    return amounts / amounts.sum(axis=1, keepdims=True)


def report(name, f):
    se = f.std(ddof=1) / np.sqrt(len(f))
    print(f"{name}: mean={f.mean():.4f} (SE={se:.4f}) median={np.median(f):.4f} "
          f"sd={f.std(ddof=1):.4f} q10={np.quantile(f,0.1):.4f} "
          f"q90={np.quantile(f,0.9):.4f} P(>0.9)={np.mean(f>0.9):.4f} "
          f"P(<0.1)={np.mean(f<0.1):.4f}")
    return f


def main():
    rng = np.random.default_rng(262)
    out = simulate_asym(rng, 1, 1, 2.0, 1.0, [1000, 10000, 100000], 2000)
    for cp, f in out.items():
        report(f"asym cR2 cB1 n={cp}", f)
    rng2 = np.random.default_rng(1262)
    out2 = simulate_asym(rng2, 1, 1, 2.0, 1.0, [100000], 2000)
    report("asym cR2 cB1 n=100000 seed2", out2[100000])
    rev = simulate_asym(rng, 1, 1, 1.0, 2.0, [100000], 2000)
    report("asym cR1 cB2 n=100000", rev[100000])
    mild = simulate_asym(rng, 1, 1, 1.1, 1.0, [100000], 2000)
    report("asym cR1.1 cB1 n=100000 (robustness)", mild[100000])
    shares = simulate_k(rng, [1, 1, 1], 1.0, 10000, 20000)
    mx = shares.max(axis=1)
    print(f"3-colour max: mean={mx.mean():.4f} (SE={mx.std(ddof=1)/np.sqrt(len(mx)):.4f}) "
          f"median={np.median(mx):.4f} P(max>0.8)={np.mean(mx>0.8):.4f} "
          f"P(all<0.5)={np.mean(mx<0.5):.4f} theory mean=0.6111 P>0.8=0.12 P<0.5=0.25")
    small = simulate_asym(rng, 10, 10, 0.1, 0.1, [10000], 20000)[10000]
    report("init10/10 c=0.1 n=10000", small)
    print(f"  P(|f-0.5|>0.1)={np.mean(np.abs(small-0.5)>0.1):.4f} theory sd=0.0353")
    big = simulate_asym(rng, 1, 1, 10.0, 10.0, [10000], 20000)[10000]
    report("init1/1 c=10 n=10000", big)
    print(f"  P(extreme0.1)={np.mean((big<0.1)|(big>0.9)):.4f}")


if __name__ == "__main__":
    main()
