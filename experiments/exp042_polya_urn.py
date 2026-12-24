"""Exp042: Polya urn -- reinforcement defeats the law of large numbers.

Urn starts with a red / b white balls. Each draw: return the ball and add
c extra balls of the drawn colour. Question: after 1000 draws, how spread
is the red fraction?  Alternative mechanism (no addition) would concentrate
at 0.5 with sd 0.016.  Theory: fraction -> Beta(a/c, b/c); for a=b=c=1 the
red count is exactly uniform on 0..n.  Also checks exchangeability
(first-5-all-red vs last-5-all-red) and robustness in (a,b,c).
Vectorised over trials with numpy; the urn process itself is simulated
directly (no Beta-binomial shortcut).
"""
import numpy as np

SEED = 20261242
N_DRAWS = 1000
TRIALS = 20000


def run(a, b, c, n=N_DRAWS, trials=TRIALS, seed=SEED):
    rng = np.random.default_rng(seed)
    red = np.full(trials, float(a))
    white = np.full(trials, float(b))
    red_draws = np.zeros(trials, dtype=int)
    first5 = np.ones(trials, dtype=bool)
    last5 = np.ones(trials, dtype=bool)
    for t in range(n):
        p = red / (red + white)
        is_red = rng.random(trials) < p
        red_draws += is_red
        red += np.where(is_red, c, 0.0)
        white += np.where(is_red, 0.0, c)
        if t < 5:
            first5 &= is_red
        if t >= n - 5:
            last5 &= is_red
    frac = red_draws / n
    return {
        "a": a, "b": b, "c": c,
        "mean": float(frac.mean()),
        "sd": float(frac.std(ddof=1)),
        "mid": float(np.mean((frac >= 0.4) & (frac <= 0.6))),
        "tails": float(np.mean((frac > 0.9) | (frac < 0.1))),
        "first5": float(first5.mean()),
        "last5": float(last5.mean()),
        "median": float(np.median(frac)),
        "q10": float(np.quantile(frac, 0.1)),
        "q90": float(np.quantile(frac, 0.9)),
    }


def exact_first_k_all_red(a, b, c, k):
    """Product formula: prod_{i<k} (a + i c) / (a + b + i c)."""
    p = 1.0
    for i in range(k):
        p *= (a + i * c) / (a + b + i * c)
    return p


def main():
    for label, (a, b, c) in {
        "main a=b=c=1": (1, 1, 1),
        "robust a=b=5,c=1": (5, 5, 1),
        "robust a=b=1,c=5": (1, 1, 5),
        "alt a=b=1,c=0 (no reinforcement)": (1, 1, 0),
    }.items():
        r = run(a, b, c)
        print(label, {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in r.items()})
    print("exact P(first5 red, a=b=c=1) =", exact_first_k_all_red(1, 1, 1, 5))
    # seed robustness for the headline case
    r2 = run(1, 1, 1, seed=SEED + 1)
    print("main alt-seed mid/sd/tails/first5/last5 =",
          [round(r2[k], 4) for k in ("mid", "sd", "tails", "first5", "last5")])


if __name__ == "__main__":
    main()
