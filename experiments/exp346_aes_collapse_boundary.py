"""exp346 (Uncertainty345): A-ES key u^(1/w) collapse boundary.

One heavy item w=1 plus 999 micro items of equal weight w, top-k.
Keys underflow to 0.0 when -ln u >= 744.44*w, so the nonzero-key count
is Binomial(999, 1-exp(-744.44 w)). Collapse (index-order zero ties
filling slots) should start when that count falls below the number of
micro slots k-1, i.e. w ~ 1e-5 for k=10, not w ~ 1/744.
Controls: k=100 / k=2, random tie-breaking, log-Gumbel key at w=1e-300.
Scale via argv[1] (reps fraction).
"""
import math
import random
import sys

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
REPS = max(200, int(4000 * SCALE))
N_MICRO = 999


def inclusion(w, k, reps, rng, tie="index"):
    """P(micro index 1, i.e. first micro item, is in top-k). Item 0 is heavy."""
    hits = 0
    nonzero_frac = 0.0
    inv = 1.0 / w
    for _ in range(reps):
        us = [rng.random() for _ in range(N_MICRO)]
        keys = [u ** inv for u in us]
        nonzero_frac += sum(1 for x in keys if x > 0.0) / N_MICRO
        heavy_key = rng.random()  # w=1: u^1
        # rank micro items; heavy takes a slot iff its key beats micro keys,
        # but heavy key ~ U(0,1) vs micro keys <=1: micro keys are tiny or 0,
        # so heavy essentially always in. Count slots = k-1 for micro.
        slots = k - 1
        if tie == "index":
            order = sorted(range(N_MICRO), key=lambda i: (-keys[i], i))
        else:  # random tie-break
            jitter = [rng.random() for _ in range(N_MICRO)]
            order = sorted(range(N_MICRO), key=lambda i: (-keys[i], jitter[i]))
        if 0 in order[:slots]:
            hits += 1
    return hits / reps, nonzero_frac / reps


def inclusion_logkey(w, k, reps, rng):
    hits = 0
    logw = math.log(w)
    for _ in range(reps):
        # Gumbel via -ln(-ln u)
        keys = [logw - math.log(-math.log(rng.random())) for _ in range(N_MICRO)]
        order = sorted(range(N_MICRO), key=lambda i: -keys[i])
        if 0 in order[:k - 1]:
            hits += 1
    return hits / reps


def main():
    rng = random.Random(346)
    print(f"reps={REPS} n_micro={N_MICRO}")
    results = {}
    for w in (1e-3, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-9):
        inc, nz = inclusion(w, 10, REPS, rng)
        theory_nz = 1 - math.exp(-744.44 * w)
        results[w] = inc
        print(f"k=10 w={w:g} inclusion_index1={inc:.4f} nonzero_frac={nz:.4f} theory_nonzero={theory_nz:.4f} "
              f"mean_nonzero={999 * theory_nz:.2f}")
    # transition midpoint by log-interpolation between bracketing w
    pts = sorted(results.items())  # w ascending, inclusion descending-ish
    wstar = None
    for (w1, i1), (w2, i2) in zip(pts, pts[1:]):
        if i1 >= 0.5 >= i2:
            f = (i1 - 0.5) / (i1 - i2)
            wstar = math.exp(math.log(w1) + f * (math.log(w2) - math.log(w1)))
    print(f"w_star_inclusion_0.5={wstar}")
    inc, nz = inclusion(1e-4, 100, REPS, rng)
    print(f"k=100 w=1e-4 inclusion_index1={inc:.4f} nonzero_frac={nz:.4f} true={99/999:.4f}")
    inc, nz = inclusion(1e-5, 2, REPS, rng)
    print(f"k=2 w=1e-5 inclusion_index1={inc:.4f} nonzero_frac={nz:.4f} true={1/999:.4f}")
    inc, _ = inclusion(1e-9, 10, REPS, rng, tie="random")
    print(f"k=10 w=1e-9 random_tie inclusion_index1={inc:.4f} true={9/999:.4f}")
    inc = inclusion_logkey(1e-300, 10, REPS, rng)
    print(f"k=10 logkey w=1e-300 inclusion_index1={inc:.4f} true={9/999:.4f}")


if __name__ == "__main__":
    main()
