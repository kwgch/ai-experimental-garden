#!/usr/bin/env python3
"""exp478 follow-up: finite-sample estimation of the Gini-matched pair
LN(sigma=1) vs Pareto(alpha=1.461). Bias, ranking probabilities,
mean/median separation of the top1% estimator, unbiased-correction size.
"""
import math
import random
import statistics

from exp477_transfer_ab_inequality import indices, sample_ln, sample_pa

TRUE = dict(gini_ln=0.5205, gini_pa=0.5203, top1_ln=0.0924, top1_pa=0.2338,
            atk2_ln=0.6321, atk2_pa=0.4685)


def run(n, reps=2000, seed=478):
    rng = random.Random(seed + n)
    ln = [indices(sample_ln(rng, 1.0, n)) for _ in range(reps)]
    pa = [indices(sample_pa(rng, 1.461, n)) for _ in range(reps)]
    med = lambda ds, k: statistics.median(d[k] for d in ds)
    mean = lambda ds, k: statistics.mean(d[k] for d in ds)
    print(f"n={n} reps={reps}")
    print(f"  gini median LN {med(ln,'gini'):.4f} (bias {med(ln,'gini')-TRUE['gini_ln']:+.4f})"
          f" PA {med(pa,'gini'):.4f} (bias {med(pa,'gini')-TRUE['gini_pa']:+.4f})")
    print(f"  gini mean   LN {mean(ln,'gini'):.4f} PA {mean(pa,'gini'):.4f}")
    print(f"  P(gini PA>LN)={sum(p['gini']>l['gini'] for p,l in zip(pa,ln))/reps:.3f}"
          f" P(top1 PA>LN)={sum(p['top1']>l['top1'] for p,l in zip(pa,ln))/reps:.3f}"
          f" P(atk2 LN>PA)={sum(l['atk2']>p['atk2'] for p,l in zip(pa,ln))/reps:.3f}")
    print(f"  top1 PA mean {mean(pa,'top1'):.4f} median {med(pa,'top1'):.4f}"
          f" ratio {mean(pa,'top1')/med(pa,'top1'):.3f} (true {TRUE['top1_pa']})")
    print(f"  top1 LN mean {mean(ln,'top1'):.4f} median {med(ln,'top1'):.4f}"
          f" ratio {mean(ln,'top1')/med(ln,'top1'):.3f} (true {TRUE['top1_ln']})")
    print(f"  atk2 median LN {med(ln,'atk2'):.4f} PA {med(pa,'atk2'):.4f}")
    print(f"  unbiased corr size at gini~0.52: {0.52/(n-1):.5f}")


if __name__ == "__main__":
    for n in (200, 1000, 5000):
        run(n)
