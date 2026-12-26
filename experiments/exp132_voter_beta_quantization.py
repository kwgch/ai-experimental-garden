#!/usr/bin/env python3
"""Exp132: is the t=75 voter beta inflation a discretization artefact?
(Uncertainty 134, follow-up of exp130.)

exp130: beta fit 1.999 (t=75, mean gap 30.6) vs 1.776 (t=1200,
mean gap ~122).  Min gap / mean is 1/30.6 vs 1/122.  Here t=1200
gaps are ceil-quantized to lattice h=2,4,8 (h/mean = 0.016/0.033/
0.066; h=4 matches t=75's relative lattice).  Synthetic control:
gamma(shape=1.8) gaps with the same mean, same quantization.
"""
import math
import random
import sys

sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp128_voter_gap_shape import simulate_signed
from exp130_voter_gap_scaling import beta_fit


def quantize(gaps, h):
    if h == 1:
        return list(gaps)
    return [math.ceil(g / h) * h for g in gaps]


def report(label, gaps, mean):
    base_beta = beta_fit(gaps, mean)
    print(f"[{label}] gaps={len(gaps)} mean={mean:.2f} beta_h1={base_beta:.3f}",
          flush=True)
    for h in (2, 4, 8):
        q = quantize(gaps, h)
        b = beta_fit(q, mean)
        p005 = sum(1 for g in q if g < 0.05 * mean) / len(q)
        p01 = sum(1 for g in q if g < 0.1 * mean) / len(q)
        p02 = sum(1 for g in q if g < 0.2 * mean) / len(q)
        print(f"[{label}] h={h} beta={b:.3f} delta={b-base_beta:+.3f} "
              f"P(<0.05m)={p005:.5f} ratio01_02={p01/max(p02,1e-12):.4f}",
              flush=True)
    p005 = sum(1 for g in gaps if g < 0.05 * mean) / len(gaps)
    p01 = sum(1 for g in gaps if g < 0.1 * mean) / len(gaps)
    p02 = sum(1 for g in gaps if g < 0.2 * mean) / len(gaps)
    print(f"[{label}] h=1 P(<0.05m)={p005:.5f} ratio01_02={p01/p02:.4f}",
          flush=True)
    return base_beta


def main():
    smoke = "--smoke" in sys.argv
    trials = 15 if smoke else 300
    rng = random.Random(1321200)
    gaps = []
    for _ in range(trials):
        gaps.extend(g for g, _ in simulate_signed(4000, 0.5, 1200, rng))
    mean = sum(gaps) / len(gaps)
    report("voter-t1200", gaps, mean)

    # Synthetic control: gamma k=1.8, same mean, many draws.
    rng2 = random.Random(132999)
    synth = [rng2.gammavariate(1.8, mean / 1.8) for _ in range(200000)]
    report("gamma1.8", synth, mean)


if __name__ == "__main__":
    main()
