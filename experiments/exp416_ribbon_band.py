#!/usr/bin/env python3
"""exp416 (follow-up, Uncertainty416): ribbon-style banded elimination
constructs xor-filter-like systems below the peeling threshold
(c~1.23, exp411) and below dense core elimination's practical c,
with elimination cost linear in n instead of dense-bitset n^2.

Each key is one equation over w consecutive variables starting at a
uniform start s in [0, m-w], coefficients a random w-bit mask with
leading bit 1 (ribbon/BuRR shape), m=c*n variables, 1-bit rhs here
(8-bit fingerprint scales space to 8c bits/key).  Banded Gaussian
elimination by leading pivot; count row xors.  Band width w sets
the threshold c*(w): pilot w16 fails even at c1.15, w32 crosses
near 1.07, w64 near 1.02-1.05, w128 near 1.02.  Xor/n is a small
constant at c1.10 but inflates near threshold.  Robustness:
starts concentrated in the first half collapse solvability.
Alternative mechanism: band structure is just dense elimination in
disguise and xor/n grows with n -- tested at n=32000.
Centre check: n, c, w, reps explicit; solve rate and xor/n mean/sd.
"""
import os
import random
from statistics import mean, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


def ribbon(n, c, w, rng, skew=False):
    m = int(round(c * n))
    lim = (m - w) // 2 if skew else m - w
    rows = []
    for _ in range(n):
        s = rng.randrange(0, lim + 1)
        mask = (1 << (w - 1)) | rng.getrandbits(w - 1)
        rows.append((s, mask, rng.getrandbits(1)))
    rows.sort(key=lambda r: r[0])
    pivots = {}
    ops = 0
    inconsistent = 0
    for s, mask, rhs in rows:
        while mask:
            lead = s + (w - 1 - (mask.bit_length() - 1))
            if lead in pivots:
                pm, pr, ps = pivots[lead]
                shift = s - ps
                mask ^= (pm << shift) if shift >= 0 else (pm >> (-shift))
                rhs ^= pr
                ops += 1
            else:
                pivots[lead] = (mask, rhs, s)
                break
        if mask == 0 and rhs:
            inconsistent += 1
    return inconsistent == 0, ops


def run(n, c, w, reps, skew=False, seed=42):
    res = []
    for r in range(reps):
        res.append(ribbon(n, c, w, random.Random(seed + r), skew))
    solve = mean(1.0 if ok else 0.0 for ok, _ in res)
    ops = [o / n for _, o in res]
    print(f"n={n} c={c} w={w} skew={int(skew)} reps={reps} "
          f"solve={solve:.3f} xor/n={mean(ops):.3f}(sd{pstdev(ops):.3f})")
    return solve, mean(ops)


def main():
    n = max(1000, int(4000 * SCALE))
    reps = 16
    for w, cs in [(16, [1.15]), (32, [1.05, 1.10]),
                  (64, [1.02, 1.05, 1.10, 1.15]),
                  (128, [1.02, 1.05])]:
        for c in cs:
            run(n, c, w, reps)
    run(max(2000, int(32000 * SCALE)), 1.10, 64, 4)
    run(n, 1.10, 64, reps, skew=True)
    print("space 8bit fp: c1.10 -> 8.8 bit/key; peeling c1.23 -> 9.84; "
          "core c1.15 -> 9.2")
    print("done")


if __name__ == "__main__":
    main()
